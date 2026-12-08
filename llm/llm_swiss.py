"""Swiss tournament between decks, every seat piloted by the same Claude spec.

Far fewer games than a round robin: each round pairs decks with the same
score that have not met yet, so the games go where the result is in doubt.

  Round 1   random pairings (seeded by --seed0).
  Later     decks sorted by score (win 1, draw 1/2, bye 1), then Buchholz
            (the sum of the opponents' scores), then a seeded coin; each is
            paired with the nearest-ranked deck it has not played.
  Odd field one bye per round, to the lowest-ranked deck without one.
  Seats     the deck that has gone first less often goes first.

Rounds default to ceil(log2(decks)) + 1 (5 for 21 decks). The games of a
round run in parallel; the state is saved to <outdir>/swiss.json after
every game, so a rerun resumes where it stopped (finished games are reused
from their files). summary.json has the same shape as llm_tournament's, so
the theater shows the grid and an Elo fit of the games played. Byes count
in the Swiss score only, never in the Elo fit; a game that errors scores a
draw in the Swiss standings and is left out of the Elo fit.

  .venv/bin/python llm/llm_swiss.py --spec fable:low --outdir replays/llm/s1_goat_fable_low
  .venv/bin/python llm/llm_swiss.py --spec fable:low --dry-run --outdir /tmp/swiss_test
"""
import argparse
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ygo.pool import DECKS, GOAT_TOURNAMENT  # noqa: E402
from llm_tournament import one_game, summarize  # noqa: E402


def score_of(res, deck):
    """Points a deck took from one finished game record."""
    w = res.get("winner")
    if "error" in res or w in (2, None):
        return 0.5
    return 1.0 if res["job"][("deck0", "deck1")[w]] == deck else 0.0


def standings(decks, rounds, seed0):
    """[(deck, score, buchholz, firsts, opponents, had_bye)] best first."""
    pts = {d: 0.0 for d in decks}
    opps = {d: [] for d in decks}
    firsts = {d: 0 for d in decks}
    bye = {d: False for d in decks}
    for rnd in rounds:
        if rnd.get("bye"):
            pts[rnd["bye"]] += 1.0
            bye[rnd["bye"]] = True
        for m in rnd["matches"]:
            a, b = m["deck0"], m["deck1"]
            opps[a].append(b)
            opps[b].append(a)
            firsts[a] += 1
            if m.get("result") is not None:
                pts[a] += score_of(m["result"], a)
                pts[b] += score_of(m["result"], b)
    buch = {d: sum(pts[o] for o in opps[d]) for d in decks}
    coin = random.Random(seed0 + 7 * len(rounds))
    tie = {d: coin.random() for d in decks}
    order = sorted(decks, key=lambda d: (-pts[d], -buch[d], tie[d]))
    return [(d, pts[d], buch[d], firsts[d], opps[d], bye[d]) for d in order]


def pair(table):
    """Pair a ranked list of (deck, opponents) top-down, each with the
    nearest-ranked deck it has not met, backtracking if the tail of the
    list can't be completed. Falls back to allowing rematches."""
    def go(rest, allow_rematch):
        if not rest:
            return []
        (a, met), tail = rest[0], rest[1:]
        for k, (b, _) in enumerate(tail):
            if b in met and not allow_rematch:
                continue
            sub = go(tail[:k] + tail[k + 1:], allow_rematch)
            if sub is not None:
                return [(a, b)] + sub
        return None
    return go(table, False) or go(table, True)


def next_round(decks, rounds, seed0, rnd_no):
    st = standings(decks, rounds, seed0)
    if rnd_no == 0:
        order = list(decks)
        random.Random(seed0).shuffle(order)
        st = sorted(st, key=lambda r: order.index(r[0]))
    bye = None
    if len(st) % 2:
        bye = next(r[0] for r in reversed(st) if not r[5])
        st = [r for r in st if r[0] != bye]
    firsts = {r[0]: r[3] for r in st}
    coin = random.Random(seed0 + 1000 * (rnd_no + 1))
    matches = []
    for t, (a, b) in enumerate(pair([(r[0], r[4]) for r in st])):
        if firsts[a] > firsts[b] or (firsts[a] == firsts[b] and coin.random() < 0.5):
            a, b = b, a
        matches.append(dict(deck0=a, deck1=b, seed=seed0 + 1000 * (rnd_no + 1) + t,
                            result=None))
    return dict(round=rnd_no + 1, bye=bye, matches=matches)


def job_for(m, spec, outdir):
    tag = spec.replace(":", "_")
    out = os.path.join(outdir, f"{m['deck0']}_vs_{m['deck1']}_{tag}_s{m['seed']}.json")
    return dict(deck0=m["deck0"], deck1=m["deck1"], p0=spec, p1=spec,
                seed=m["seed"], max_turns=80, backend=None, strict=True, out=out)


def fake_game(job):
    """--dry-run: a seeded coin flip stands in for the game."""
    rng = random.Random(job["seed"])
    w = 0 if rng.random() < 0.5 else 1
    return dict(job=job, winner=w, turns=0, lp=[0, 0], usage=[], secs=0)


def save(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)


def print_standings(decks, rounds, seed0):
    for i, (d, p, b, f, o, bye) in enumerate(standings(decks, rounds, seed0), 1):
        print(f"  {i:2d}. {p:3.1f} pts  (Buchholz {b:4.1f})  {DECKS[d][1]}"
              + ("  [bye]" if bye else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="player spec for every seat")
    ap.add_argument("--decks", default=",".join(GOAT_TOURNAMENT))
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--seed0", type=int, default=900000)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="flip coins instead of playing (tests the pairings)")
    args = ap.parse_args()
    decks = args.decks.split(",")
    for d in decks:
        if d not in DECKS:
            sys.exit(f"unknown deck {d}")
    n_rounds = args.rounds or math.ceil(math.log2(len(decks))) + 1
    os.makedirs(args.outdir, exist_ok=True)
    state_path = os.path.join(args.outdir, "swiss.json")
    state = dict(spec=args.spec, decks=decks, seed0=args.seed0, rounds=[])
    if os.path.exists(state_path):
        with open(state_path) as fh:
            state = json.load(fh)
        if state["decks"] != decks or state["spec"] != args.spec:
            sys.exit(f"{state_path} is for another field or spec")
    play = fake_game if args.dry_run else one_game
    rounds = state["rounds"]
    while len(rounds) < n_rounds or (rounds and any(
            m["result"] is None for m in rounds[-1]["matches"])):
        if not rounds or all(m["result"] is not None for m in rounds[-1]["matches"]):
            rounds.append(next_round(decks, rounds, state["seed0"], len(rounds)))
            save(state_path, state)
        rnd = rounds[-1]
        todo = [m for m in rnd["matches"] if m["result"] is None]
        print(f"\nRound {rnd['round']}/{n_rounds}: {len(rnd['matches'])} games"
              + (f", bye {rnd['bye']}" if rnd["bye"] else ""), flush=True)
        with ProcessPoolExecutor(args.jobs) as ex:
            futs = {ex.submit(play, job_for(m, state["spec"], args.outdir)): m
                    for m in todo}
            for f in as_completed(futs):
                m, r = futs[f], f.result()
                m["result"] = r
                if "error" in r:
                    print(f"  {m['deck0']} vs {m['deck1']}: ERROR {r['error']} "
                          f"(scored as a draw)", flush=True)
                else:
                    w = r["winner"]
                    who = "draw" if w in (2, None) else (m["deck0"], m["deck1"])[w]
                    cost = sum(u.get("cost_usd", 0) for u in r["usage"])
                    print(f"  {m['deck0']} vs {m['deck1']}: {who} in {r['turns']} "
                          f"turns, {r['secs'] / 60:.0f} min, ${cost:.2f}", flush=True)
                save(state_path, state)
        print(f"Standings after round {rnd['round']}:", flush=True)
        print_standings(decks, rounds, state["seed0"])
    results = [m["result"] for rnd in rounds for m in rnd["matches"]]
    s = summarize(results, decks, reps=0 if args.dry_run else 300)
    s["swiss"] = [dict(deck=d, points=p, buchholz=b, bye=bye)
                  for d, p, b, f, o, bye in standings(decks, rounds, state["seed0"])]
    save(os.path.join(args.outdir, "summary.json"),
         dict(spec=state["spec"], decks=decks, summary=s, results=results))
    print(f"\n{state['spec']}: {s['games']} games, ${s['cost_usd']}, first player "
          f"scores {s['first_player_score']}")


if __name__ == "__main__":
    main()
