"""A match between two Claude player specs, for measuring a prompt or
model change.

Games come in pairs that share a seed (the same shuffles for both decks):
in one game A pilots the first deck and B the second, in the other they
swap. Whatever the deal favoured, each side got it once, so the luck of
the draw cancels inside a pair and what is left is the difference between
the players. Seats alternate between pairs.

Usage:
  .venv/bin/python llm/llm_match.py --a haiku:low:v2 --b haiku:low:v1 \
      --pairs 5 --seed0 100 --jobs 5 --outdir replays/llm/v2_vs_v1
"""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root


def one_game(job):
    from llm_duel import play
    args = SimpleNamespace(**job)
    lines = []
    try:
        out = play(args, log=lines.append)
    except Exception as e:
        return dict(job=job, error=repr(e))
    w = out["winner"]
    return dict(job=job, winner=w, turns=out["turns"], lp=out["lp"],
                usage=out["usage"], secs=out["secs"])


def schedule(a, b, decks, pairs, seed0, outdir):
    jobs = []
    for k in range(pairs):
        d0, d1 = decks if k % 2 == 0 else decks[::-1]  # seat 0 alternates
        for swap in (0, 1):
            p0, p1 = (a, b) if swap == 0 else (b, a)
            jobs.append(dict(
                deck0=d0, deck1=d1, p0=p0, p1=p1, seed=seed0 + k,
                max_turns=80, backend=None, a_seat=swap,
                out=os.path.join(outdir, f"s{seed0 + k}_{d0}-{p0.replace(':', '_')}"
                                         f"_vs_{d1}-{p1.replace(':', '_')}.json")))
    return jobs


def summarize(results, a, b):
    ok = [r for r in results if "error" not in r]
    score, by_deck, pairs = [], {}, {}
    cost = {a: 0.0, b: 0.0}
    calls = {a: 0, b: 0}
    for r in ok:
        j = r["job"]
        sa = 0.5 if r["winner"] in (2, None) else float(r["winner"] == j["a_seat"])
        score.append(sa)
        pairs.setdefault(j["seed"], []).append(sa)
        deck_a = j["deck0"] if j["a_seat"] == 0 else j["deck1"]
        by_deck.setdefault(deck_a, []).append(sa)
        for seat, spec in ((0, j["p0"]), (1, j["p1"])):
            cost[spec] += r["usage"][seat].get("cost_usd", 0)
            calls[spec] += r["usage"][seat]["calls"]
    n = len(score)
    mean = sum(score) / n if n else 0.5
    full = [v for v in pairs.values() if len(v) == 2]
    # standard error from pair means (games in a pair are not independent)
    pm = [sum(v) / 2 for v in full]
    se = (math.sqrt(sum((x - sum(pm) / len(pm)) ** 2 for x in pm)
                    / (len(pm) - 1) / len(pm)) if len(pm) > 1 else float("nan"))
    return dict(games=n, a_score=mean, se=se,
                a_wins=sum(s == 1 for s in score),
                b_wins=sum(s == 0 for s in score),
                draws=sum(s == 0.5 for s in score),
                pair_outcomes={"a_sweeps": sum(x == 1 for x in pm),
                               "split": sum(x == 0.5 for x in pm),
                               "b_sweeps": sum(x == 0 for x in pm)},
                a_score_by_deck={d: sum(v) / len(v) for d, v in by_deck.items()},
                cost_usd=cost, calls=calls,
                errors=[r["error"] for r in results if "error" in r])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--decks", default="chaos_turbo,teledad")
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    jobs = schedule(args.a, args.b, args.decks.split(","), args.pairs,
                    args.seed0, args.outdir)
    results = []
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(one_game, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            j = r["job"]
            if "error" in r:
                print(f"seed {j['seed']} ERROR {r['error']}", flush=True)
                continue
            w = r["winner"]
            who = "draw" if w in (2, None) else ("A" if w == j["a_seat"] else "B")
            print(f"[{len(results)}/{len(jobs)}] seed {j['seed']} "
                  f"{j['deck0']}({j['p0']}) vs {j['deck1']}({j['p1']}): {who} "
                  f"in {r['turns']} turns, {r['secs'] / 60:.0f} min", flush=True)
            s = summarize(results, args.a, args.b)
            with open(os.path.join(args.outdir, "summary.json"), "w") as fh:
                json.dump(dict(a=args.a, b=args.b, summary=s, results=results),
                          fh, indent=1)
    s = summarize(results, args.a, args.b)
    print(f"\nA = {args.a}   B = {args.b}")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
