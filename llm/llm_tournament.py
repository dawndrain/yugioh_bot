"""Round robin between decks, every seat piloted by the same Claude spec.

Each pairing gets --games games on fresh seeds, the seat that goes first
alternating (and balanced across the field when --games is odd). Games
run in parallel, finished ones are skipped on a rerun, and the summary
(matchup table, Elo fit with bootstrap intervals) is rewritten as results
come in.

Usage:
  .venv/bin/python llm/llm_tournament.py --spec fable:low --games 1 --jobs 6 \
      --outdir replays/llm/t1_fable_low
  .venv/bin/python llm/llm_tournament.py --spec haiku:low --decks a,b,c ...
"""
import argparse
import itertools
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from ygo.pool import DECKS, TOURNAMENT  # noqa: E402


def one_game(job):
    from llm_duel import play
    if os.path.exists(job["out"]):
        with open(job["out"]) as f:
            old = json.load(f)
        if old.get("finished"):
            return dict(job=job, winner=old["winner"], turns=old["turns"],
                        lp=old["lp"], usage=old["usage"], secs=old["secs"])
    try:
        out = play(SimpleNamespace(**job), log=lambda s: None)
    except Exception as e:
        try:
            os.rename(job["out"], job["out"] + ".failed")
        except OSError:
            pass
        return dict(job=job, error=repr(e)[:300])
    return dict(job=job, winner=out["winner"], turns=out["turns"],
                lp=out["lp"], usage=out["usage"], secs=out["secs"])


def schedule(decks, spec, games, seed0, outdir):
    """Seeds and seats depend only on the two decks' positions in the list,
    so appending a deck or raising --games adds games without disturbing
    the ones already played. Game files already in outdir for a pairing
    are reused in order, whatever seed they were given."""
    import glob
    jobs = []
    tag = spec.replace(":", "_")
    for i, j in itertools.combinations(range(len(decks)), 2):
        have = sorted(glob.glob(os.path.join(
            outdir, f"{decks[i]}_vs_{decks[j]}_{tag}_s*.json")) + glob.glob(
            os.path.join(outdir, f"{decks[j]}_vs_{decks[i]}_{tag}_s*.json")),
            key=lambda f: int(f.rsplit("_s", 1)[1][:-5]))
        for g in range(games):
            first = (i + j + g) % 2  # balances who goes first across the field
            a, b = (decks[i], decks[j]) if first == 0 else (decks[j], decks[i])
            seed = seed0 + i * 10000 + j * 100 + g
            out = os.path.join(outdir, f"{a}_vs_{b}_{tag}_s{seed}.json")
            if g < len(have):
                out = have[g]
                a = next(d for d in (decks[i], decks[j])
                         if os.path.basename(out).startswith(d + "_vs_"))
                b = decks[j] if a == decks[i] else decks[i]
                seed = int(out.rsplit("_s", 1)[1][:-5])
            jobs.append(dict(
                deck0=a, deck1=b, p0=spec, p1=spec, seed=seed, max_turns=80,
                backend=None, strict=True, out=out))
    return jobs


def fit_elo(pairs, names, prior=1.0, iters=4000):
    """Bradley-Terry on the Elo scale. `prior` virtual games (half won, half
    lost) against a 1500 phantom keep unbeaten decks finite."""
    r = {n: 0.0 for n in names}
    k = math.log(10) / 400
    for _ in range(iters):
        g = {n: 0.0 for n in names}
        for (a, b), (wa, wb) in pairs.items():
            p = 1 / (1 + math.exp(-k * (r[a] - r[b])))
            d = wa - (wa + wb) * p
            g[a] += d
            g[b] -= d
        for n in names:
            p = 1 / (1 + math.exp(-k * r[n]))
            g[n] += prior * (0.5 - p)
            r[n] += 20.0 * g[n] / (1 + sum(
                w for (a, b), ws in pairs.items() if n in (a, b) for w in ws))
    return {n: 1500 + v for n, v in r.items()}


def summarize(results, decks, reps=300):
    games = []
    for r in results:
        if "error" in r:
            continue
        j = r["job"]
        w = r["winner"]
        s = 0.5 if w in (2, None) else float(w == 0)
        games.append((j["deck0"], j["deck1"], s))

    def table(gs):
        pairs = {}
        for a, b, s in gs:
            key, sa = ((a, b), s) if a < b else ((b, a), 1 - s)
            w = pairs.setdefault(key, [0.0, 0.0])
            w[0] += sa
            w[1] += 1 - sa
        return pairs
    pairs = table(games)
    elo = fit_elo(pairs, decks)
    rng = random.Random(0)
    boots = {d: [] for d in decks}
    for _ in range(reps if games else 0):
        e = fit_elo(table([rng.choice(games) for _ in games]), decks, iters=600)
        for d in decks:
            boots[d].append(e[d])
    rec = {d: [0.0, 0.0] for d in decks}
    first = [0.0, 0]
    for a, b, s in games:
        rec[a][0] += s
        rec[a][1] += 1 - s
        rec[b][0] += 1 - s
        rec[b][1] += s
        first[0] += s
        first[1] += 1
    rows = []
    for d in sorted(decks, key=lambda d: -elo[d]):
        bs = sorted(boots[d]) or [elo[d]]
        rows.append(dict(deck=d, label=DECKS[d][1], elo=round(elo[d]),
                         lo=round(bs[int(0.025 * len(bs))]),
                         hi=round(bs[min(len(bs) - 1, int(0.975 * len(bs)))]),
                         wins=rec[d][0], losses=rec[d][1]))
    cost = sum(u.get("cost_usd", 0) for r in results if "error" not in r
               for u in r["usage"])
    return dict(games=len(games), ladder=rows,
                matchups={f"{a}|{b}": w for (a, b), w in sorted(pairs.items())},
                first_player_score=first[0] / first[1] if first[1] else None,
                cost_usd=round(cost, 2),
                mean_turns=(sum(r["turns"] for r in results if "error" not in r)
                            / max(1, len(games))),
                errors=[(r["job"]["out"], r["error"]) for r in results
                        if "error" in r])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="player spec for every seat")
    ap.add_argument("--decks", default=",".join(TOURNAMENT))
    ap.add_argument("--games", type=int, default=1, help="per pairing")
    ap.add_argument("--seed0", type=int, default=10000)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--only", help="play only pairings that include this deck")
    args = ap.parse_args()
    decks = args.decks.split(",")
    os.makedirs(args.outdir, exist_ok=True)
    jobs = schedule(decks, args.spec, args.games, args.seed0, args.outdir)
    if args.only:
        jobs = [j for j in jobs if args.only in (j["deck0"], j["deck1"])]
    results = []
    with ProcessPoolExecutor(args.jobs) as ex:
        for f in as_completed([ex.submit(one_game, j) for j in jobs]):
            r = f.result()
            results.append(r)
            j = r["job"]
            if "error" in r:
                print(f"[{len(results)}/{len(jobs)}] {j['deck0']} vs {j['deck1']} "
                      f"ERROR {r['error']}", flush=True)
            else:
                w = r["winner"]
                who = "draw" if w in (2, None) else (j["deck0"], j["deck1"])[w]
                cost = sum(u.get("cost_usd", 0) for u in r["usage"])
                print(f"[{len(results)}/{len(jobs)}] {j['deck0']} vs {j['deck1']}: "
                      f"{who} in {r['turns']} turns, {r['secs'] / 60:.0f} min, "
                      f"${cost:.2f}", flush=True)
            s = summarize(results, decks, reps=0)
            with open(os.path.join(args.outdir, "summary.json"), "w") as fh:
                json.dump(dict(spec=args.spec, decks=decks, summary=s,
                               results=results), fh, indent=1)
    s = summarize(results, decks)
    with open(os.path.join(args.outdir, "summary.json"), "w") as fh:
        json.dump(dict(spec=args.spec, decks=decks, summary=s,
                       results=results), fh, indent=1)
    print(f"\n{args.spec}: {s['games']} games, ${s['cost_usd']}, first player "
          f"scores {s['first_player_score']}")
    for row in s["ladder"]:
        print(f"  {row['elo']:5d} [{row['lo']:5d},{row['hi']:5d}]  "
              f"{row['wins']:.0f}-{row['losses']:.0f}  {row['label']}")


if __name__ == "__main__":
    main()
