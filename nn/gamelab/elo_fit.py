"""Elo fit from match tables, with bootstrap error bars.

Game-agnostic (copied from the tactics_arena project's oneoff/elo_fit.py
idea, extended with bootstrap intervals, which neither repo had).

Model: Bradley-Terry on the 400-point Elo scale, draws = half a win,
maximized by gradient ascent on the log-likelihood with a soft anchor
(penalty pulling one named entrant to a fixed rating). Error bars come
from re-sampling every pairing's (wins, losses, draws) as a multinomial
and refitting, 200 times by default.

Input: any number of JSON files with a "results" dict of
    "A|B": [wins_A, wins_B, draws]
(matches.py, arena.py and fit_ladder.py all write this shape).

Usage:
  python gamelab/elo_fit.py results/*.json --anchor "goat_control+script=1642" \
      --out results/ladder.json --rename goat_control+script=script
"""
import argparse
import json
import math

import numpy as np


def fit(pairs, anchor=None, anchor_elo=1500.0, iters=3000, lr=8.0,
        anchor_w=1e-3):
    names = sorted({n for k in pairs for n in k})
    elo = {n: 1500.0 for n in names}
    games = {n: 0.0 for n in names}
    for (a, b), (wa, wb, dr) in pairs.items():
        games[a] += wa + wb + dr
        games[b] += wa + wb + dr
    for _ in range(iters):
        grad = {n: 0.0 for n in names}
        for (a, b), (wa, wb, dr) in pairs.items():
            n = wa + wb + dr
            if not n:
                continue
            sa = (wa + 0.5 * dr) / n
            ea = 1.0 / (1.0 + 10 ** ((elo[b] - elo[a]) / 400.0))
            grad[a] += (sa - ea) * n
            grad[b] -= (sa - ea) * n
        if anchor in elo:
            grad[anchor] -= anchor_w * (elo[anchor] - anchor_elo)
        for n2 in names:
            elo[n2] += lr * grad[n2] / max(1.0, games[n2])
    if anchor in elo:
        shift = anchor_elo - elo[anchor]
    else:
        shift = 1500.0 - sum(elo.values()) / len(elo)
    return {n: e + shift for n, e in elo.items()}


def bootstrap(pairs, anchor, anchor_elo, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    samples = {}
    for _ in range(reps):
        resampled = {}
        for k, (wa, wb, dr) in pairs.items():
            n = wa + wb + dr
            if not n:
                continue
            p = np.array([wa, wb, dr], dtype=float) / n
            resampled[k] = tuple(int(x) for x in rng.multinomial(n, p))
        e = fit(resampled, anchor, anchor_elo, iters=800)
        for n, v in e.items():
            samples.setdefault(n, []).append(v)
    return {n: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for n, v in samples.items()}


def load_pairs(files, rename):
    pairs = {}
    for path in files:
        with open(path) as f:
            data = json.load(f)
        for key, rec in data["results"].items():
            a, b = key.split("|")
            a, b = rename.get(a, a), rename.get(b, b)
            if a == b:
                continue
            rec = list(rec)
            if (b, a) in pairs:
                a, b, rec = b, a, [rec[1], rec[0], rec[2]]
            cur = pairs.setdefault((a, b), [0, 0, 0])
            for i in range(3):
                cur[i] += rec[i]
    return {k: tuple(v) for k, v in pairs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--anchor", default=None, help="name=elo")
    ap.add_argument("--rename", action="append", default=[],
                    help="old=new (repeatable)")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rename = dict(r.split("=", 1) for r in args.rename)
    anchor, anchor_elo = None, 1500.0
    if args.anchor:
        anchor, v = args.anchor.split("=")
        anchor_elo = float(v)
    pairs = load_pairs(args.files, rename)
    elo = fit(pairs, anchor, anchor_elo)
    ci = bootstrap(pairs, anchor, anchor_elo, reps=args.reps)
    games = {}
    for (a, b), v in pairs.items():
        games[a] = games.get(a, 0) + sum(v)
        games[b] = games.get(b, 0) + sum(v)
    rows = sorted(elo.items(), key=lambda kv: -kv[1])
    for n, e in rows:
        lo, hi = ci[n]
        print(f"{e:7.0f}  [{lo:5.0f}, {hi:5.0f}]  {games[n]:5d} games  {n}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"elo": elo, "ci95": ci, "games": games,
                       "pairs": {f"{a}|{b}": v for (a, b), v in
                                 pairs.items()},
                       "anchor": args.anchor}, f, indent=1)


if __name__ == "__main__":
    main()
