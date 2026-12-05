"""Merge arena result JSONs into one Elo fit (logistic MLE, draws = half).

Usage: python nn/fit_ladder.py results/a.json results/b.json --out results/unified.json
"""
import argparse
import json
import math

NICE = {
    "goat_control+random": "random",
    "goat_control+greedy": "greedy",
    "goat_control+mcts48": "mcts48",
    "goat_control+script": "script",
    "goat_control+nn:models/v3c.pt": "v3c clone",
    "goat_control+nn:models/v3ch.pt": "v3ch honest clone",
    "goat_control+nnmcts48:models/v3c.pt": "v3c-guided search",
}


def fit(pairs, iters=4000, lr=8.0):
    names = sorted({n for k in pairs for n in k})
    elo = {n: 1500.0 for n in names}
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
        for n2 in names:
            elo[n2] += lr * grad[n2] / max(1, sum(
                sum(v[:2]) + v[2] for k, v in pairs.items() if n2 in k))
    shift = 1500.0 - sum(elo.values()) / len(elo)
    return {n: e + shift for n, e in elo.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pairs = {}
    for path in args.files:
        with open(path) as f:
            data = json.load(f)
        for key, rec in data["results"].items():
            a, b = key.split("|")
            a, b = NICE.get(a, a), NICE.get(b, b)
            if (b, a) in pairs:
                a, b, rec = b, a, [rec[1], rec[0], rec[2]]
            cur = pairs.setdefault((a, b), [0, 0, 0])
            for i in range(3):
                cur[i] += rec[i]
    elo = fit(pairs)
    out = {"elo": elo,
           "pairs": {f"{a}|{b}": v for (a, b), v in pairs.items()}}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    for n, e in sorted(elo.items(), key=lambda kv: -kv[1]):
        print(f"{e:7.0f}  {n}")


if __name__ == "__main__":
    main()
