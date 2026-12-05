"""Zero-sum mixed Nash over a round-robin payoff table (deck meta).

Game-agnostic, ported from tactics_arena's nash_formations.py. Input is a
results JSON with "results": {"A|B": [wins_A, wins_B, draws]} where every
entrant plays every other (matches.py / arena.py output, merged by
gamelab/elo_fit.py's loader shape). The payoff is A's score against B
(draws = half), symmetrized, diagonal 0.5.

Solves max v s.t. x^T M >= v, sum x = 1, x >= 0 by linear programming
(scipy), falling back to fictitious play. Reports the equilibrium
mixture, entrants with ~zero weight (out of the meta), and per-entrant
exploitability (its best response's score against it, and its own score
against the Nash mixture).

Usage: python gamelab/nash.py results/deck_matrix.json [--rename a=b ...]
"""
import argparse
import json
import sys

import numpy as np


def payoff_matrix(pairs):
    names = sorted({n for k in pairs for n in k})
    idx = {n: i for i, n in enumerate(names)}
    M = np.full((len(names), len(names)), 0.5)
    for (a, b), (wa, wb, dr) in pairs.items():
        n = wa + wb + dr
        if not n:
            continue
        p = (wa + 0.5 * dr) / n
        M[idx[a], idx[b]] = p
        M[idx[b], idx[a]] = 1.0 - p
    return names, M


def solve_lp(M):
    from scipy.optimize import linprog
    n = M.shape[0]
    # variables: x (n), v ; minimize -v
    c = np.zeros(n + 1)
    c[-1] = -1.0
    A_ub = np.hstack([-M.T, np.ones((n, 1))])  # v - (x^T M)_j <= 0
    b_ub = np.zeros(n)
    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, 1)] * n + [(None, None)], method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:n], res.x[-1]


def solve_fictitious(M, iters=20000):
    n = M.shape[0]
    counts = np.zeros(n)
    counts[0] = 1
    for _ in range(iters):
        x = counts / counts.sum()
        # best response to x for the column player is the row player's
        # worst case; symmetric game so the same mixture serves both
        payoff = M @ x
        counts[int(np.argmax(payoff))] += 1
    x = counts / counts.sum()
    return x, float((x @ M @ x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--rename", action="append", default=[])
    args = ap.parse_args()
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from elo_fit import load_pairs
    rename = dict(r.split("=", 1) for r in args.rename)
    pairs = load_pairs(args.files, rename)
    names, M = payoff_matrix(pairs)
    try:
        x, v = solve_lp(M)
        how = "LP"
    except Exception as e:  # scipy missing or LP failure
        x, v = solve_fictitious(M)
        how = f"fictitious play ({e.__class__.__name__})"
    print(f"Nash mixture ({how}), game value {v:.3f}:")
    for i in np.argsort(-x):
        if x[i] > 1e-3:
            print(f"  {x[i]:6.3f}  {names[i]}")
    out = [names[i] for i in range(len(names)) if x[i] <= 1e-3]
    if out:
        print("out of the meta (zero weight): " + ", ".join(out))
    print("\nexploitability (best response vs it | its score vs Nash):")
    for i in range(len(names)):
        br = float(M[:, i].max())
        vs_nash = float(M[i] @ x)
        print(f"  {names[i]:30s} {br:.3f} ({names[int(M[:, i].argmax())]}) "
              f"| {vs_nash:.3f}")


if __name__ == "__main__":
    main()
