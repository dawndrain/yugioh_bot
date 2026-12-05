"""Sharded head-to-head evaluation with margins and error bars.

The unit of measurement is one matchup: agent A with deck A versus agent B
with deck B, sides alternating by game index, games split round-robin
across worker processes. Besides the win rate it reports the mean
surviving margin (life points and card count at the end), which does not
saturate the way a win rate does and stays informative on draws; and a
bootstrap 95% interval for the Elo difference, because a 12-game result
is plus or minus 120 Elo and should never be acted on.

Usage:
  .venv/bin/python nn/matches.py --a gs48 --b exit48 --games 60 --shards 6 \
      --out results/gs48_vs_exit48.json
Agent specs are arena.py's (random, greedy, script, mctsN, exitN, nn:path,
nnmctsN:path, gN, gsN, gnN:path).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from arena import DECKS, make_agent  # noqa: E402

DUPLICATE = os.environ.get("YGO_DUPLICATE", "1") != "0"


def play_game(core, decks, spec_a, spec_b, deck_a, deck_b, g, max_turns,
              seed_base):
    """One game; A is player 0 on even g. Returns a result dict."""
    from ygo.duel import Duel
    from ygo.state import snapshot
    a_first = g % 2 == 0
    specs = (spec_a, spec_b) if a_first else (spec_b, spec_a)
    dks = (deck_a, deck_b) if a_first else (deck_b, deck_a)
    # duplicate play: games 2k and 2k+1 share a seed with sides swapped,
    # so both entrants see the same shuffles and draws in each pair and
    # deck luck cancels in the comparison (much tighter intervals for the
    # same game count in a luck-heavy format)
    seed = seed_base + (g // 2 if DUPLICATE else g)
    duel = Duel(core, decks[dks[0]], decks[dks[1]], seed=seed)
    agents = [make_agent(specs[0], seed=seed * 7 + 1),
              make_agent(specs[1], seed=seed * 7 + 2)]
    t0 = time.time()
    winner = duel.run(agents, max_turns=max_turns)
    players = snapshot(duel)
    for ag in agents:
        if hasattr(ag, "close"):
            ag.close()
    ia = 0 if a_first else 1
    pa, pb = players[ia], players[1 - ia]

    def cards(p):
        return (len(p.hand) + sum(c is not None for c in p.mzone)
                + sum(c is not None for c in p.szone))
    if winner in (None, 2):
        res = "draw"
    else:
        res = "a" if winner == ia else "b"
    out = dict(game=g, result=res, a_first=a_first, turns=duel.turn,
               decisions=len(duel.responses), lp_a=pa.lp, lp_b=pb.lp,
               cards_a=cards(pa), cards_b=cards(pb),
               reason=duel.win_reason, secs=round(time.time() - t0, 1))
    duel.close()
    return out


def shard_main(args, shard, q):
    from ygo.goat import GoatPool
    from ygo.ocgcore import CoreLib
    from ygo.features import Vocab
    from ygo.procduel import ensure_factory, pin_to_cpu
    pin_to_cpu(shard)
    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    decks = {n: pool.load_decklist(DECKS[n]) for n in {args.deck_a,
                                                        args.deck_b}}

    def script_factory(pool=pool, seed=args.seed + shard):
        from ygo.heuristics import GoatHeuristicAgent
        return GoatHeuristicAgent(pool, seed=seed)
    vocab = Vocab(pool)
    ensure_factory(core, script_factory, vocab)
    if getattr(args, "engine", "native") == "native":
        try:
            from ygo.native import ensure_native_factory
            ensure_native_factory(core, vocab)
        except RuntimeError as e:  # binary not built: Python child
            print(f"native engine unavailable ({e}); using Python child",
                  flush=True)
    try:  # torch only after the torch-free engine factory exists
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    for g in range(shard, args.games, args.shards):
        try:
            r = play_game(core, decks, args.a, args.b, args.deck_a,
                          args.deck_b, g, args.max_turns, args.seed)
        except Exception as e:  # report and keep going
            r = dict(game=g, result="error", error=repr(e))
        q.put(r)


def summarize(games):
    ok = [g for g in games if g["result"] != "draw" or True]
    ok = [g for g in ok if g["result"] in ("a", "b", "draw")]
    n = len(ok)
    wa = sum(g["result"] == "a" for g in ok)
    wb = sum(g["result"] == "b" for g in ok)
    dr = n - wa - wb
    score = np.array([1.0 if g["result"] == "a" else 0.5
                      if g["result"] == "draw" else 0.0 for g in ok])
    lp_m = np.array([(g["lp_a"] - g["lp_b"]) / 8000.0 for g in ok])
    card_m = np.array([g["cards_a"] - g["cards_b"] for g in ok],
                      dtype=float)

    def elo(s):
        s = min(max(s, 0.5 / max(n, 1)), 1 - 0.5 / max(n, 1))
        return -400.0 * math.log10(1.0 / s - 1.0)
    rng = np.random.default_rng(0)
    boots = []
    if n:
        if DUPLICATE and n >= 4:
            # resample seed pairs, not games: the two games of a pair
            # share the shuffle and are not independent
            byg = sorted(ok, key=lambda g: g["game"])
            pairs = {}
            for g in byg:
                pairs.setdefault(g["game"] // 2, []).append(
                    1.0 if g["result"] == "a" else 0.5 if g["result"] == "draw" else 0.0)
            pv = np.array([np.mean(v) for v in pairs.values()])
            for _ in range(2000):
                idx = rng.integers(0, len(pv), len(pv))
                boots.append(elo(pv[idx].mean()))
        else:
            for _ in range(2000):
                idx = rng.integers(0, n, n)
                boots.append(elo(score[idx].mean()))
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (0, 0))
    return dict(games=n, a=wa, b=wb, draws=dr,
                score=float(score.mean()) if n else 0.5,
                elo_diff=elo(score.mean()) if n else 0.0,
                elo_ci95=[float(lo), float(hi)],
                lp_margin=float(lp_m.mean()) if n else 0.0,
                lp_margin_se=float(lp_m.std(ddof=1) / math.sqrt(n))
                if n > 1 else 0.0,
                card_margin=float(card_m.mean()) if n else 0.0,
                card_margin_se=float(card_m.std(ddof=1) / math.sqrt(n))
                if n > 1 else 0.0,
                mean_turns=float(np.mean([g["turns"] for g in ok]))
                if n else 0.0,
                errors=sum(g["result"] == "error" for g in games))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--deck-a", default="goat_control")
    ap.add_argument("--deck-b", default="goat_control")
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--out", default=None)
    ap.add_argument("--engine", default="native", choices=["native", "python"])
    args = ap.parse_args()
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=shard_main, args=(args, s, q))
             for s in range(args.shards)]
    for p in procs:
        p.start()
    games = []
    t0 = time.time()
    while len(games) < args.games:
        r = q.get()
        games.append(r)
        if r["result"] == "error":
            print(f"game {r['game']}: {r['error']}", flush=True)
            continue
        s = summarize(games)
        print(f"[{len(games):3d}/{args.games}] {s['a']}-{s['b']}-{s['draws']} "
              f"score {s['score']:.3f} elo {s['elo_diff']:+.0f} "
              f"[{s['elo_ci95'][0]:+.0f},{s['elo_ci95'][1]:+.0f}] "
              f"lp {s['lp_margin']:+.2f} cards {s['card_margin']:+.2f} "
              f"| g{r['game']} {r['result']} t{r['turns']} {r['secs']}s "
              f"[{time.time()-t0:.0f}s]", flush=True)
    for p in procs:
        p.join()
    s = summarize(games)
    name_a = f"{args.deck_a}+{args.a}"
    name_b = f"{args.deck_b}+{args.b}"
    print(f"\n{name_a} vs {name_b}: {s['a']}-{s['b']}-{s['draws']}  "
          f"Elo {s['elo_diff']:+.0f} [{s['elo_ci95'][0]:+.0f}, "
          f"{s['elo_ci95'][1]:+.0f}]  LP margin {s['lp_margin']:+.3f} "
          f"+/-{s['lp_margin_se']:.3f}  card margin {s['card_margin']:+.2f} "
          f"+/-{s['card_margin_se']:.2f}  turns {s['mean_turns']:.0f}")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"a": name_a, "b": name_b, "summary": s,
                       "results": {f"{name_a}|{name_b}":
                                   [s["a"], s["b"], s["draws"]]},
                       "games": sorted(games, key=lambda g: g["game"]),
                       "args": vars(args)}, f, indent=1)


if __name__ == "__main__":
    main()
