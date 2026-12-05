# LEGACY (replay-fork MCTS, visit-count targets). Superseded by selfplay.py
# (Gumbel search over process snapshots); kept for comparison.
"""Self-play data generation: MCTS vs MCTS, recording (state, candidate
actions, visit distribution, outcome, heuristic) at every multi-candidate
decision. Shards are .npz files under data/.

Usage: .venv/bin/python nn/selfplay.py --games 50 --sims 48 --workers 8
"""
import argparse
import math
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from ygo.duel import Duel
from ygo.features import (MAX_ACTIONS, Vocab, encode_actions, encode_state)
from ygo.goat import GoatPool
from ygo.mcts import MCTS, terminal_value
from ygo.ocgcore import CoreLib
from ygo.state import heuristic_eval, snapshot

DECKS = {
    "goat_control": "decks/goat_control_pwcq87_1st.ydk",
    "chaos_turbo": "decks/chaos_turbo_flc41_3rd.ydk",
    "warrior": "decks/warrior_flc41_1st.ydk",
    "panda_burn": "decks/panda_burn_pwcq89_3rd.ydk",
}


def make_mcts(args, seed, pool=None):
    if getattr(args, "teacher", None) == "script":
        from ygo.heuristics import GoatHeuristicAgent
        from ygo.mcts import ScriptMCTS
        return ScriptMCTS(GoatHeuristicAgent(pool, seed=seed),
                          sims=args.sims, cap=args.cap, seed=seed,
                          max_parked=48)
    if getattr(args, "model", None):
        from ygo.nnagent import NetWrapper, NeuralMCTS
        if not hasattr(make_mcts, "_wrapper"):
            make_mcts._wrapper = NetWrapper(args.model,
                                            device=args.device)
        return NeuralMCTS(make_mcts._wrapper, sims=args.sims,
                          cap=args.cap, seed=seed, max_parked=48)
    return MCTS(sims=args.sims, cap=args.cap, seed=seed, max_parked=48)


def play_one(core, pool, vocab, decks, seed, sims, cap, temp_decisions=8,
             mcts=None):
    """AlphaZero-style self-play game with a single shared search tree
    reused across decisions (perfect info, so one tree serves both
    players); parked engine forks persist between decisions too."""
    rng = random.Random(seed)
    names = rng.sample(list(decks), 2)
    duel = Duel(core, decks[names[0]], decks[names[1]], seed=seed)
    if mcts is None:
        mcts = MCTS(sims=sims, cap=cap, seed=seed, max_parked=48)
    samples = []
    n_decisions = 0
    tree, resp_len = None, 0
    while True:
        request = duel.next_request()
        if request is None or duel.turn > 120:
            break
        root = tree
        if root is not None:
            for resp in duel.responses[resp_len:]:
                if root is None or root.terminal_value is not None:
                    root = None
                    break
                try:
                    root = root.children[root.responses.index(resp)]
                except ValueError:
                    root = None
                    break
        if root is not None and root.key is not None:
            # transposition merges can hand back a node from a line whose
            # hidden RNG stream diverged from this game: verify
            try:
                if duel.state_key() != root.key:
                    root = None
            except Exception:
                root = None
        if root is None or root.terminal_value is not None \
                or not root.responses:
            root = mcts._make_node(duel, request)
        if len(root.responses) <= 1:
            # record BEFORE responding so the walk consumes our response
            tree, resp_len = root, len(duel.responses)
            if root.responses:
                duel.respond(root.responses[0])
            continue
        for _ in range(sims):
            mcts._simulate(root, duel.fork)
        visits = np.array([c.visits if c else 0 for c in root.children],
                          dtype=np.float32)
        cards, glob = encode_state(duel, vocab, request.player)
        acts = encode_actions(request, root.responses, vocab)
        heur = math.tanh(heuristic_eval(snapshot(duel), request.player))
        samples.append(dict(cards=cards, glob=glob, actions=acts,
                            visits=visits, player=request.player,
                            heuristic=heur))
        n_decisions += 1
        # temperature 1 for the first few decisions, then greedy
        if n_decisions <= temp_decisions:
            probs = visits / max(visits.sum(), 1)
            choice = int(np.random.default_rng(seed + n_decisions)
                         .choice(len(probs), p=probs))
        else:
            choice = int(visits.argmax())
        tree, resp_len = root, len(duel.responses)
        duel.respond(root.responses[choice])
    for node in mcts._parked_order:
        if node.parked is not None:
            node.parked.close()
            node.parked = None
    mcts._parked_order.clear()
    winner = duel.winner if duel.winner is not None else 2
    z0 = terminal_value(winner)  # from player 0's perspective
    duel.close()
    out = []
    for s in samples:
        z = z0 if s["player"] == 0 else -z0
        s["z"] = np.float32(z)
        s["residual"] = np.float32(z - s["heuristic"])
        out.append(s)
    return out, names, winner


def pack(samples):
    n = len(samples)
    from ygo.features import ACTION_CARDS, CARD_INT_COLS, MAX_CARDS
    cards = np.zeros((n, MAX_CARDS, CARD_INT_COLS), dtype=np.int32)
    glob = np.zeros((n, 16), dtype=np.float32)
    actions = np.zeros((n, MAX_ACTIONS, 3 + ACTION_CARDS), dtype=np.int32)
    mask = np.zeros((n, MAX_ACTIONS), dtype=bool)
    policy = np.zeros((n, MAX_ACTIONS), dtype=np.float32)
    z = np.zeros(n, dtype=np.float32)
    residual = np.zeros(n, dtype=np.float32)
    heur = np.zeros(n, dtype=np.float32)
    for i, s in enumerate(samples):
        a = min(len(s["visits"]), MAX_ACTIONS)
        cards[i] = s["cards"]
        glob[i] = s["glob"]
        actions[i, :a] = s["actions"][:a]
        mask[i, :a] = True
        v = s["visits"][:a]
        policy[i, :a] = v / max(v.sum(), 1)
        z[i] = s["z"]
        residual[i] = s["residual"]
        heur[i] = s["heuristic"]
    return dict(cards=cards, glob=glob, actions=actions, mask=mask,
                policy=policy, z=z, residual=residual, heuristic=heur)


def worker(args, worker_id):
    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    vocab = Vocab(pool)
    decks = {n: pool.load_decklist(p) for n, p in DECKS.items()}
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    all_samples = []
    stats = []
    for g in range(args.games):
        seed = args.seed + worker_id * 1_000_000 + g
        try:
            samples, names, winner = play_one(
                core, pool, vocab, decks, seed, args.sims, args.cap,
                mcts=make_mcts(args, seed, pool=pool))
        except Exception as e:
            print(f"[w{worker_id}] game {g} failed: {e!r}", flush=True)
            continue
        all_samples.extend(samples)
        stats.append((names, winner))
        if (g + 1) % 5 == 0 or g == args.games - 1:
            print(f"[w{worker_id}] {g+1}/{args.games} games, "
                  f"{len(all_samples)} samples, "
                  f"{(time.time()-t0)/(g+1):.1f}s/game", flush=True)
    if all_samples:
        path = os.path.join(args.out,
                            f"shard_{args.seed}_{worker_id}.npz")
        np.savez_compressed(path, **pack(all_samples))
        print(f"[w{worker_id}] wrote {path} ({len(all_samples)} samples)",
              flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20, help="games per worker")
    ap.add_argument("--sims", type=int, default=48)
    ap.add_argument("--cap", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    ap.add_argument("--model", default=None,
                    help="checkpoint for net-guided (PUCT) selfplay")
    ap.add_argument("--teacher", default=None, choices=[None, "script"],
                    help="'script': expert-iteration teacher (scripted "
                         "goat agent priors inside PUCT)")
    ap.add_argument("--device", default="cpu",
                    help="net device for selfplay workers (cpu is best "
                         "when many workers share the machine)")
    args = ap.parse_args()
    if args.workers <= 1:
        worker(args, 0)
        return
    import multiprocessing as mp
    procs = [mp.Process(target=worker, args=(args, w))
             for w in range(args.workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
