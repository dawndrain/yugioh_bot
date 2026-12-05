"""Behavior-cloning data: script-vs-script games, one-hot policy targets
on the scripted agent's chosen move. Same .npz format as selfplay.py.

Usage: .venv/bin/python nn/clone_data.py --games 500 --seed 0 --out data_clone
(launch several processes with different seeds for parallelism)
"""
import argparse
import math
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from selfplay import DECKS, pack
from ygo.duel import Duel, candidate_responses
from ygo.features import Vocab, encode_actions, encode_state
from ygo.goat import GoatPool
from ygo.heuristics import GoatHeuristicAgent
from ygo.mcts import terminal_value
from ygo.ocgcore import CoreLib
from ygo.state import heuristic_eval, snapshot


def play_one(core, pool, vocab, decks, seed):
    rng = random.Random(seed)
    names = rng.sample(list(decks), 2)
    duel = Duel(core, decks[names[0]], decks[names[1]], seed=seed)
    agents = [GoatHeuristicAgent(pool, seed=seed * 2 + i) for i in (0, 1)]
    samples = []
    while True:
        request = duel.next_request()
        if request is None or duel.turn > 120 or len(duel.responses) > 3000:
            break
        response = agents[request.player].act(duel, request)
        responses = candidate_responses(request, rng, cap=11)
        if response not in responses:
            responses.append(response)
        if len(responses) > 1:
            cards, glob = encode_state(duel, vocab, request.player)
            acts = encode_actions(request, responses, vocab)
            visits = np.zeros(len(responses), dtype=np.float32)
            visits[responses.index(response)] = 1.0
            heur = math.tanh(heuristic_eval(snapshot(duel), request.player))
            samples.append(dict(cards=cards, glob=glob, actions=acts,
                                visits=visits, player=request.player,
                                heuristic=heur))
        duel.respond(response)
    winner = duel.winner if duel.winner is not None else 2
    z0 = terminal_value(winner)
    duel.close()
    for s in samples:
        z = z0 if s["player"] == 0 else -z0
        s["z"] = np.float32(z)
        s["residual"] = np.float32(z - s["heuristic"])
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data_clone")
    args = ap.parse_args()
    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    vocab = Vocab(pool)
    decks = {n: pool.load_decklist(p) for n, p in DECKS.items()}
    os.makedirs(args.out, exist_ok=True)
    all_samples = []
    t0 = time.time()
    for g in range(args.games):
        try:
            all_samples.extend(play_one(core, pool, vocab, decks,
                                        args.seed * 1_000_000 + g))
        except Exception as e:
            print(f"game {g} failed: {e!r}", flush=True)
        if (g + 1) % 50 == 0:
            print(f"{g+1}/{args.games}, {len(all_samples)} samples, "
                  f"{(time.time()-t0)/(g+1):.2f}s/game", flush=True)
    path = os.path.join(args.out, f"clone_{args.seed}.npz")
    np.savez_compressed(path, **pack(all_samples))
    print(f"wrote {path} ({len(all_samples)} samples)", flush=True)


if __name__ == "__main__":
    main()
