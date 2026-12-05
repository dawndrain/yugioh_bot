"""Where does search time go? Times the legacy replay-fork MCTS against
the Gumbel/process-snapshot search at fixed positions along a scripted
game, and reports the replay-fork cost curve. Run after touching
ygo/search.py or ygo/procduel.py.

Usage: .venv/bin/python nn/bench_search.py [--sims 48]
"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from ygo.duel import Duel, candidate_responses  # noqa: E402
from ygo.goat import GoatPool  # noqa: E402
from ygo.heuristics import GoatHeuristicAgent  # noqa: E402
from ygo.mcts import MCTS, ScriptMCTS  # noqa: E402
from ygo.ocgcore import CoreLib  # noqa: E402
from ygo.search import ExpertPriors, GumbelSearch, PlainPriors  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=48)
    ap.add_argument("--positions", default="100,300,600,900")
    args = ap.parse_args()
    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    d0 = pool.load_decklist("decks/goat_control_pwcq87_1st.ydk")
    d1 = pool.load_decklist("decks/chaos_turbo_flc41_3rd.ydk")
    agents = [GoatHeuristicAgent(pool, seed=1),
              GoatHeuristicAgent(pool, seed=2)]
    duel = Duel(core, d0, d1, seed=3)
    targets = [int(x) for x in args.positions.split(",")]
    print(f"{args.sims} sims per search; ms per search")
    print("resps turn cands | replay-fork | legacy uct  legacy exit | "
          "gumbel plain  gumbel script")
    ti = 0
    while ti < len(targets):
        req = duel.next_request()
        if req is None:
            break
        k = len(candidate_responses(req, random.Random(0), 10))
        if len(duel.responses) >= targets[ti] and k >= 4:
            ti += 1
            t = time.perf_counter()
            for _ in range(5):
                duel.fork().close()
            fk = (time.perf_counter() - t) / 5 * 1000
            row = []
            for m in (MCTS(sims=args.sims, seed=0, max_parked=48),
                      ScriptMCTS(GoatHeuristicAgent(pool, seed=5),
                                 sims=args.sims, seed=0, max_parked=48)):
                t = time.perf_counter()
                m.search(duel, req)
                row.append((time.perf_counter() - t) * 1000)

            def sf():
                return GoatHeuristicAgent(pool, seed=5)
            for g in (GumbelSearch(PlainPriors(), sims=args.sims, seed=0),
                      GumbelSearch(ExpertPriors(), sims=args.sims, seed=0)):
                t = time.perf_counter()
                g.search(duel, req, script_factory=sf)
                row.append((time.perf_counter() - t) * 1000)
                g.close()
            print(f"{len(duel.responses):5d} {duel.turn:4d} {k:5d} | "
                  f"{fk:11.1f} | {row[0]:10.0f} {row[1]:12.0f} | "
                  f"{row[2]:12.0f} {row[3]:13.0f}", flush=True)
        duel.respond(agents[req.player].act(duel, req))


if __name__ == "__main__":
    main()
