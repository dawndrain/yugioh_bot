"""Smoke test: two tournament goat decks, random vs random, full duels."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from ygo.duel import Duel, RandomAgent
from ygo.goat import GoatPool
from ygo.ocgcore import CoreLib


def main():
    core = CoreLib(verbose_errors=True)
    pool = GoatPool(core.db)

    deck_a = pool.load_decklist("decks/goat_control_pwcq87_1st.ydk")
    deck_b = pool.load_decklist("decks/chaos_turbo_flc41_3rd.ydk")
    for label, deck in [("goat control", deck_a), ("chaos turbo", deck_b)]:
        problems = pool.validate(*deck)
        print(f"{label}: {len(deck[0])} main / {len(deck[1])} extra; "
              f"{'OK' if not problems else problems}")

    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    wins = [0, 0, 0]
    t0 = time.time()
    total_decisions = 0
    for g in range(n_games):
        duel = Duel(core, deck_a, deck_b, seed=1000 + g)
        agents = [RandomAgent(seed=g * 2), RandomAgent(seed=g * 2 + 1)]
        winner = duel.run(agents)
        total_decisions += len(duel.responses)
        w = 2 if winner is None else winner
        wins[w] += 1
        print(f"game {g}: winner={winner} reason={duel.win_reason} "
              f"turns={duel.turn} decisions={len(duel.responses)}")
        duel.close()
    dt = time.time() - t0
    print(f"\n{n_games} games in {dt:.2f}s "
          f"({total_decisions / dt:.0f} decisions/s); "
          f"P0 {wins[0]} / P1 {wins[1]} / draw {wins[2]}")


if __name__ == "__main__":
    main()
