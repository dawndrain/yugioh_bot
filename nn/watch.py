"""Spectate a bot game with narration; optionally record it as JSON for
the replay viewer.

Usage:
  /usr/bin/python3 nn/watch.py --p0 script --p1 random --deck0 goat_control
  .venv/bin/python nn/watch.py --p0 "nnmcts48:models/v1c.pt" --p1 script \
      --record replays/game.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from arena import DECKS, make_agent
from ygo.duel import Duel
from ygo.goat import GoatPool
from ygo.ocgcore import CoreLib
from ygo.render import Narrator, board_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", default="script")
    ap.add_argument("--p1", default="random")
    ap.add_argument("--deck0", default="goat_control")
    ap.add_argument("--deck1", default="chaos_turbo")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=120)
    ap.add_argument("--record", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    decks = {n: pool.load_decklist(p) for n, p in DECKS.items()}
    names = (f"{args.deck0}+{args.p0}", f"{args.deck1}+{args.p1}")
    duel = Duel(core, decks[args.deck0], decks[args.deck1], seed=args.seed)
    agents = [make_agent(args.p0, seed=args.seed),
              make_agent(args.p1, seed=args.seed + 1)]
    narrator = Narrator(core.db, p_names=names)

    steps = []          # recorded steps for the viewer
    pending_lines = []
    seen_events = 0

    def flush_events():
        nonlocal seen_events
        for e in duel.events[seen_events:]:
            line = narrator.line(e)
            if line:
                pending_lines.append(line)
                if not args.quiet:
                    print(line, flush=True)
        seen_events = len(duel.events)

    while True:
        request = duel.next_request()
        flush_events()
        if request is None or duel.turn > args.max_turns \
                or len(duel.responses) > 4000:
            break
        if args.record and pending_lines:
            steps.append({"log": pending_lines[:],
                          "board": board_json(duel, core.db)})
            pending_lines.clear()
        duel.respond(agents[request.player].act(duel, request))
    if args.record:
        steps.append({"log": pending_lines[:] or ["(game end)"],
                      "board": board_json(duel, core.db)})
        codes = sorted({c for _, d in decks.items()
                        for lst in d for c in lst})
        extra_codes = {e2["code"] if isinstance(e2, dict) else 0
                       for s in steps for e2 in ()}
        card_names = {}
        for s in steps:
            for b in s["board"]:
                for c in b["hand"] + b["grave"] + b["removed"]:
                    card_names[c] = core.db.name(c)
                for z in b["mzone"] + b["szone"]:
                    if z:
                        card_names[z["c"]] = core.db.name(z["c"])
        os.makedirs(os.path.dirname(args.record) or ".", exist_ok=True)
        with open(args.record, "w") as f:
            json.dump({"players": list(names), "steps": steps,
                       "names": card_names,
                       "winner": duel.winner}, f)
        print(f"\nrecorded {len(steps)} steps -> {args.record}")
    print(f"\nresult: winner={duel.winner} "
          f"({'draw' if duel.winner in (2, None) else names[duel.winner]}), "
          f"turns={duel.turn}, decisions={len(duel.responses)}")
    duel.close()


if __name__ == "__main__":
    main()
