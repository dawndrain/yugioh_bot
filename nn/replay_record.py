"""Record games for the replay theater, with the search's view of every
decision.

For each decision the record holds the board before it (omniscient),
the prompt, the acting player, and, when the actor is a search agent,
its analysis: every candidate in words with prior, visits, value and
improved-policy probability, the chosen one, simulations spent and wall
time. The narration lines produced by the engine between decisions are
attached to the following decision. That is what makes a replay useful
for finding bugs: a bot that keeps passing, decisions that get a full
budget for nothing, moves the prior liked that search rejected.

Usage:
  .venv/bin/python nn/replay_record.py --p0 gy48:runs/r5/models/gen14.pt --p1 script \
      --deck0 goat_control --deck1 goat_control --seed 5 --out replays/r5g14_vs_script.json
Agent specs are arena.py's.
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
from ygo import messages as M  # noqa: E402
from ygo.describe import describe, prompt_title  # noqa: E402
from ygo.duel import Duel  # noqa: E402
from ygo.features import Vocab  # noqa: E402
from ygo.goat import GoatPool  # noqa: E402
from ygo.ocgcore import CoreLib  # noqa: E402
from ygo.render import Narrator, board_json  # noqa: E402
from ygo.state import heuristic_eval, snapshot  # noqa: E402


def _request_obj(request):
    """A parsed messages.Request for a Python request or a NativeRequest."""
    if hasattr(request, "raw") and not hasattr(request, "options") \
            and not isinstance(request, M.Request):
        return M.parse_request(request.msg, request.raw)
    return request


def principal_variation(child, root_player, db, max_depth=14):
    """Follow the most-visited child from `child` downwards. Returns
    (steps, leaf): steps are dicts l(abel) p(layer) v(isits) q (value in
    the root actor's view); leaf is the node the line ends at."""
    rs = 1.0 if root_player == 0 else -1.0
    out, node, d = [], child, 0
    while node is not None and node.children and d < max_depth:
        best, bi = None, -1
        for j, c in enumerate(node.children):
            if c is not None and (best is None or c.visits > best.visits):
                best, bi = c, j
        if best is None or best.visits == 0:
            break
        try:
            label = describe(_request_obj(node.request), node.responses[bi], db)
        except Exception:
            label = node.responses[bi].hex()
        out.append(dict(l=label, p=node.player, v=int(best.visits),
                        q=round(rs * best.q(), 3) if best.visits else None,
                        a=len(getattr(best, "auto", ()) or ())))
        node, d = best, d + 1
    leaf = None
    if node is not None:
        if node.terminal_value is not None:
            leaf = dict(d=d, t=rs * node.terminal_value)
        elif node.heur is not None:
            leaf = dict(d=d, h=round(rs * node.heur, 3))
            if any(c is not None and c.visits for c in node.children):
                leaf["more"] = True  # line cut at max_depth, tree goes on
    return out, leaf


def analysis(agent, request, db):
    """Per-candidate search statistics from a GumbelAgent's last root,
    each with the principal variation below it."""
    root = getattr(agent, "last_root", None)
    if root is None or not root.responses:
        return None
    req = _request_obj(root.request or request)
    sign = 1.0 if root.player == 0 else -1.0
    logits = root.logits if root.logits is not None else [0.0] * len(root.responses)
    mx = max(logits)
    pri = [math.exp(l - mx) for l in logits]
    tot = sum(pri) or 1.0
    pri = [p / tot for p in pri]
    try:
        improved = agent.search.improved_policy(root).tolist()
    except Exception:
        improved = [0.0] * len(root.responses)
    rows = []
    for i, resp in enumerate(root.responses):
        c = root.children[i]
        try:
            label = describe(req, resp, db)
        except Exception:
            label = resp.hex()
        row = dict(
            label=label, prior=round(pri[i], 4),
            visits=int(c.visits) if c is not None else 0,
            q=round(sign * c.q(), 4) if c is not None and c.visits else None,
            pi=round(improved[i], 4) if i < len(improved) else None,
            chosen=(resp == agent.last_response))
        if c is not None and c.visits:
            row["pv"], row["leaf"] = principal_variation(c, root.player, db)
        rows.append(row)
    root_q = round(sign * root.q(), 4) if root.visits else None
    return dict(candidates=rows, sims=int(getattr(agent, "last_sims", 0)),
                transpositions=int(getattr(agent, "last_transpositions", 0)),
                rejected=int(getattr(agent, "last_rejected", 0)),
                ms=round(float(getattr(agent, "last_ms", 0.0)), 1),
                root_q=root_q, visits=int(root.visits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", default="gy48:models/sl_gs48_mix.pt")
    ap.add_argument("--p1", default="script")
    ap.add_argument("--deck0", default="goat_control")
    ap.add_argument("--deck1", default="goat_control")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=120)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default="native", choices=["native", "python"])
    args = ap.parse_args()

    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    vocab = Vocab(pool)
    from ygo.procduel import ensure_factory

    def script_factory(pool=pool):
        from ygo.heuristics import GoatHeuristicAgent
        return GoatHeuristicAgent(pool, seed=args.seed)
    ensure_factory(core, script_factory, vocab)
    if args.engine == "native":
        from ygo.native import ensure_native_factory
        ensure_native_factory(core, vocab)
    decks = {n: pool.load_decklist(p) for n, p in DECKS.items()}
    names = (f"{args.deck0}+{args.p0}", f"{args.deck1}+{args.p1}")
    duel = Duel(core, decks[args.deck0], decks[args.deck1], seed=args.seed)
    agents = [make_agent(args.p0, seed=args.seed * 7 + 1),
              make_agent(args.p1, seed=args.seed * 7 + 2)]
    narrator = Narrator(core.db, p_names=names)
    steps = []
    pending = []
    seen_events = 0
    card_codes = set()
    from collections import Counter
    seen, seen_turn = Counter(), -1
    t_game = time.time()
    while True:
        request = duel.next_request()
        for e in duel.events[seen_events:]:
            line = narrator.line(e)
            if line:
                pending.append(line)
        seen_events = len(duel.events)
        if request is None or duel.turn > args.max_turns \
                or len(duel.responses) > 4000:
            break
        if duel.turn != seen_turn:
            seen.clear()
            seen_turn = duel.turn
        seen[duel._last_raw] += 1
        if seen[duel._last_raw] > 25:
            duel.winner = 2
            break
        board = board_json(duel, core.db)
        for b in board:
            card_codes.update(b["hand"] + b["grave"] + b["removed"])
            card_codes.update(z["c"] for z in b["mzone"] + b["szone"] if z)
        players = snapshot(duel)
        heur = [round(math.tanh(heuristic_eval(players, p)), 4)
                for p in (0, 1)]
        t0 = time.perf_counter()
        resp = agents[request.player].act(duel, request)
        dt = (time.perf_counter() - t0) * 1000
        an = analysis(agents[request.player], request, core.db)
        try:
            chosen = describe(request, resp, core.db)
        except Exception:
            chosen = resp.hex()
        title = prompt_title(request, core.db,
                             getattr(duel, 'last_select_hint', 0))
        if (title.startswith("Select cards (") and title.endswith(")")
                and steps and steps[-1]["chosen"].startswith("Attack with")):
            title = "Select attack target"  # the core sends no hint here
        steps.append(dict(
            i=len(steps), nresp=len(duel.responses),
            turn=duel.turn, phase=duel.phase,
            turn_player=duel.turn_player, player=request.player,
            prompt=title,
            kind=type(request).__name__, log=pending, board=board,
            heur=heur, chosen=chosen, ms=round(dt, 1), analysis=an))
        pending = []
        duel.respond(resp)
    players = snapshot(duel)
    steps.append(dict(i=len(steps), turn=duel.turn, phase=duel.phase,
                      turn_player=duel.turn_player, player=None,
                      prompt="Game over", kind="end",
                      log=pending or ["(game end)"],
                      board=board_json(duel, core.db),
                      heur=[0, 0], chosen=None, ms=0, analysis=None))
    for ag in agents:
        if hasattr(ag, "close"):
            ag.close()
    names_map = {}
    for c in card_codes:
        row = core.db.cards.get(c)
        names_map[c] = dict(name=core.db.name(c),
                            img=(row["alias"] if row and row["alias"] else c),
                            type=row["type"] if row else 0)
    out = dict(players=list(names), decks=[args.deck0, args.deck1],
               seed=args.seed, winner=duel.winner, turns=duel.turn,
               replay=dict(seed4=list(duel.seed),
                           decks=[[list(t[0]), list(t[1])] for t in duel._decks],
                           flags=duel._flags, lp0=duel._lp),
               responses=[r.hex() for r in duel.responses],
               decisions=len(duel.responses), lp=[players[0].lp,
                                                    players[1].lp],
               secs=round(time.time() - t_game, 1), steps=steps,
               cards=names_map)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f)
    n_an = sum(1 for s in steps if s["analysis"])
    print(f"recorded {len(steps)} steps ({n_an} analysed) -> {args.out}; "
          f"winner {duel.winner}, turns {duel.turn}, {out['secs']}s")
    duel.close()


if __name__ == "__main__":
    main()
