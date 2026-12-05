"""Re-search one position of a recorded replay with a bigger budget and
print the tree: every root candidate with its principal variation, and
(optionally) the alternatives one ply below the top candidates.

  .venv/bin/python nn/inspect_position.py replays/qq_goat_mirror_41.json --step 93 --sims 400
  .venv/bin/python nn/inspect_position.py replays/qq_goat_mirror_41.json --find "Chain: Black Luster" --turn 9 --sims 800 --expand 2

--step is the step index in the recording (the i field). --find/--turn
locate a step by the chosen label instead. The agent defaults to the one
that played the position in the recording, with its sim count replaced.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from ygo.features import Vocab  # noqa: E402
from ygo.goat import GoatPool  # noqa: E402
from ygo.ocgcore import CoreLib  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay")
    ap.add_argument("--step", type=int)
    ap.add_argument("--find", help="substring of the chosen label")
    ap.add_argument("--turn", type=int, help="with --find: restrict to a turn")
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--spec", help="agent spec, default: the recording's")
    ap.add_argument("--depth", type=int, default=20, help="PV length")
    ap.add_argument("--expand", type=int, default=0,
                    help="show the replies below the top N candidates")
    args = ap.parse_args()
    # the search caps its budget at YGO_SIMS_PER_CAND per candidate (16 by
    # default); lift the cap so --sims is the real budget
    os.environ["YGO_SIMS_PER_CAND"] = str(args.sims)
    d = json.load(open(args.replay))
    if "responses" not in d:
        raise SystemExit("this recording predates replay keys; re-record it")
    steps = d["steps"]
    if args.step is None:
        hits = [s for s in steps if args.find and args.find in (s["chosen"] or "")
                and (args.turn is None or s["turn"] == args.turn)]
        if not hits:
            raise SystemExit("no step matches")
        step = hits[0]
    else:
        step = steps[args.step]
    i = step["i"]
    spec = args.spec or d["players"][step["player"]].split("+", 1)[1]
    spec = re.sub(r"^(g[a-z]*)\d+", lambda m: f"{m.group(1)}{args.sims}", spec)
    print(f"step {i}: turn {step['turn']} {step['prompt']} (player {step['player']}), "
          f"recorded choice: {step['chosen']}\nagent: {spec}")

    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    vocab = Vocab(pool)
    from ygo.procduel import ensure_factory

    def script_factory(pool=pool):
        from ygo.heuristics import GoatHeuristicAgent
        return GoatHeuristicAgent(pool, seed=1)
    ensure_factory(core, script_factory, vocab)
    from ygo.duel import Duel
    key = d["replay"]
    decks = [(m, e) for m, e in key["decks"]]
    responses = [bytes.fromhex(h) for h in d["responses"][:step["nresp"]]]
    # the Python engine replays a recording exactly (the native child's
    # REPLAY has been seen to diverge late in a game), and the recorder
    # played its main game on it
    game = Duel(core, decks[0], decks[1], flags=key["flags"], lp=key["lp0"],
                _seed4=key["seed4"])
    for r in responses:
        if game.next_request() is None:
            raise SystemExit("game ended before the requested step")
        game.respond(r)
    request = game.next_request()
    if request is None:
        raise SystemExit("position has no pending request")
    if request.player != step["player"] or type(request).__name__ != step["kind"]:
        raise SystemExit(f"replay mismatch: engine at player {request.player} "
                         f"{type(request).__name__}, recording says player "
                         f"{step['player']} {step['kind']}")
    from arena import make_agent
    from replay_record import analysis, principal_variation, _request_obj
    from ygo.describe import describe, prompt_title
    agent = make_agent(spec, seed=d["seed"] * 7 + 1 + step["player"])
    req = _request_obj(request)
    print(f"engine says: {prompt_title(req, core.db)} for player {request.player}")
    resp = agent.act(game, request)
    an = analysis(agent, request, core.db)
    if an is None:
        raise SystemExit(f"no search at this prompt (single candidate?); agent chose {describe(req, resp, core.db)}")
    rq = "–" if an["root_q"] is None else f"{an['root_q']:+.3f}"
    print(f"\n{an['sims']} sims, {an['ms']} ms, root value {rq}, "
          f"chose: {describe(req, resp, core.db)}\n")
    rows = sorted(an["candidates"], key=lambda c: -c["visits"])
    for c in rows:
        q = "   –  " if c["q"] is None else f"{c['q']:+.3f}"
        print(f"{'▶' if c['chosen'] else ' '} {c['label']:<48} prior {100*c['prior']:5.1f}%  "
              f"visits {c['visits']:4d}  value {q}  π {100*(c['pi'] or 0):5.1f}%")
        if c.get("pv"):
            line = "  ↳ " + " › ".join(
                f"{'you' if x['p'] == request.player else 'opp'}: {x['l']} [{x['q']:+.2f}, {x['v']}v]"
                + (f" (+{x['a']} forced)" if x.get('a') else "")
                for x in c["pv"][:args.depth])
            leaf = c.get("leaf") or {}
            if "t" in leaf:
                line += f"  ⇒ game over ({'win' if leaf['t'] > 0 else 'loss' if leaf['t'] < 0 else 'draw'})"
            elif "h" in leaf:
                line += (f"  ⇒ … line cut at {leaf['d']} plies (node value {leaf['h']:+.3f})"
                         if leaf.get("more") else
                         f"  ⇒ leaf after {leaf['d']} plies, heuristic {leaf['h']:+.3f}")
            print(line)
    if args.expand:
        root = agent.last_root
        rs = 1.0 if root.player == 0 else -1.0
        order = sorted(range(len(root.responses)),
                       key=lambda j: -(root.children[j].visits if root.children[j] else 0))
        for j in order[:args.expand]:
            child = root.children[j]
            if child is None or not child.children:
                continue
            print(f"\nreplies below '{rows[0]['label'] if j == order[0] else describe(req, root.responses[j], core.db)}' "
                  f"(player {child.player} to move):")
            creq = _request_obj(child.request)
            subs = sorted(((k, g) for k, g in enumerate(child.children) if g is not None and g.visits),
                          key=lambda kg: -kg[1].visits)
            for k, g in subs:
                pv, leaf = principal_variation(g, root.player, core.db, max_depth=8)
                tail = " › ".join(x["l"] for x in pv[:6])
                print(f"    {describe(creq, child.responses[k], core.db):<44} visits {g.visits:4d}  "
                      f"value {rs*g.q():+.3f}   {tail}")


if __name__ == "__main__":
    main()
