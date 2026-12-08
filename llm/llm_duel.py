"""Two Claude models play one duel; the game is recorded for the viewer.

Each seat is a ClaudeAgent (ygo/llmagent.py): one stateless model call per
real decision, through the `claude -p` CLI unless ANTHROPIC_API_KEY is set.
The record holds the omniscient board before every engine prompt, the
options the model saw, what it chose and why, its table talk and private
note, and the tokens and dollars each call cost.

Usage:
  .venv/bin/python llm/llm_duel.py --deck0 chaos_turbo --deck1 teledad \
      --p0 sonnet:medium --p1 sonnet:medium --seed 1 \
      --out replays/llm/chaos_vs_teledad_s1.json
  .venv/bin/python viewer/build_replays.py --template llm \
      --out replays/llm/theater.html replays/llm/*.json

Decks are the names in ygo/pool.py DECKS. A player spec is
<model>[:<effort>[:<variant>]]: model is haiku, sonnet, opus, fable or a
full id; variant is v2 (default: rules block, fuller log, stateless with a
private note), v2chat (the same in one conversation per duel) or v1 (the
first prompt, kept for comparisons).
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import ygo.duel as duel_mod  # noqa: E402
from ygo.describe import describe, prompt_title  # noqa: E402
from ygo.duel import Duel  # noqa: E402
from ygo.llmagent import ClaudeAgent, clean  # noqa: E402
from ygo.ocgcore import CoreLib  # noqa: E402
from ygo.pool import DECKS, deck_notes, duel_flags, load_deck, rules_for  # noqa: E402
from ygo.combos import deck_lines  # noqa: E402
from ygo.llmagent import _CleanDB as _LinesDB  # noqa: E402
from ygo.render import Narrator, board_json  # noqa: E402
from ygo.state import heuristic_eval, snapshot  # noqa: E402


VARIANTS = {"v1": ("v1", "note"), "v2": ("v2", "note"),
            "v2chat": ("v2", "chat"), "v3": ("v3", "note"),
            "v3chat": ("v3", "chat")}
DEFAULT_VARIANT = "v3chat"


def parse_spec(spec):
    """<model>[:<effort>[:<variant>]] -> (model, effort, style, memory)."""
    parts = spec.split(":")
    model = parts[0]
    effort = parts[1] if len(parts) > 1 and parts[1] else None
    style, memory = VARIANTS[parts[2] if len(parts) > 2 else DEFAULT_VARIANT]
    return model, effort, style, memory


def play(args, core=None, log=print):
    """Play and record one game. Returns the record dict."""
    core = core or CoreLib(verbose_errors=False)
    duel_mod.SET_SPELLS = True  # setting a spell as a bluff is a real option
    names = [f"{DECKS[d][1].split(' (')[0]} · {s}"
             for d, s in ((args.deck0, args.p0), (args.deck1, args.p1))]
    if names[0] == names[1]:
        names = [names[0] + " (A)", names[1] + " (B)"]
    decks = [load_deck(args.deck0, core.db), load_deck(args.deck1, core.db)]
    rules = rules_for(args.deck0, args.deck1)
    flags = duel_flags(rules)
    stacks = [getattr(args, "stack0", None), getattr(args, "stack1", None)]
    if any(stacks):
        # a stacked opening: shuffle here, put the named cards where the
        # opening hand is drawn from, and hand the engine the fixed order
        import random
        rng = random.Random(args.seed)
        seed4 = [rng.getrandbits(64) or 1 for _ in range(4)]
        fixed = []
        for (main, extra), want in zip(decks, stacks):
            main = list(main)
            rng.shuffle(main)
            top = []
            for nm in [w.strip().lower() for w in (want or "").split(",")
                       if w.strip()]:
                k = next(i for i, c in enumerate(main)
                         if clean(core.db.name(c)).lower() == nm)
                top.append(main.pop(k))
            fixed.append((main + top, list(extra)))  # drawn from the end
        duel = Duel(core, fixed[0], fixed[1], _seed4=seed4, flags=flags)
    else:
        duel = Duel(core, decks[0], decks[1], seed=args.seed, flags=flags)
    agents = []
    for i, (spec, d, od) in enumerate(((args.p0, args.deck0, args.deck1),
                                       (args.p1, args.deck1, args.deck0))):
        model, effort, style, memory = parse_spec(spec)
        agents.append(ClaudeAgent(
            style=style, memory=memory,
            strict=getattr(args, "strict", False),
            deck_notes=None if getattr(args, "no_notes", False) else deck_notes(d),
            model=model, effort=effort, seed=args.seed * 7 + 1 + i,
            name=names[i], verbose=False, deck_name=DECKS[d][1],
            opp_deck_name=DECKS[od][1], backend=args.backend, rules=rules,
            lines=None if getattr(args, "no_lines", False) else
            deck_lines(d, _LinesDB(core.db), decks[i][0] + decks[i][1],
                       verified_only=True)))
    from ygo.gamelog import GameLog
    from ygo.llmagent import _CleanDB
    glog = GameLog(_CleanDB(core.db), p_names=names)  # omniscient, for viewers
    steps, pending, acts, seen_events = [], [], [], 0
    card_codes = set()
    t_game = time.time()

    def record():
        players = snapshot(duel)
        cards = {}
        for c in card_codes:
            row = core.db.cards.get(c)
            cards[c] = dict(name=clean(core.db.name(c)),
                            img=(row["alias"] if row and row["alias"] else c),
                            type=row["type"] if row else 0)
        return dict(
            kind="llm", players=names, decks=[args.deck0, args.deck1],
            deck_labels=[DECKS[args.deck0][1], DECKS[args.deck1][1]],
            models=[args.p0, args.p1], seed=args.seed, stacked=stacks,
            winner=duel.winner,
            win_reason=duel.win_reason, turns=duel.turn,
            finished=bool(duel.finished),
            replay=dict(seed4=list(duel.seed),
                        decks=[[list(t[0]), list(t[1])] for t in duel._decks],
                        flags=duel._flags, lp0=duel._lp),
            responses=[r.hex() for r in duel.responses],
            decisions=len(duel.responses),
            lp=[players[0].lp, players[1].lp],
            usage=[dict(a.usage) for a in agents],
            secs=round(time.time() - t_game, 1), steps=steps, cards=cards)

    def save(rec=None):
        if not args.out:
            return
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec or record(), f)
        os.replace(tmp, args.out)

    def board_now():
        board = board_json(duel, core.db)
        for b in board:
            card_codes.update(b["hand"] + b["grave"] + b["removed"] + b["xd"])
            card_codes.update(z["c"] for z in b["mzone"] + b["szone"] if z)
            if b.get("field"):
                card_codes.add(b["field"]["c"])
        return board

    n_calls = 0
    while True:
        request = duel.next_request()
        for e in duel.events[glog._n:]:
            if isinstance(e, dict) and e.get("msg") == "chaining":
                c, l, q, _p = e["loc"]  # where the card was when it activated
                acts.append(dict(p=c, c=e["code"], l=l, s=q))
        pending.extend(glog.feed(duel.events))
        if request is None:
            break
        if duel.turn > args.max_turns or len(duel.responses) > 4000:
            duel.winner = 2
            break
        board = board_now()
        players = snapshot(duel)
        heur = [round(math.tanh(heuristic_eval(players, p)), 4) for p in (0, 1)]
        agent = agents[request.player]
        resp = agent.act(duel, request)
        try:
            chosen = clean(describe(request, resp, agent.db))
        except Exception:
            chosen = resp.hex()
        title = prompt_title(request, agent.db,
                             getattr(duel, "last_select_hint", 0))
        if (title.startswith("Select cards (") and title.endswith(")")
                and steps and (steps[-1]["chosen"] or "").startswith("Attack with")):
            title = "Select attack target"  # the core sends no hint here
        llm = None
        if agent.last is not None:
            t = agent.last
            llm = dict(options=t["labels"], choice=t["choice"], why=t["why"],
                       say=t["say"], note=t["note"], error=t["error"],
                       usage=t["usage"], prompt=t["prompt"])
            n_calls += 1
            u = t["usage"]
            log(f"T{duel.turn:<2} {names[request.player]:<28} {chosen[:60]:<60} "
                f"| {t['why'][:90]}"
                + (f"  !! {t['error']}" if t["error"] else "")
                + f"  [{t['ms'] / 1000:.1f}s ${u.get('cost_usd', 0):.4f}]")
        steps.append(dict(
            i=len(steps), turn=duel.turn, phase=duel.phase,
            turn_player=duel.turn_player, player=request.player,
            prompt=title, kind=type(request).__name__, auto=llm is None,
            log=pending, acts=acts, board=board, heur=heur, chosen=chosen,
            ms=round(agent.last["ms"]) if agent.last else 0, llm=llm,
            line=getattr(agent, "last_line", None),
            analysis=None))
        pending, acts = [], []
        duel.respond(resp)
        if llm is not None and n_calls % 10 == 0:
            save()
    steps.append(dict(i=len(steps), turn=duel.turn, phase=duel.phase,
                      turn_player=duel.turn_player, player=None,
                      prompt="Game over", kind="end", auto=False,
                      log=pending or ["(game end)"], acts=acts,
                      board=board_now(),
                      heur=[0, 0], chosen=None, ms=0, llm=None,
                      analysis=None))
    duel.finished = True
    debriefs = [None, None]
    if not getattr(args, "no_debrief", False):
        for i, a in enumerate(agents):
            try:
                debriefs[i] = a.debrief(duel, i)
            except Exception as e:
                debriefs[i] = dict(error=f"{type(e).__name__}: {e}"[:300])
            d = debriefs[i] or {}
            for k in ("rulings", "decisive_play", "best_play", "worst_play", "deck_change"):
                if d.get(k):
                    log(f"[{names[i]} debrief] {k}: {d[k]}")
    out = record()
    out["debrief"] = debriefs
    save(out)
    for a in agents:
        a.close()
    duel.close()
    return out


def usage_line(name, u):
    return (f"{name}: {u['calls']} calls, {u['input'] + u['cache_read'] + u['cache_write']:,} "
            f"input tokens ({u['cache_read']:,} cache-read, {u['cache_write']:,} "
            f"cache-write, {u['input']:,} fresh), {u['output']:,} output "
            f"({u.get('thinking', 0):,} thinking), ${u.get('cost_usd', 0):.2f}, "
            f"{u['errors']} errors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck0", default="chaos_turbo", choices=sorted(DECKS))
    ap.add_argument("--deck1", default="teledad", choices=sorted(DECKS))
    ap.add_argument("--p0", default="sonnet:medium")
    ap.add_argument("--p1", default="sonnet:medium")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=80)
    ap.add_argument("--backend", default=None, choices=["cli", "api"])
    ap.add_argument("--stack0", default=None, help="comma-separated card "
                    "names seat 0 is guaranteed to open with")
    ap.add_argument("--stack1", default=None)
    ap.add_argument("--no-debrief", action="store_true", help="skip the "
                    "post-game review (rulings surprises, best and worst "
                    "play, a deck change) each pilot writes")
    ap.add_argument("--no-lines", action="store_true",
                    help="don't offer the deck's verified combo lines")
    ap.add_argument("--no-notes", action="store_true",
                    help="do not show decks/notes/<deck>.txt to the pilots")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = play(args, log=lambda s: print(s, flush=True))
    w = out["winner"]
    print(f"\n{'draw' if w in (2, None) else out['players'][w] + ' wins'} "
          f"in {out['turns']} turns, {out['secs'] / 60:.1f} min -> {args.out}")
    for n, u in zip(out["players"], out["usage"]):
        print("  " + usage_line(n, u))
    tot = sum(u.get("cost_usd", 0) for u in out["usage"])
    print(f"  game total: ${tot:.2f}")


if __name__ == "__main__":
    main()
