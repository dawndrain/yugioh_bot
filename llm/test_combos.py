"""Check a deck's combo lines in the engine: stack each line's starting
cards in the opening hand, let the LineRunner play the line against an
opponent that never responds, and report where it broke (if it did) and
the board it ended on. Going-second lines are played after the opponent
has made a Snake-Eye board with its own (checked) line. Choices a step
leaves open are answered by a stand-in (the model, in a real game).

  .venv/bin/python llm/test_combos.py md_snake_eye [--line "Diabellstar"] [-v]
  .venv/bin/python llm/test_combos.py md_snake_eye --seeds 8 --record

--record stores each line's finish rate over the shuffles in
decks/combos/verified.json; only lines that finished at least 75% of the
time are run for the pilot (the rest are shown to it as text).
"""
import argparse
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ygo import messages as M  # noqa: E402
from ygo.combos import LineRunner, _names_in, deck_lines  # noqa: E402
from ygo.describe import describe  # noqa: E402
from ygo.duel import Duel  # noqa: E402
from ygo.llmagent import _CleanDB, llm_options  # noqa: E402
from ygo.ocgcore import CoreLib  # noqa: E402
from ygo.pool import DECKS, duel_flags, load_deck, rules_for  # noqa: E402
from ygo.state import current_chain, snapshot  # noqa: E402


class Passive:
    """Never responds; ends its turns at once."""

    def act(self, duel, request):
        if isinstance(request, M.SelectChain) and not request.forced:
            return request.encode(None)
        if isinstance(request, M.SelectIdleCmd):
            return request.encode((7, 0))  # end turn
        return request.sample_response(random.Random(len(duel.responses)))


class Piloted:
    def __init__(self, runner, db, verbose):
        self.runner, self.db, self.verbose = runner, db, verbose
        self.stopped = None
        self.deferred = 0

    turn = 1  # the turn the line is played on (2 when going second)

    def act(self, duel, request):
        opts = llm_options(request, random.Random(0), duel, cap=60)
        if self.stopped is None and duel.turn == self.turn:
            labels = [describe(request, o, self.db) for o in opts]
            # one-option prompts go through the runner too, so the names
            # they consume (a forced detach) are struck from the step
            j = self.runner.choose(request, opts, labels,
                                   chain_links=len(current_chain(duel)))
            if j is not None:
                if self.verbose:
                    print(f"   [{self.runner.i + 1}] {labels[j]}")
                return opts[j]
            if len(opts) == 1 and (self.runner.deferred or self.runner.done):
                return opts[0]
            if self.runner.deferred:
                # the step leaves this choice open: stand in for the model
                self.deferred += 1
                ok = [j for j, lab in enumerate(labels)
                      if not lab.startswith(("Done", "Pass", "Cancel"))] or [0]
                # as a pilot reading the step would: a card the step names
                # (in the order it names them), not one whose trigger the
                # line already used; else a target of theirs
                step = self.runner.line.steps[self.runner.i]
                named = [n for n in _names_in(step.text, self.runner.line.names,
                                              self.runner.line.aliases)
                         if n not in self.runner.used
                         and n not in (step.card, step.via)]  # not the card acting
                mine = [(named.index(g[0]), j) for j in ok
                        for g in [self.runner._label_names(labels[j])[:1]]
                        if g and g[0] in named and "(opp" not in labels[j]]
                j = min(mine)[1] if mine else \
                    next((j for j in ok if "(opp" in labels[j]), ok[0])
                if self.verbose:
                    print(f"   [{self.runner.i + 1}] (open choice) {labels[j]}")
                return opts[j]
            self.stopped = (self.runner.broke or
                            ("finished" if self.runner.done else
                             f"unhandled prompt at step {self.runner.i + 1}: "
                             f"{type(request).__name__} {labels[:6]}"))
        # after the line (or off it): end the turn
        for o in opts:
            lab = describe(request, o, self.db)
            if lab in ("End turn", "Pass (no chain)", "No") or lab.startswith("Done"):
                return o
        return opts[0]


def stacked(deck, want, rng, db):
    main, extra = list(deck[0]), list(deck[1])
    rng.shuffle(main)
    top = []
    for n in want:
        k = next((i for i, c in enumerate(main) if db.name(c).lower() == n), None)
        if k is not None:  # Extra Deck or opponent's cards are not stacked
            top.append(main.pop(k))
    return (main + top, extra)


def going_second(line):
    return bool(re.search(r"going second", line.name + " " + line.start_text, re.I))


# going second, the opponent first plays a line already checked going first
SECOND_OPP = ("md_snake_eye", "Snake-Eye Ash 1-card")


def run_line(core, deck_key, line, opp="goat_control", seed=1, verbose=False):
    db = _CleanDB(core.db)
    deck = load_deck(deck_key, core.db)
    rng = random.Random(seed)
    seed4 = [rng.getrandbits(64) or 1 for _ in range(4)]
    mine = stacked(deck, line.start, rng, db)
    second = going_second(line)

    class Stop(Exception):
        pass

    runner = LineRunner(line, db)
    pilot = Piloted(runner, db, verbose)
    if second:
        opp, opp_line = SECOND_OPP
        theirs = load_deck(opp, core.db)
        oline = next(ln for ln in deck_lines(opp, db, theirs[0] + theirs[1])
                     if ln.name.startswith(opp_line))
        theirs = stacked(theirs, oline.start, rng, db)
        first = Piloted(LineRunner(oline, db), db, False)
        pilot.turn = 2
        players = [first, pilot]
        decks = (theirs, mine)
        me = 1
    else:
        theirs = load_deck(opp, core.db)
        decks = (mine, (list(theirs[0]), list(theirs[1])))
        players = [pilot, Passive()]
        me = 0

    class Guard:
        def __init__(self, inner):
            self.inner = inner

        def act(self, d, request):
            if d.turn > pilot.turn:
                raise Stop
            return self.inner.act(d, request)

    duel = Duel(core, decks[0], decks[1], _seed4=seed4,
                flags=duel_flags(rules_for(deck_key, opp)))
    try:
        duel.run([Guard(p) for p in players], max_turns=4)
    except Stop:
        pass
    ps = snapshot(duel)[me]
    board = [db.name(c.code) for c in ps.mzone if c] + \
        [db.name(c.code) + (" (set)" if not c.face_up else "") for c in ps.szone if c]
    hand = [db.name(c.code) for c in ps.hand if c]
    return dict(stopped=pilot.stopped or ("finished" if runner.done else "turn ended"),
                steps_done=runner.i + 1, steps=len(line.steps), auto=runner.auto,
                open_choices=pilot.deferred,
                board=board, hand=hand)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("deck")
    ap.add_argument("--line")
    ap.add_argument("--opp", default="goat_control")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--record", action="store_true",
                    help="with --seeds: store the finish rates in decks/combos/verified.json")
    ap.add_argument("--seeds", type=int, default=1,
                    help="run each line on this many shuffles (finish rate)")
    a = ap.parse_args()
    core = CoreLib(verbose_errors=False)
    db = _CleanDB(core.db)
    deck = load_deck(a.deck, core.db)
    lines = deck_lines(a.deck, db, deck[0] + deck[1])
    print(f"{DECKS[a.deck][1]}: {len(lines)} lines")
    rates = {}
    for ln in lines:
        if a.line and a.line.lower() not in ln.name.lower():
            continue
        if not ln.runnable:
            print(f"\n== {ln.name}: opponent's-turn pattern, not run")
            continue
        print(f"\n== {ln.name}  (start: {', '.join(ln.start)})")
        if a.seeds > 1:
            fin, why = 0, {}
            for sd in range(1, a.seeds + 1):
                try:
                    r = run_line(core, a.deck, ln, opp=a.opp, seed=sd)
                except Exception as e:
                    r = dict(stopped=f"ERROR {type(e).__name__}")
                if r["stopped"] == "finished":
                    fin += 1
                else:
                    k = r["stopped"][:60]
                    why[k] = why.get(k, 0) + 1
            print(f"   finished {fin}/{a.seeds}" + "".join(f"\n     {v}x {k}" for k, v in why.items()))
            rates[ln.name] = [fin, a.seeds]
            continue
        try:
            r = run_line(core, a.deck, ln, opp=a.opp, verbose=a.v)
        except Exception as e:
            print(f"   ERROR {type(e).__name__}: {e}")
            continue
        print(f"   {r['stopped']}; steps {r['steps_done']}/{r['steps']}, "
              f"{r['auto']} prompts answered by the line, {r['open_choices']} left open")
        print(f"   board: {', '.join(r['board']) or '-'}")
        print(f"   hand: {', '.join(r['hand']) or '-'}")
        print(f"   expected: {ln.ends}")
    if a.record and rates:
        import json
        from ygo.combos import VERIFIED, verified
        allv = verified()
        allv[a.deck] = rates
        with open(VERIFIED, "w") as f:
            json.dump(allv, f, indent=1, sort_keys=True)
        print(f"recorded {len(rates)} lines in {VERIFIED}")
