"""Claude as a duelist.

ClaudeAgent has the same act(duel, request) -> bytes interface as every
other agent. At each decision it renders an honest view of the game from
its seat (own hand, both fields with the opponent's set cards hidden,
graveyards, counts, the events since its last decision), lists the legal
candidate responses, and asks a Claude model to pick one. Forced prompts
(one candidate, gated chain windows, the single free zone) are answered
without a call, exactly as the search agents do.

The model answers with JSON: the option index, a short remark shown to
the opponent, and a private note it carries into its next decision.

Needs the anthropic package and ANTHROPIC_API_KEY (or an `ant auth login`
profile). Arena spec: `claude`, `claude:<model>`, `claude:<model>:<effort>`.
"""
import json
import random
import struct
import time

from . import messages as M
from .describe import describe, prompt_title
from .duel import candidate_responses
from .render import Narrator
from .state import current_chain, snapshot

DEFAULT_MODEL = "claude-opus-5"
DEFAULT_EFFORT = "medium"

SYSTEM = """\
You are playing a Yu-Gi-Oh! duel in Goat Format: the April 2005 card pool \
under the rules of that era (pre-errata card texts, 8000 LP, the first \
player draws on turn 1, no extra-deck mechanics beyond Fusion via \
Metamorphosis / Polymerization). You are a strong, careful player: count \
card advantage, respect the opponent's set cards, track what they have \
seen of your hand, and think about what their face-down cards could be.

Each message shows you the current game state from your seat and a \
numbered list of the legal actions the engine allows right now. You see \
only what a real duelist would: your hand, both fields (the opponent's \
face-down cards are hidden), both graveyards and banished cards, card \
counts, and everything that has happened since your last decision. \
Opponent set cards shown as "set" are unknown to you.

Answer ONLY with a JSON object with these fields:
  "choice": the integer index of the action you take (from the list),
  "say":    a short remark to the opponent (table talk, one sentence, may be \
empty),
  "note":   a private note to yourself carried into your next decision \
(plans, reads on the opponent's set cards, what they know of your hand).

Notes on the action list:
- "Pass (no chain)" declines to respond in a chain window. Most chain \
windows are not worth responding to.
- "Select: A, B" chooses those cards for the pending effect; "Cancel" \
backs out of an optional effect.
- "Set monster" places a monster face-down in defense; "Set spell/trap" \
places it face-down in the back row.
- Attack options name the attacking monster; "(direct)" is a direct attack.
- The card reference at the end of the message gives the printed text of \
the relevant cards.
"""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "choice": {"type": "integer"},
        "say": {"type": "string"},
        "note": {"type": "string"},
    },
    "required": ["choice", "say", "note"],
    "additionalProperties": False,
}

POS = {1: "face-up attack", 2: "face-down attack", 4: "face-up defense",
       8: "face-down defense"}
PHASES = {0x01: "Draw Phase", 0x02: "Standby Phase", 0x04: "Main Phase 1",
          0x08: "Battle Phase", 0x10: "Battle Step", 0x20: "Damage Step",
          0x40: "Damage Calculation", 0x80: "Battle Phase",
          0x100: "Main Phase 2", 0x200: "End Phase"}


def _youify(line):
    """The narrator conjugates for a name: 'you draws' -> 'you draw'."""
    if line.startswith("You "):
        words = line.split(" ", 2)
        if len(words) > 1 and words[1].endswith("s") and not words[1].endswith("ss"):
            words[1] = words[1][:-1]
        return " ".join(words)
    return line


def _counted(names):
    """['Sangan', 'Sangan', 'Pot'] -> 'Sangan x2, Pot'."""
    out, seen = [], {}
    for n in names:
        if n in seen:
            seen[n] += 1
        else:
            seen[n] = 1
            out.append(n)
    return ", ".join(f"{n} x{seen[n]}" if seen[n] > 1 else n for n in out) \
        or "(empty)"


class ClaudeAgent:
    def __init__(self, model=DEFAULT_MODEL, effort=DEFAULT_EFFORT, seed=None,
                 cap=16, client=None, name="Claude", verbose=False,
                 max_tokens=4000, timeout=180.0):
        self.model = model
        self.effort = effort
        self.rng = random.Random(seed)
        self.cap = cap
        self.name = name
        self.verbose = verbose
        self.max_tokens = max_tokens
        self._client = client
        self._timeout = timeout
        self._fallbacks = model.startswith(("claude-opus-5", "claude-fable"))
        self._system = None      # built at the first decision (own decklist)
        self._known = set()      # codes whose text is in the system prompt
        self._seen_events = 0
        self._narrator = None
        self._me = None
        self.note = ""
        self.last_say = ""
        self.last_ms = 0.0
        self.recent = []         # (turn, phase, label) of own past decisions
        self.transcript = []     # one dict per API decision
        self.usage = {"input": 0, "output": 0, "cache_read": 0,
                      "cache_write": 0, "calls": 0, "errors": 0}

    # -- client ---------------------------------------------------------
    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(timeout=self._timeout)
        return self._client

    def close(self):
        pass

    # -- observation ----------------------------------------------------
    def _zone_line(self, cards, hide, kind):
        out = []
        for i, c in enumerate(cards[:5]):
            if c is None:
                continue
            fd = not c.face_up
            if hide and fd:
                out.append(f"[{i + 1}] set card" if kind == "s"
                           else f"[{i + 1}] face-down defense monster")
                continue
            nm = self.db.name(c.code)
            if kind == "m":
                out.append(f"[{i + 1}] {nm} ({POS.get(c.position & 0xF, '?')}, "
                           f"ATK {c.attack}/DEF {c.defense})")
            else:
                out.append(f"[{i + 1}] {nm} ({'set' if fd else 'face-up'})")
        return "; ".join(out) or "(empty)"

    def _observe(self, duel, request, options):
        me = request.player
        opp = 1 - me
        ps = snapshot(duel)
        mine, theirs = ps[me], ps[opp]
        turn_owner = "your turn" if duel.turn_player == me else "opponent's turn"
        went = "first" if me == 0 else "second"
        lines = [
            f"Turn {duel.turn}, {PHASES.get(duel.phase, 'phase ' + hex(duel.phase))}, "
            f"{turn_owner}. You went {went}.",
            f"LP: you {mine.lp}, opponent {theirs.lp}.",
            f"Your hand ({len(mine.hand)}): "
            f"{_counted(self.db.name(c.code) for c in mine.hand if c)}",
            f"Your monsters: {self._zone_line(mine.mzone, False, 'm')}",
            f"Your spells/traps: {self._zone_line(mine.szone, False, 's')}",
            f"Opponent monsters: {self._zone_line(theirs.mzone, True, 'm')}",
            f"Opponent spells/traps: {self._zone_line(theirs.szone, True, 's')}",
            f"Opponent hand: {len(theirs.hand)} cards. Decks: you {len(mine.deck)}, "
            f"opponent {len(theirs.deck)}.",
            f"Your graveyard: {_counted(self.db.name(c.code) for c in mine.grave if c)}",
            f"Opponent graveyard: {_counted(self.db.name(c.code) for c in theirs.grave if c)}",
        ]
        if mine.removed or theirs.removed:
            lines.append(
                f"Banished: yours {_counted(self.db.name(c.code) for c in mine.removed if c)}; "
                f"opponent's {_counted(self.db.name(c.code) for c in theirs.removed if c)}")
        try:
            chain = current_chain(duel)
        except Exception:
            chain = []
        if chain:
            lines.append("Chain in progress: " + " -> ".join(
                f"{self.db.name(l['code'])} ({'you' if l['controller'] == me else 'opponent'})"
                for l in chain))
        # events since the last decision, honest view
        ev = []
        for e in duel.events[self._seen_events:]:
            s = self._narrator.line(e, viewer=me)
            if s:
                ev.append(_youify(s))
        self._seen_events = len(duel.events)
        if ev:
            lines.append("Since your last decision:\n  " + "\n  ".join(ev[-60:]))
        if self.recent:
            lines.append("Your recent actions: " + "; ".join(
                f"T{t} {ph}: {lab}" for t, ph, lab in self.recent[-8:]))
        if self.note:
            lines.append(f"Your private note from earlier: {self.note}")
        hint = getattr(duel, "last_select_hint", 0)
        lines.append(f"\nDecision: {prompt_title(request, self.db, hint)}")
        labels = [describe(request, r, self.db) for r in options]
        lines.append("Options:\n" + "\n".join(
            f"  {i}. {lab}" for i, lab in enumerate(labels)))
        # card reference for visible cards not already in the system prompt
        codes = []
        for c in list(mine.hand) + list(mine.grave) + list(theirs.grave) \
                + list(mine.removed) + list(theirs.removed):
            if c:
                codes.append(c.code)
        for c in list(mine.mzone) + list(mine.szone):
            if c:
                codes.append(c.code)
        for c in list(theirs.mzone) + list(theirs.szone):
            if c and c.face_up:
                codes.append(c.code)
        ref = []
        for code in dict.fromkeys(codes):
            if code in self._known:
                continue
            text = self.db.text(code)
            if text:
                ref.append(f"- {self.db.summary(code)}: {text}")
        if ref:
            lines.append("Card reference (cards not in your own deck list):\n"
                         + "\n".join(ref))
        return "\n".join(lines), labels

    def _build_system(self, duel, me):
        ps = snapshot(duel)[me]
        codes = [c.code for loc in (ps.deck, ps.hand, ps.extra, ps.mzone,
                                    ps.szone, ps.grave)
                 for c in loc if c]
        self._known = set(codes)
        ref = "\n".join(
            f"- {self.db.summary(code)}"
            + (f" x{codes.count(code)}" if codes.count(code) > 1 else "")
            + f": {self.db.text(code)}"
            for code in sorted(set(codes), key=self.db.name))
        return SYSTEM + "\nYour deck list, with printed card text:\n" + ref

    # -- API ------------------------------------------------------------
    def _ask(self, system, user):
        kwargs = dict(
            model=self.model, max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system,
                     "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema",
                                      "schema": OUTPUT_SCHEMA}},
        )
        if "haiku" not in self.model:
            kwargs["output_config"]["effort"] = self.effort
        import anthropic
        if self._fallbacks:
            try:
                return self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default", **kwargs)
            except anthropic.BadRequestError:
                self._fallbacks = False  # endpoint/beta not available: plain
        return self.client.messages.create(**kwargs)

    def act(self, duel, request):
        self.db = duel.core.db
        me = request.player
        if self._narrator is None or self._me != me:
            self._me = me
            self._narrator = Narrator(self.db, p_names=(
                ("You", "Opponent") if me == 0 else ("Opponent", "You")))
        options = candidate_responses(request, self.rng, cap=self.cap,
                                      duel=duel)
        if len(options) == 1:
            return options[0]  # forced: nothing to decide
        if self._system is None:
            self._system = self._build_system(duel, me)
        user, labels = self._observe(duel, request, options)
        t0 = time.perf_counter()
        choice, say, note, err = None, "", None, None
        try:
            resp = self._ask(self._system, user)
            u = getattr(resp, "usage", None)
            if u is not None:
                self.usage["input"] += getattr(u, "input_tokens", 0) or 0
                self.usage["output"] += getattr(u, "output_tokens", 0) or 0
                self.usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
                self.usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
            self.usage["calls"] += 1
            if getattr(resp, "stop_reason", None) == "refusal":
                err = "refusal"
            else:
                text = next((b.text for b in resp.content
                             if getattr(b, "type", "") == "text"), "")
                data = json.loads(text)
                choice = int(data.get("choice", -1))
                say = str(data.get("say", "") or "")
                note = str(data.get("note", "") or "")
        except Exception as e:  # network, auth, schema: keep the game going
            err = f"{type(e).__name__}: {e}"
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        if choice is None or not 0 <= choice < len(options):
            if err is None:
                err = f"invalid choice {choice!r}"
            self.usage["errors"] += 1
            choice = self.rng.randrange(len(options))
            say = ""
        if note is not None:
            self.note = note
        self.last_say = say
        self.last_error = err
        self.recent.append((duel.turn, PHASES.get(duel.phase, "?"),
                            labels[choice]))
        self.transcript.append({
            "turn": duel.turn, "phase": duel.phase, "prompt": user,
            "labels": labels, "choice": choice, "say": say, "note": note,
            "error": err, "ms": self.last_ms})
        if self.verbose:
            print(f"[{self.name}] T{duel.turn} -> {labels[choice]}"
                  f"{'  | ' + say if say else ''}"
                  f"{'  !! ' + err if err else ''}  ({self.last_ms:.0f} ms)",
                  flush=True)
        return options[choice]
