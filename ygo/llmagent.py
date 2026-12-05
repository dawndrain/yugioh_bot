"""Claude as a duelist.

ClaudeAgent has the same act(duel, request) -> bytes interface as every
other agent. At each decision it renders an honest view of the game from
its seat (own hand, both fields with the opponent's set cards hidden,
graveyards, counts, a running log of public events), lists the legal
candidate responses, and asks a Claude model to pick one. Forced prompts
(one candidate, gated chain windows, the single free zone) are answered
without a call, exactly as the search agents do.

The model answers with JSON: the option index, a one-line reason (shown
in the replay viewer), a short remark to the opponent, and a private
note it carries into its next decision. Each decision is a fresh,
stateless request: the note and the game log are the only memory.

Two backends:
  cli  the `claude -p` command of Claude Code, with the system prompt
       replaced and every tool off. Uses whatever login Claude Code has,
       so it needs no API key. One process per decision (about 1 s of
       overhead). The default when ANTHROPIC_API_KEY is not set.
  api  the anthropic package and ANTHROPIC_API_KEY.

Spec strings: `claude`, `claude:<model>`, `claude:<model>:<effort>`.
Models are CLI aliases or full ids (haiku, sonnet, opus, fable, ...).
"""
import json
import os
import random
import re
import subprocess
import tempfile
import time

from . import messages as M
from .describe import describe, prompt_title
from .duel import candidate_responses, dedupe_candidates
from .render import Narrator
from .state import current_chain, snapshot

DEFAULT_MODEL = "sonnet"
DEFAULT_EFFORT = "medium"
API_IDS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5",
           "opus": "claude-opus-5-5", "fable": "claude-fable-5-2"}

SYSTEM = """\
You are playing a competitive Yu-Gi-Oh! duel. You pilot {deck}. Your \
opponent pilots {opp_deck}. The two decks may come from different eras of \
the game; each is a real tournament list from its own format. You know the \
opponent's archetype but not their exact list or their hand.

Rules of this table (the rules in force from 2002 to 2011): 8000 LP, \
40-card minimum decks, the player going first draws on turn 1, five monster \
zones and five spell/trap zones, no Extra Monster Zone, no Pendulum or Link \
mechanics. Ignition effects have priority: after a successful summon the \
turn player may activate that monster's ignition effect before the \
opponent can respond with a trap. Cards work as printed in the text given \
to you; trust that text over your memory of later errata.

You are a strong, careful player: count card advantage, respect the \
opponent's set cards, track what they have seen of your hand, play to your \
deck's win condition, and think about what their face-down cards could be \
given their archetype.

Each message shows you the current game state from your seat and a \
numbered list of the legal actions the engine allows right now. You see \
only what a real duelist would: your hand, both fields (the opponent's \
face-down cards are hidden), both graveyards and banished cards, card \
counts, and a log of public events. Each message is a fresh request: you \
remember nothing but your private note and that log.

Answer ONLY with a JSON object with these fields:
  "choice": the integer index of the action you take (from the list),
  "why":    one sentence on why (shown to spectators, not the opponent),
  "say":    a short remark to the opponent (table talk; usually empty),
  "note":   a private note to yourself carried into your next decision \
(your plan for the turn, reads on the opponent's set cards, cards you know \
are in their hand). Keep it under 60 words; it replaces the previous note.

Notes on the action list:
- "Pass (no chain)" declines to respond in a chain window. Most chain \
windows are not worth responding to.
- "Select: A, B" chooses those cards for the pending effect.
- "Set monster" places a monster face-down in defense; "Set spell/trap" \
places it face-down in the back row.
- "Special Summon: X" for a monster in your Extra Deck starts its Synchro \
or Fusion Summon; you choose the materials next.
- Attack options name the attacking monster; "(direct)" is a direct attack.
- Actions are taken one at a time; after each you are asked again, so pick \
the first step of your line and record the rest in your note.
- The card reference at the end of the message gives the printed text of \
visible cards that are not in your own deck.
"""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "choice": {"type": "integer"},
        "why": {"type": "string"},
        "say": {"type": "string"},
        "note": {"type": "string"},
    },
    "required": ["choice", "why", "say", "note"],
    "additionalProperties": False,
}

_VARIANT = re.compile(r"\s*\((?:Pre-Errata|GOAT)\)$")


def clean(name):
    """Drop the database's variant marker: 'Sangan (Pre-Errata)' -> 'Sangan'."""
    return _VARIANT.sub("", name)


def llm_options(request, rng, duel, cap=40):
    """Candidate responses for a model to choose among. Card selections are
    enumerated in full when there are few enough combinations (a sampled
    list could leave out the one search target that matters); the rest go
    through the search agents' candidate generator."""
    from itertools import combinations
    out = None
    if isinstance(request, (M.SelectCard, M.SelectTribute)):
        n = len(request.cards)
        lo, hi = max(1, min(request.min, n)), max(1, min(request.max, n))
        combos = []
        for k in range(lo, hi + 1):
            for c in combinations(range(n), k):
                if isinstance(request, M.SelectTribute) and \
                        sum(request.cards[i].extra for i in c) < request.min:
                    continue
                combos.append(c)
                if len(combos) > 400:
                    break
            if len(combos) > 400:
                break
        if combos and len(combos) <= 400:
            out = [request.encode(list(c)) for c in combos]
    elif isinstance(request, M.SelectSum):
        sols = request.solutions(limit=200)
        if sols:
            out = [request.encode(c) for c in sols]
    if out is None:
        return candidate_responses(request, rng, cap=cap, duel=duel)
    out = dedupe_candidates(request, out, duel)
    return out[:max(cap, 60)]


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


class _CleanDB:
    """The card database with variant markers stripped from names."""

    def __init__(self, db):
        self._db = db

    def __getattr__(self, k):
        return getattr(self._db, k)

    def name(self, code):
        return clean(self._db.name(code))

    def summary(self, code):
        row = self._db.cards.get(code)
        s = clean(self._db.summary(code).replace(self._db.name(code),
                                                 self.name(code), 1))
        if row and row["type"] & 0x1:
            t = row["type"]
            extra = [k for bit, k in ((0x2000, "Synchro"), (0x800000, "Xyz"),
                                      (0x1000, "Tuner")) if t & bit]
            if extra:
                s = s.replace(" Monster,", " " + " ".join(extra) + " Monster,", 1) \
                    if " Monster," in s else s
        return s


CLI_COST_KEYS = ("input", "output", "cache_read", "cache_write")


class ClaudeAgent:
    def __init__(self, model=DEFAULT_MODEL, effort=DEFAULT_EFFORT, seed=None,
                 cap=40, client=None, name="Claude", verbose=False,
                 max_tokens=4000, timeout=300.0, backend=None,
                 deck_name="your deck", opp_deck_name="an unknown deck"):
        self.model = model
        self.effort = effort
        self.rng = random.Random(seed)
        self.cap = cap
        self.name = name
        self.verbose = verbose
        self.max_tokens = max_tokens
        self._client = client
        self._timeout = timeout
        self.backend = backend or (
            "api" if client is not None or os.environ.get("ANTHROPIC_API_KEY")
            else "cli")
        self.deck_name = deck_name
        self.opp_deck_name = opp_deck_name
        self._system = None      # built at the first decision (own decklist)
        self._system_file = None
        self._known = set()      # codes whose text is in the system prompt
        self._seen_events = 0
        self._narrator = None
        self._me = None
        self.note = ""
        self.last_say = ""
        self.last_ms = 0.0
        self.last = None         # transcript entry of the latest decision, or
        #                          None when the prompt was forced
        self.log = []            # honest public log, whole game
        self._log_seen = 0
        self.transcript = []     # one dict per model decision
        self.usage = {"input": 0, "output": 0, "cache_read": 0,
                      "cache_write": 0, "thinking": 0, "calls": 0,
                      "errors": 0, "cost_usd": 0.0, "api_ms": 0.0}

    # -- client ---------------------------------------------------------
    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(timeout=self._timeout)
        return self._client

    def close(self):
        if self._system_file:
            try:
                os.unlink(self._system_file)
            except OSError:
                pass
            self._system_file = None

    # -- observation ----------------------------------------------------
    def _zone_line(self, cards, hide, kind):
        out = []
        for i, c in enumerate(cards[:6 if kind == "s" else 5]):
            if c is None:
                continue
            fd = not c.face_up
            tag = "field zone" if i == 5 else str(i + 1)
            if hide and fd:
                out.append(f"[{tag}] set card" if kind == "s"
                           else f"[{tag}] face-down defense monster")
                continue
            nm = self.db.name(c.code)
            if kind == "m":
                out.append(f"[{tag}] {nm} ({POS.get(c.position & 0xF, '?')}, "
                           f"ATK {c.attack}/DEF {c.defense})")
            else:
                out.append(f"[{tag}] {nm} ({'set' if fd else 'face-up'})")
        return "; ".join(out) or "(empty)"

    def _honest_line(self, e, me):
        """One public-log line for an engine event, or None. Names of the
        opponent's cards that move between hidden places are withheld."""
        if isinstance(e, dict) and e.get("msg") == "move":
            frm, to = e["from"], e["to"]
            hidden_from = frm[1] == 0x02 or (frm[1] & 0x0C and frm[3] & 0x0A) \
                or (frm[1] == 0x01 and to[1] == 0x01)
            if frm[0] != me and to[0] != me and to[1] in (0x01, 0x02) \
                    and hidden_from and frm[1] != to[1]:
                where = {0x01: "deck", 0x02: "hand"}[to[1]]
                src = {0x02: "hand", 0x04: "field", 0x08: "back row"}.get(
                    frm[1], "?")
                return f"Opponent's face-down card returns from {src} to {where}" \
                    if frm[1] != 0x02 else f"Opponent puts a card from hand into the {where}"
        s = self._narrator.line(e, viewer=me)
        return _youify(s) if s else None

    def _observe(self, duel, request, options):
        me = request.player
        opp = 1 - me
        ps = snapshot(duel)
        mine, theirs = ps[me], ps[opp]
        turn_owner = "your turn" if duel.turn_player == me else "opponent's turn"
        went = "first" if me == 0 else "second"
        nm = self.db.name
        lines = [
            f"Turn {duel.turn}, {PHASES.get(duel.phase, 'phase ' + hex(duel.phase))}, "
            f"{turn_owner}. You went {went}.",
            f"LP: you {mine.lp}, opponent {theirs.lp}.",
            f"Your hand ({len(mine.hand)}): "
            f"{_counted(nm(c.code) for c in mine.hand if c)}",
            f"Your monsters: {self._zone_line(mine.mzone, False, 'm')}",
            f"Your spells/traps: {self._zone_line(mine.szone, False, 's')}",
            f"Opponent monsters: {self._zone_line(theirs.mzone, True, 'm')}",
            f"Opponent spells/traps: {self._zone_line(theirs.szone, True, 's')}",
            f"Opponent hand: {len(theirs.hand)} cards. Decks: you {len(mine.deck)}, "
            f"opponent {len(theirs.deck)}. Opponent Extra Deck: "
            f"{len(theirs.extra)} cards.",
            f"Your graveyard: {_counted(nm(c.code) for c in mine.grave if c)}",
            f"Opponent graveyard: {_counted(nm(c.code) for c in theirs.grave if c)}",
        ]
        if mine.extra:
            lines.insert(5, "Your Extra Deck: "
                         + _counted(nm(c.code) for c in mine.extra if c))
        if mine.removed or theirs.removed:
            lines.append(
                f"Banished: yours {_counted(nm(c.code) for c in mine.removed if c)}; "
                f"opponent's {_counted(nm(c.code) for c in theirs.removed if c)}")
        try:
            chain = current_chain(duel)
        except Exception:
            chain = []
        if chain:
            lines.append("Chain in progress: " + " -> ".join(
                f"{nm(l['code'])} ({'you' if l['controller'] == me else 'opponent'})"
                for l in chain))
        # public log: the tail of the whole game, new lines marked
        for e in duel.events[self._seen_events:]:
            s = self._honest_line(e, me)
            if s:
                self.log.append(s)
        self._seen_events = len(duel.events)
        tail_from = max(0, len(self.log) - 70)
        new_from = max(self._log_seen, tail_from)
        old, new = self.log[tail_from:new_from], self.log[new_from:]
        self._log_seen = len(self.log)
        if old or new:
            lines.append("Game log (recent):\n  " + "\n  ".join(old)
                         + ("\n" if old else "")
                         + "  -- since your last decision --\n  "
                         + ("\n  ".join(new) if new else "(nothing)"))
        mine_recent = [t for t in self.transcript[-6:]]
        if mine_recent:
            lines.append("Your last decisions: " + "; ".join(
                f"T{t['turn']}: {t['labels'][t['choice']]}" for t in mine_recent))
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
        codes += [l["code"] for l in chain]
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
        main = [c.code for loc in (ps.deck, ps.hand, ps.mzone, ps.szone,
                                   ps.grave) for c in loc if c]
        extra = [c.code for c in ps.extra if c]
        self._known = set(main) | set(extra)

        def block(codes):
            return "\n".join(
                f"- {self.db.summary(code)}"
                + (f" x{codes.count(code)}" if codes.count(code) > 1 else "")
                + f": {self.db.text(code)}"
                for code in sorted(set(codes), key=self.db.name))
        out = SYSTEM.format(deck=self.deck_name, opp_deck=self.opp_deck_name)
        out += f"\nYour main deck ({len(main)} cards), with printed card text:\n" \
            + block(main)
        if extra:
            out += f"\n\nYour Extra Deck ({len(extra)} cards):\n" + block(extra)
        return out

    # -- backends -------------------------------------------------------
    def _ask_api(self, system, user):
        model = API_IDS.get(self.model, self.model)
        kwargs = dict(
            model=model, max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system,
                     "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema",
                                      "schema": OUTPUT_SCHEMA}},
        )
        if "haiku" not in model:
            kwargs["output_config"]["effort"] = self.effort
        resp = self.client.messages.create(**kwargs)
        u = getattr(resp, "usage", None)
        use = dict(
            input=getattr(u, "input_tokens", 0) or 0,
            output=getattr(u, "output_tokens", 0) or 0,
            cache_read=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write=getattr(u, "cache_creation_input_tokens", 0) or 0)
        if getattr(resp, "stop_reason", None) == "refusal":
            raise RuntimeError("refusal")
        text = next((b.text for b in resp.content
                     if getattr(b, "type", "") == "text"), "")
        return json.loads(text), use

    def _ask_cli(self, system, user):
        if self._system_file is None:
            fd, self._system_file = tempfile.mkstemp(prefix="ygo_sys_",
                                                     suffix=".txt")
            with os.fdopen(fd, "w") as f:
                f.write(system)
        cmd = ["claude", "-p", "--model", self.model,
               "--system-prompt-file", self._system_file,
               "--tools", "", "--strict-mcp-config",
               "--disable-slash-commands", "--no-session-persistence",
               "--setting-sources", "", "--output-format", "json"]
        # no --json-schema: the CLI implements it as a tool call, which
        # costs a second model turn per decision; the reply is parsed here
        if self.effort:
            cmd += ["--effort", self.effort]
        env = dict(os.environ)
        env.pop("CLAUDECODE", None)  # allow running from inside a session
        proc = subprocess.run(cmd, input=user, capture_output=True, text=True,
                              timeout=self._timeout, env=env,
                              cwd=tempfile.gettempdir())
        if proc.returncode != 0 and not proc.stdout.strip():
            raise RuntimeError(f"claude exited {proc.returncode}: "
                               f"{proc.stderr.strip()[:300]}")
        res = json.loads(proc.stdout)
        u = res.get("usage") or {}
        use = dict(
            input=u.get("input_tokens", 0) or 0,
            output=u.get("output_tokens", 0) or 0,
            cache_read=u.get("cache_read_input_tokens", 0) or 0,
            cache_write=u.get("cache_creation_input_tokens", 0) or 0,
            thinking=(u.get("output_tokens_details") or {}).get(
                "thinking_tokens", 0) or 0,
            cost_usd=res.get("total_cost_usd", 0.0) or 0.0,
            api_ms=res.get("duration_api_ms", 0) or 0)
        if res.get("is_error"):
            raise _CallError(f"claude error: {str(res.get('result'))[:300]}",
                             use)
        data = res.get("structured_output")
        if data is None:
            text = res.get("result") or ""
            m = re.search(r"\{.*\}", text, re.S)
            if not m:
                raise _CallError(f"no JSON in reply: {text[:200]!r}", use)
            data = json.loads(m.group(0))
        return data, use

    def _ask(self, system, user):
        return (self._ask_cli if self.backend == "cli"
                else self._ask_api)(system, user)

    def _count(self, use):
        for k, v in use.items():
            self.usage[k] = self.usage.get(k, 0) + v

    def act(self, duel, request):
        if not isinstance(getattr(self, "db", None), _CleanDB):
            self.db = _CleanDB(duel.core.db)
        me = request.player
        self.last = None
        if self._narrator is None or self._me != me:
            self._me = me
            self._narrator = Narrator(self.db, p_names=(
                ("You", "Opponent") if me == 0 else ("Opponent", "You")))
        options = llm_options(request, self.rng, duel, cap=self.cap)
        if len(options) == 1:
            return options[0]  # forced: nothing to decide
        if self._system is None:
            self._system = self._build_system(duel, me)
        user, labels = self._observe(duel, request, options)
        t0 = time.perf_counter()
        choice, why, say, note, err = None, "", "", None, None
        use_total = {}
        for attempt in range(3):
            err = None
            try:
                data, use = self._ask(self._system, user)
                for k, v in use.items():
                    use_total[k] = use_total.get(k, 0) + v
                choice = int(data.get("choice", -1))
                why = str(data.get("why", "") or "")
                say = str(data.get("say", "") or "")
                note = str(data.get("note", "") or "")
                if 0 <= choice < len(options):
                    break
                err = f"invalid choice {choice!r}"
                choice = None
            except _CallError as e:
                err = str(e)
                for k, v in e.use.items():
                    use_total[k] = use_total.get(k, 0) + v
            except Exception as e:  # network, auth, timeout: retry, then
                err = f"{type(e).__name__}: {e}"[:400]  # keep the game going
            time.sleep(2 * (attempt + 1))
        self._count(use_total)
        self.usage["calls"] += 1
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        if choice is None:
            self.usage["errors"] += 1
            choice = self.rng.randrange(len(options))
            why, say = "(model call failed; random legal action)", ""
        if note is not None:
            self.note = note
        self.last_say = say
        self.last_error = err
        self.last = {
            "turn": duel.turn, "phase": duel.phase, "prompt": user,
            "labels": labels, "choice": choice, "why": why, "say": say,
            "note": note, "error": err, "ms": round(self.last_ms),
            "usage": use_total}
        self.transcript.append(self.last)
        if self.verbose:
            print(f"[{self.name}] T{duel.turn} -> {labels[choice]}"
                  f"  | {why}"
                  f"{'  !! ' + err if err else ''}  ({self.last_ms:.0f} ms, "
                  f"${use_total.get('cost_usd', 0):.4f})", flush=True)
        return options[choice]


class _CallError(RuntimeError):
    def __init__(self, msg, use):
        super().__init__(msg)
        self.use = use
