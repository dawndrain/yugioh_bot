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

from .ocgcore import link_arrows  # noqa: E402

SYSTEM = """\
You are playing a competitive Yu-Gi-Oh! duel. You pilot {deck}. Your \
opponent pilots {opp_deck}. The two decks may come from different eras of \
the game; each is a real tournament list from its own format. You know the \
opponent's archetype but not their exact list or their hand.

{table}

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

CHAT_NOTE = """
This is one continuous conversation for the whole duel: your earlier \
decisions and everything you were shown stay above. Each new message gives \
what happened since your last decision, the current board, and the options. \
Card text is shown once, the first time a card appears. Use "note" for the \
plan you want to follow next (it may be empty when the plan is unchanged).
"""

TABLE_GOAT = """\
Rules of this table (the rules in force from 2002 to 2011): 8000 LP, \
40-card minimum decks, the player going first draws on turn 1, five monster \
zones and five spell/trap zones, no Extra Monster Zone, no Pendulum or Link \
mechanics. Ignition effects have priority: after a successful summon the \
turn player may activate that monster's ignition effect before the \
opponent can respond with a trap. Cards work as printed in the text given \
to you; trust that text over your memory of later errata."""

TABLE_MR5 = """\
Rules of this table: Master Rule 5 (the current rules), because at least \
one deck here is from 2014 or later. 8000 LP, the player going first does \
NOT draw on turn 1, five Main Monster Zones plus two Extra Monster Zones \
(each player may use only one of them at a time), five spell/trap zones \
whose outer two double as Pendulum Zones. Fusion, Synchro and Xyz Monsters \
may be Summoned to any Main Monster Zone; Link Monsters, and Pendulum \
Monsters Summoned from the Extra Deck, go to an Extra Monster Zone or a \
Main Monster Zone a Link Monster points to. Cards work as printed in the \
text given to you, which for older decks is the text of their own era; \
trust that text over your memory of later errata."""

RULES_MR5 = """\
- Link Summon: send face-up monsters you control to the Graveyard as \
material, matching the Link Monster's requirements; a Link Monster used as \
material may count as as many materials as its Link Rating. Link Monsters \
have no Level or DEF, cannot be in Defense Position, and point to zones \
with their arrows. Zones are picked for you, preferring zones that keep \
your Extra Monster Zone free.
- Pendulum Monsters can be activated as Spells in a Pendulum Zone. With \
two scales set, once per turn you may Pendulum Summon any number of \
monsters from your hand, and face-up Pendulum Monsters from your Extra \
Deck, whose Levels are strictly between the two scales: the option "Pendulum \
Summon", then you pick the monsters. A Pendulum Monster \
that would go from the field to the Graveyard goes face-up to the Extra \
Deck instead.
"""

RULES = """\
Rules players get wrong (these override your instincts from other card games):
- There is no summoning sickness. A monster can attack in the Battle Phase \
of the turn it was Summoned, including Special Summons. Only the player \
going first on turn 1 has no Battle Phase.
- One Normal Summon or Set per turn (Tribute Summons count as it). Level 5-6 \
needs 1 Tribute, Level 7+ needs 2. Special Summons are unlimited.
- Battle: attacker's ATK against an Attack Position monster's ATK (the lower \
one is destroyed and its controller takes the difference; a tie destroys \
both), or against a Defense Position monster's DEF (higher ATK destroys it \
with no damage; lower ATK means the attacker's controller takes the \
difference and nothing is destroyed). A face-down monster is flipped \
face-up when attacked and its Flip effect then resolves. With no monsters \
in the way, attacks are direct. Each monster attacks once per turn.
- A monster's battle position can be changed once per turn, but not on the \
turn it was Summoned or Set, and not after it attacked. Turning a face-down \
monster face-up this way is a Flip Summon.
- Normal Spells are activated straight from the hand in your Main Phase; \
Setting one first gains nothing except hiding it. Traps, and Quick-Play \
Spells you Set, cannot be activated the turn they are Set.
- Chains resolve last-in, first-out. Destroying a Spell/Trap that is already \
activated does not stop a Normal Spell/Trap from resolving.
- A card always goes to its OWNER's hand, Deck or Graveyard when it leaves \
the field, whoever controlled it. A monster you took from the opponent \
lands in their Graveyard when it is Tributed or destroyed.
- Synchro Summon: send exactly 1 Tuner plus 1 or more non-Tuner monsters you \
control to the Graveyard, Levels adding up exactly to the Synchro's Level.
- Xyz Summon: stack 2 or more face-up monsters you control with the same \
Level; the Xyz Monster goes on top and they become its materials (shown on \
its board line; they are not on the field). Xyz Monsters have a Rank, not a \
Level, so they cannot be Synchro or Xyz material by Level. Most Xyz effects \
detach a material as cost.
- There is a Main Phase 2 after the Battle Phase: you can still Set cards, \
and Normal Summon if you have not yet this turn. Hand limit at the End \
Phase is 6.
"""

HABITS = """\
Habits that win:
- Read the board lines of each message for current ATK/DEF, positions and \
counters; do not rely on what you remember a card's stats to be.
- Before ending a turn, check for a free attack: leaving damage on the table \
against an empty or weaker field is the most common mistake.
- Do not Set every Spell/Trap you hold (one Heavy Storm punishes it) and do \
not commit more monsters than you need into unknown Set cards.
- Card advantage decides most games: prefer plays that trade one of your \
cards for two of theirs, and count what each line costs you.
"""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "choice": {"type": "integer"},
        "why": {"type": "string"},
        "say": {"type": "string"},
        "note": {"type": "string"},
        "wait_for": {"type": "string"},
        "picks": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["choice", "why", "say", "note"],
    "additionalProperties": False,
}

_VARIANT = re.compile(r"\s*\((?:Pre-Errata|GOAT)\)$")


def parse_reply(text):
    """The model's JSON answer as a dict. Small models now and then drop a
    colon or a quote; rather than lose the decision, fall back to pulling
    the fields out one by one. Raises ValueError when there is no choice."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except ValueError:
            pass
    c = re.search(r'"choice"\s*:?\s*(-?\d+)', text or "")
    if not c:
        raise ValueError(f"no JSON in reply: {(text or '')[:200]!r}")
    out = {"choice": int(c.group(1))}
    for k in ("why", "say", "note", "card"):
        f = re.search(r'"%s"\s*:?\s*"((?:[^"\\]|\\.)*)"' % k, text)
        if f:
            out[k] = f.group(1)
    return out


def clean(name):
    """Drop the database's variant marker: 'Sangan (Pre-Errata)' -> 'Sangan'."""
    return _VARIANT.sub("", name)


# Chain windows a model is asked about. The search agents' gate (duel.py
# CHAIN_TIMINGS) keeps only summons, attacks and phase ends, which hid real
# plays from the first tournament: Gladiator Beast tag-outs (end of the
# Battle Phase), Kalut and Honest (Damage Step), Standby and Draw Phase
# effects. A model gets those windows too.
LLM_TIMINGS = (0x40 | 0x80 | 0x100 | 0x1000 | 0x20 | 0x4      # as the search
               | 0x1 | 0x2            # Draw, Standby Phase
               | 0x8 | 0x10           # start and end of the Battle Phase
               | 0x2000 | 0x4000)     # Damage Step, damage calculation

# Cards that can only be activated in a window none of those timings mark:
# the window opens when one of them is offered, and only then. Drop Off
# activates when the opponent draws for their normal draw; that window
# carries the DRAW and TO-HAND timings (0x210000), which would otherwise
# put a question to every pilot at every draw.
OWN_WINDOW = {55773067}  # Drop Off


_EFFECT_TYPES = {}  # script basename -> {Stringid n: {effect types}}


def _effect_types(scripts, code):
    """{n: set of SetType words} for the effects of card `code` whose
    description is aux.Stringid(id, n), read off its script (eX=eY:Clone()
    copies eY). {} when there is no script."""
    base = f"c{code}.lua"
    if base in _EFFECT_TYPES:
        return _EFFECT_TYPES[base]
    out = {}
    path = scripts.index.get(base) if scripts else None
    if path:
        src = open(path, encoding="utf-8", errors="replace").read()
        eff, made = {}, []  # variable -> its latest effect [desc n, types]; all effects
        for m in re.finditer(r"(\w+)\s*=\s*(?:Effect\.CreateEffect\([^)]*\)|(\w+):Clone\(\))"
                             r"|(\w+):SetDescription\(aux\.Stringid\(id,\s*(\d+)\)\)"
                             r"|(\w+):SetType\(([^)]*)\)", src):
            if m.group(1):  # a new effect (names are reused further down)
                src_e = eff.get(m.group(2)) if m.group(2) else None
                eff[m.group(1)] = list(src_e) if src_e else [None, ""]
                made.append(eff[m.group(1)])
            elif m.group(3):
                eff.setdefault(m.group(3), [None, ""])[0] = int(m.group(4))
            else:
                eff.setdefault(m.group(5), [None, ""])[1] = m.group(6)
        for n, types in made:
            if n is not None:
                out.setdefault(n, set()).update(re.findall(r"EFFECT_TYPE_(\w+)", types))
    _EFFECT_TYPES[base] = out
    return out


def _ignition_only(request, duel):
    """True for a window on the player's own turn, with nothing on the
    chain, that offers only ignition effects: the core lists those in the
    open-state window after a summon or a resolved chain, but the main
    menu that follows offers them again, so the window decides nothing.
    Anything unknown (no script, a description several effects share,
    such as Swap Frog's trigger and ignition) counts as not ignition."""
    if duel.turn_player != request.player:
        return False
    try:
        if current_chain(duel):
            return False
    except Exception:
        return False
    scripts = getattr(getattr(duel, "core", None), "scripts", None)
    for c in request.chains:
        d = c.description
        if d < (1 << 20):
            return False
        types = _effect_types(scripts, d >> 20).get(d & 0xFFFFF)
        if not types or types - {"IGNITION", "SINGLE", "FIELD"} or "IGNITION" not in types:
            return False
    return True


def chain_window_open(request, duel):
    if request.forced or not request.chains:
        return True
    if (request.hint_timing[0] | request.hint_timing[1]) & LLM_TIMINGS:
        return True
    # the core's own count of optional triggers (plus effects whose hint
    # timing matches) in this window: the official client prompts a human
    # whenever it is nonzero. Without it, optional "you can" triggers at
    # other timings (after a chain resolves, on a position change, ...)
    # were declined unseen: Kashtira Big Bang, Swap Frog, Fishborg Blaster
    if request.spe_count and not _ignition_only(request, duel):
        return True
    if any(c.code in OWN_WINDOW for c in request.chains):
        return True
    # the summon-negation window carries no timing at all; open it for the
    # player facing the opponent's summon (not for one's own summons)
    s = getattr(duel, "summoning", None)
    if s is not None and s != request.player:
        return True
    try:
        return bool(current_chain(duel))
    except Exception:
        return True


def llm_options(request, rng, duel, cap=40):
    """Candidate responses for a model to choose among. Card selections are
    enumerated in full when there are few enough combinations (a sampled
    list could leave out the one search target that matters); the rest go
    through the search agents' candidate generator."""
    from itertools import combinations
    out = None
    if isinstance(request, M.SelectChain):
        if not chain_window_open(request, duel):
            return [request.encode(None)]
        return candidate_responses(request, rng, cap=cap, duel=None)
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
            if t & 0x800000:
                s = s.replace(", Level ", ", Rank ", 1)
        return s


def field_extras(duel, player):
    """Per monster zone: (Xyz material codes, total counters), which the
    shared snapshot does not carry."""
    import struct
    from ctypes import byref, c_uint32, string_at
    from .ocgcore import OCG_QueryInfo
    info = OCG_QueryInfo(flags=0x1 | 0x10000 | 0x20000, con=player, loc=0x04,
                         seq=0, overlay_seq=0)
    length = c_uint32()
    ptr = duel.lib.OCG_DuelQueryLocation(duel._duel, byref(length), byref(info))
    if not ptr or not length.value:
        return []
    buf = string_at(ptr, length.value)
    out, pos, n = [], 4, len(buf)
    while pos + 2 <= n:
        (size,) = struct.unpack_from("<H", buf, pos)
        if size == 0:
            out.append(([], 0))
            pos += 2
            continue
        mats, counters = [], 0
        while pos + 2 <= n:
            (size,) = struct.unpack_from("<H", buf, pos)
            pos += 2
            (flag,) = struct.unpack_from("<I", buf, pos)
            body = pos + 4
            pos += size
            if flag == 0x80000000:
                break
            if flag in (0x10000, 0x20000):
                (k,) = struct.unpack_from("<I", buf, body)
                vals = struct.unpack_from(f"<{k}I", buf, body + 4)
                if flag == 0x10000:
                    mats = list(vals)
                else:
                    counters = sum(v >> 16 for v in vals)
        out.append((mats, counters))
    return out


class ClaudeAgent:
    def __init__(self, model=DEFAULT_MODEL, effort=DEFAULT_EFFORT, seed=None,
                 cap=40, client=None, name="Claude", verbose=False,
                 max_tokens=4000, timeout=300.0, backend=None,
                 deck_name="your deck", opp_deck_name="an unknown deck",
                 style="v3", memory="note", strict=False, deck_notes=None,
                 rules="goat", lines=None):
        self.deck_notes = deck_notes
        # combo lines (ygo.combos.Line) for this deck: runnable ones are
        # offered on the pilot's own Main Phase and then played prompt by
        # prompt without model calls, until the line finishes, leaves a
        # choice open, or something (an Ash Blossom) knocks it off course
        self.lines = list(lines or [])
        self._runner = None
        self._line_turn = None   # the turn a line was last run (one a turn)
        self._line_note = None   # what happened to it, for the next prompt
        self.last_line = None    # "line, step k" for an answer the line gave
        self.rules = rules  # "goat" or "mr5" (pool.rules_for)
        from .pool import rulings as _rulings
        self.rulings = _rulings()
        # strict: when a call still fails after the quick retries, wait and
        # keep trying (rate limits), then raise rather than play a random
        # move; a tournament game with a random move in it is worse than
        # a game that has to be rerun
        self.strict = strict
        # style v1: the first prompt (terse log, no rules block). v2: rules
        # block, playing advice, fuller log, trimmed message. v3: v2 without
        # the advice (which made Haiku passive). Old styles stay for A/B games. memory "note": stateless calls, the model's note is
        # its only memory. memory "chat": one conversation per duel (CLI
        # backend only), each message a delta.
        self.style = style
        self.memory = memory
        self._proc = None        # chat mode: the persistent claude process
        self._ctx = 0            # chat mode: tokens in the conversation
        self._cost_seen = 0.0
        self._glog = None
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
        self._kill_proc()
        if self._system_file:
            try:
                os.unlink(self._system_file)
            except OSError:
                pass
            self._system_file = None

    # -- observation ----------------------------------------------------
    def _zone_line(self, cards, hide, kind, extras=()):
        out = []
        for i, c in enumerate(cards[:6 if kind == "s" else 7]):
            if c is None:
                continue
            fd = not c.face_up
            tag = "field zone" if i == 5 and kind == "s" else \
                f"Extra Monster Zone {i - 4}" if i >= 5 else str(i + 1)
            row = self.db.cards.get(c.code) or {}
            if kind == "s" and not fd and row.get("type", 0) & 0x1000000:
                tag += f", Pendulum Zone, scale {(row['level'] >> 24) & 0xFF}"
            if hide and fd:
                out.append(f"[{tag}] set card" if kind == "s"
                           else f"[{tag}] face-down defense monster")
                continue
            nm = self.db.name(c.code)
            if kind == "m":
                more = ""
                if i < len(extras):
                    mats, counters = extras[i]
                    if mats:
                        more += (f", {len(mats)} Xyz material"
                                 f"{'s' if len(mats) != 1 else ''}: "
                                 + ", ".join(self.db.name(m) for m in mats))
                    if counters:
                        more += f", {counters} counter{'s' if counters != 1 else ''}"
                atk = c.attack if c.attack >= 0 else "?"  # mid-summon
                dfn = c.defense if c.defense >= 0 else "?"
                stats = (f"ATK {atk}, Link-{row['level'] & 0xFF} "
                         f"(arrows: {link_arrows(row['def_'])})"
                         if row.get("type", 0) & 0x4000000
                         else f"ATK {atk}/DEF {dfn}")
                out.append(f"[{tag}] {nm} ({POS.get(c.position & 0xF, '?')}, "
                           f"{stats}{more})")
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
        try:
            xm, xo = field_extras(duel, me), field_extras(duel, opp)
        except Exception:
            xm, xo = (), ()
        phase = PHASES.get(duel.phase, 'phase ' + hex(duel.phase))
        if duel.phase == 0x08 and isinstance(request, M.SelectChain):
            # the core reports the whole battle as one phase; the chain
            # window's timing says which step (a pilot once passed on
            # Injection Fairy Lily believing the Damage Step was still ahead)
            t = request.hint_timing[0] | request.hint_timing[1]
            if t & 0x4000:
                phase = "Battle Phase, Damage Step (damage calculation)"
            elif t & 0x2000:
                phase = "Battle Phase, Damage Step (before damage calculation)"
            elif t & 0x1000:
                phase = "Battle Phase, attack declared"
        lines = [
            f"Turn {duel.turn}, {phase}, "
            f"{turn_owner}. You went {went}.",
            f"LP: you {mine.lp}, opponent {theirs.lp}.",
            f"Your hand ({len(mine.hand)}): "
            f"{_counted(nm(c.code) for c in mine.hand if c)}",
            f"Your monsters: {self._zone_line(mine.mzone, False, 'm', xm)}",
            f"Your spells/traps: {self._zone_line(mine.szone, False, 's')}",
            f"Opponent monsters: {self._zone_line(theirs.mzone, True, 'm', xo)}",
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
        if self.style == "v1":
            for e in duel.events[self._seen_events:]:
                s = self._honest_line(e, me)
                if s:
                    self.log.append(s)
            self._seen_events = len(duel.events)
        else:
            if self._glog is None:
                from .gamelog import GameLog
                self._glog = GameLog(self.db, self._narrator.p, viewer=me)
            self.log.extend(_youify(s) for s in self._glog.feed(duel.events))
        chat = self.memory == "chat" and self._proc is not None
        tail_from = max(0, len(self.log) - (70 if self.style == "v1" else 45))
        if chat:
            tail_from = self._log_seen
        new_from = max(self._log_seen, tail_from)
        old, new = self.log[tail_from:new_from], self.log[new_from:]
        self._log_seen = len(self.log)
        if old or new:
            lines.append("Game log (recent):\n  " + "\n  ".join(old)
                         + ("\n" if old else "")
                         + "  -- since your last decision --\n  "
                         + ("\n  ".join(new) if new else "(nothing)"))
        mine_recent = [] if chat else [t for t in self.transcript[-6:]]
        if mine_recent:
            lines.append("Your last decisions: " + "; ".join(
                f"T{t['turn']}: {t['labels'][t['choice']]}" for t in mine_recent))
        if self.note and not chat:
            lines.append(f"Your private note from earlier: {self.note}")
        hint = getattr(duel, "last_select_hint", 0)
        lines.append(f"\nDecision: {prompt_title(request, self.db, hint)}")
        labels = [describe(request, r, self.db) for r in options]
        lines.append("Options:\n" + "\n".join(
            f"  {i}. {lab}" for i, lab in enumerate(labels)))
        # card reference for visible cards not already in the system prompt
        codes = []
        for c in list(mine.hand):
            if c:
                codes.append(c.code)
        for c in list(mine.grave) + list(theirs.grave) \
                + list(mine.removed) + list(theirs.removed):
            # v2: a card in a pile is quoted only if its text works from
            # there; the rest is dead weight repeated on every call
            if c and (self.style == "v1" or self.memory == "chat" or re.search(
                    r"\bGY\b|Graveyard|banished", self.db.text(c.code))):
                codes.append(c.code)
        for c in list(mine.mzone) + list(mine.szone):
            if c:
                codes.append(c.code)
        for c in list(theirs.mzone) + list(theirs.szone):
            if c and c.face_up:
                codes.append(c.code)
        codes += [l["code"] for l in chain]
        self._opp_seen = getattr(self, "_opp_seen", set()) | {
            c.code for c in list(theirs.grave) + list(theirs.removed) if c} | {
            c.code for c in list(theirs.mzone) + list(theirs.szone)
            if c and c.face_up}
        ref = []
        for code in dict.fromkeys(codes):
            if code in self._known:
                continue
            text = self.db.text(code)
            if text:
                ref.append(f"- {self.db.summary(code)}: {text}")
                if self.memory == "chat":
                    self._shown.add(code)
        if ref:
            lines.append(("New cards (printed text):\n" if chat else
                          "Card reference (cards not in your own deck list):\n")
                         + "\n".join(ref))
        return "\n".join(lines), labels

    # -- declaring a card name (Mind Crush, Prohibition) -------------------
    def _resolve_name(self, text, request):
        """A card name the model wrote -> a code the engine will accept."""
        raw = self.db._db
        if not hasattr(self, "_by_name"):
            self._by_name = {}
            for cid, row in raw.cards.items():
                n = raw.names.get(cid, "")
                if n and not row["alias"] and not n.endswith(")"):
                    self._by_name.setdefault(n.lower(), cid)
        key = clean(text).strip().lower()
        code = self._by_name.get(key)
        if code is None:
            import difflib
            m = difflib.get_close_matches(key, self._by_name, n=1, cutoff=0.85)
            code = self._by_name[m[0]] if m else None
        if code is not None and request.declarable(raw.cards[code]):
            return code
        return None

    def _announce_codes(self, duel, request):
        """Suggestions for a declaration: the opponent's cards this seat
        has seen, then its own list as a last resort (never empty)."""
        me = request.player
        ps = snapshot(duel)
        seen = set(getattr(self, "_opp_seen", ()))
        theirs = ps[1 - me]
        for c in list(theirs.grave) + list(theirs.removed):
            if c:
                seen.add(c.code)
        for c in list(theirs.mzone) + list(theirs.szone):
            if c and c.face_up:
                seen.add(c.code)
        own = [c.code for loc in (ps[me].deck, ps[me].hand, ps[me].grave)
               for c in loc if c]
        out = []
        for code in sorted(seen, key=self.db.name) + own:
            base = self._resolve_name(self.db.name(code), request)
            if base is not None and base not in out:
                out.append(base)
            if len(out) >= 40:
                break
        return out or [next(c for c, r in self.db._db.cards.items()
                            if request.declarable(r))]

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
        out = SYSTEM.format(deck=self.deck_name, opp_deck=self.opp_deck_name,
                            table=TABLE_MR5 if self.rules == "mr5" else TABLE_GOAT)
        if self.style != "v1":
            out += "\n" + RULES + (RULES_MR5 if self.rules == "mr5" else "")
        if self.style == "v2":
            out += "\n" + HABITS
        if self.style not in ("v1", "v2") and self.rulings:
            out += ("\nRulings that have caught players out at this table:\n"
                    + self.rulings + "\n")
        if self.memory == "chat":
            out += CHAT_NOTE
        out += f"\nYour main deck ({len(main)} cards), with printed card text:\n" \
            + block(main)
        if extra:
            out += f"\n\nYour Extra Deck ({len(extra)} cards):\n" + block(extra)
        if self.deck_notes:
            out += ("\n\nHow this deck wins (notes from an experienced pilot "
                    "of it):\n" + self.deck_notes)
        if self.lines:
            out += ("\n\nCombo lines for this deck (standard sequences, checked "
                    "in this engine). When you hold a line's starting cards on "
                    "your own Main Phase, the options include \"Run combo line: "
                    "<name>\": the line is then played for you step by step, and "
                    "you are asked again only where it leaves a choice open, "
                    "when the opponent responds, or when it can't continue (you "
                    "are told where it stopped). Lines marked (reference) are "
                    "not run for you; play them yourself if you want them.\n\n"
                    + "\n\n".join(ln.text + ("" if ln.runnable else "\n(reference)")
                                  for ln in self.lines))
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

    def _ask_cli(self, system, user, raw=False):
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
        proc = subprocess.run(cmd, input=user, capture_output=True, text=True,
                              timeout=self._timeout, env=self._cli_env(),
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
        if raw:
            return res.get("result") or "", use
        data = res.get("structured_output")
        if data is None:
            try:
                data = parse_reply(res.get("result") or "")
            except ValueError as e:
                raise _CallError(str(e), use)
        return data, use

    # chat mode: one `claude -p` process per duel, fed one user message
    # per decision over stream-json, so the conversation is the memory and
    # everything already said is a cache hit
    CHAT_LIMIT = 120_000  # tokens; past this the conversation restarts

    def _kill_proc(self):
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=5)
            except Exception:
                pass
            self._proc = None

    def _start_proc(self, system):
        import queue
        import threading
        if self._system_file is None:
            fd, self._system_file = tempfile.mkstemp(prefix="ygo_sys_",
                                                     suffix=".txt")
            with os.fdopen(fd, "w") as f:
                f.write(system)
        cmd = ["claude", "-p", "--model", self.model,
               "--system-prompt-file", self._system_file,
               "--tools", "", "--strict-mcp-config",
               "--disable-slash-commands", "--no-session-persistence",
               "--setting-sources", "", "--input-format", "stream-json",
               "--output-format", "stream-json", "--verbose"]
        if self.effort:
            cmd += ["--effort", self.effort]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, env=self._cli_env(),
            cwd=tempfile.gettempdir())
        self._q = queue.Queue()

        def pump(proc=self._proc, q=self._q):
            for line in proc.stdout:
                q.put(line)
            q.put(None)
        threading.Thread(target=pump, daemon=True).start()
        self._cost_seen = 0.0
        self._ctx = 0

    def _cli_env(self):
        env = dict(os.environ)
        env.pop("CLAUDECODE", None)  # allow running from inside a session
        # the CLI cache-writes each message; nothing reads a stateless
        # message back and a conversation is re-read within seconds, so
        # the 5-minute write (1.25x input) beats the default 1-hour (2x)
        env.setdefault("CLAUDE_CODE_MESSAGES_PROMPT_CACHE_TTL", "5m")
        return env

    def _ask_chat(self, system, user, raw=False):
        import queue
        if self._proc is None or self._proc.poll() is not None:
            self._kill_proc()
            self._start_proc(system)  # died mid-duel: carry on in a new one
        self._proc.stdin.write(json.dumps({"type": "user", "message": {
            "role": "user", "content": user}}) + "\n")
        self._proc.stdin.flush()
        deadline = time.time() + self._timeout
        while True:
            try:
                line = self._q.get(timeout=max(1.0, deadline - time.time()))
            except queue.Empty:
                self._kill_proc()
                raise RuntimeError("chat call timed out")
            if line is None:
                self._kill_proc()
                raise RuntimeError("claude process ended")
            try:
                res = json.loads(line)
            except ValueError:
                continue
            if res.get("type") == "result":
                break
        u = res.get("usage") or {}
        total = res.get("total_cost_usd", 0.0) or 0.0
        use = dict(
            input=u.get("input_tokens", 0) or 0,
            output=u.get("output_tokens", 0) or 0,
            cache_read=u.get("cache_read_input_tokens", 0) or 0,
            cache_write=u.get("cache_creation_input_tokens", 0) or 0,
            thinking=(u.get("output_tokens_details") or {}).get(
                "thinking_tokens", 0) or 0,
            cost_usd=max(0.0, total - self._cost_seen),
            api_ms=res.get("duration_api_ms", 0) or 0)
        self._cost_seen = total
        self._ctx = use["input"] + use["cache_read"] + use["cache_write"] \
            + use["output"]
        if res.get("is_error"):
            self._kill_proc()
            raise _CallError(f"claude error: {str(res.get('result'))[:300]}",
                             use)
        if raw:
            return res.get("result") or "", use
        try:
            return parse_reply(res.get("result") or ""), use
        except ValueError as e:
            raise _CallError(str(e), use)

    def _ask(self, system, user):
        if self.memory == "chat" and self.backend == "cli":
            return self._ask_chat(system, user)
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
        announce = isinstance(request, M.AnnounceCard)
        if announce:
            options = [request.encode(c) for c in
                       self._announce_codes(duel, request)]
        else:
            options = llm_options(request, self.rng, duel, cap=self.cap)
        zone_hint = None
        if isinstance(request, M.SelectPlace) and request.count == 1 \
                and len(options) == 1 and self._zone_matters(request):
            # which zone to lock, or the column a card like Infinite
            # Impermanence will watch, is the pilot's call
            options = [request.encode([p]) for p in request.free_places()]
            zone_hint = ("Zones are numbered 1-5 from each player's own left, "
                         "so your zone N shares a column with the opponent's "
                         "zone 6-N (and with your other zone N).")
        # several cards out of many (Mudora returning 1-3 of 20 GY cards):
        # too many sets to list, so list each card once and take "picks"
        pick_mode = False
        if isinstance(request, M.SelectCard) and request.max > 1:
            from math import comb
            n = len(request.cards)
            sets = sum(comb(n, k) for k in range(max(1, request.min),
                                                 min(request.max, n) + 1))
            pick_mode = sets > 60  # more than llm_options lists in full
        self.last_line = None
        open_choice = None
        if self._runner is not None and not announce:
            got = self._line_step(duel, request, options)
            if isinstance(got, bytes):
                return got
            open_choice = got  # None, or the step that leaves this choice open
        if len(options) == 1 and not announce:
            return options[0]  # forced: nothing to decide
        waiting = self._waiting_window(duel, request)
        if waiting is not None and not self._wait_hit(duel):
            self.usage["auto_passes"] = self.usage.get("auto_passes", 0) + 1
            return waiting  # holding a response for a named card
        if self._system is None:
            self._system = self._build_system(duel, me)
        if self.memory == "chat" and self.backend == "cli" and (
                self._proc is None or self._proc.poll() is not None
                or self._ctx > self.CHAT_LIMIT):
            # (re)start the conversation: the first message is a full view
            self._kill_proc()
            self._shown = set()
            self._known_base = getattr(self, "_known_base", set(self._known))
            self._log_seen = 0
        if self.memory == "chat":
            self._known = self._known_base | self._shown
        if pick_mode:
            options = [request.encode([i]) for i in range(len(request.cards))]
        user, labels = self._observe(duel, request, options)
        if pick_mode:
            user += (f'\nChoose {request.min}–{request.max} of these cards: answer '
                     f'with "picks", the list of their option numbers (e.g. '
                     f'[0, 3]); "choice" is then ignored.')
        offers = self._line_offers(duel, request, options, labels) \
            if open_choice is None and not announce else []
        if offers:
            n = len(labels)
            extra = "".join(f"\n  {n + k}. Run combo line: {ln.name}"
                            for k, ln in enumerate(offers))
            head = user.index("Options:\n")
            last = f"  {n - 1}. {labels[-1]}"
            at = user.index(last, head) + len(last)
            user = user[:at] + extra + user[at:]
            labels = labels + [f"Run combo line: {ln.name}" for ln in offers]
            options = options + [None] * len(offers)
        if open_choice is not None:
            user += (f"\n(You are running the combo line \"{self._runner.line.name}\", "
                     f"step {self._runner.i + 1}: {open_choice}\nThis choice is "
                     "yours; the line carries on after it.)")
        if self._line_note:
            user += "\n" + self._line_note
            self._line_note = None
        if waiting is not None:
            user += ('\nIf you pass, you may add "wait_for": the names of the '
                     'opponent\'s cards you are holding your response for, '
                     'comma-separated. Until one of them is activated, you '
                     'will not be asked again this phase (leave it out to be '
                     'asked at every chance).')
        if zone_hint:
            user += "\n" + zone_hint
        if announce:
            user += ('\nThe options above are only cards you have seen. To '
                     'declare any other card, add "card": "<exact card name>" '
                     'to your JSON answer; it overrides "choice".')
        if self.memory == "chat" and self.backend == "cli" and self._proc is None:
            self._start_proc(self._system)
        t0 = time.perf_counter()
        prompt_shown = user
        slow = 0
        choice, why, say, note, err = None, "", "", None, None
        data = None
        use_total = {}
        for attempt in range(3):
            err = None
            try:
                data, use = self._ask(self._system, user)
                for k, v in use.items():
                    use_total[k] = use_total.get(k, 0) + v
                choice = int(data.get("choice", -1))
                if pick_mode:
                    resp = _picks_response(request, data)
                    if resp is None:
                        raise _CallError(f"invalid picks {data.get('picks')!r}", {})
                    options.append(resp)
                    labels.append(describe(request, resp, self.db))
                    choice = len(options) - 1
                if announce and data.get("card"):
                    code = self._resolve_name(str(data["card"]), request)
                    if code is not None:
                        resp = request.encode(code)
                        if resp not in options:
                            options.append(resp)
                            labels.append(describe(request, resp, self.db))
                        choice = options.index(resp)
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
            if self.memory == "chat" and self._proc is not None:
                user = ("That reply could not be used (" + (err or "")[:80]
                        + "). Answer the same decision again with only the "
                        "JSON object.")
        while self.strict and choice is None and slow < 8:
            slow += 1
            time.sleep(60)
            try:
                data, use = self._ask(self._system, prompt_shown)
                for k, v in use.items():
                    use_total[k] = use_total.get(k, 0) + v
                c = int(data.get("choice", -1))
                if pick_mode:
                    resp = _picks_response(request, data)
                    c = -1
                    if resp is not None:
                        options.append(resp)
                        labels.append(describe(request, resp, self.db))
                        c = len(options) - 1
                if 0 <= c < len(options):
                    choice, err = c, None
                    why = str(data.get("why", "") or "")
                    say = str(data.get("say", "") or "")
                    note = str(data.get("note", "") or "")
            except Exception as e:
                err = f"{type(e).__name__}: {e}"[:400]
        user = prompt_shown
        self._count(use_total)
        if choice is None and self.strict:
            raise RuntimeError(f"model call failed: {err}")
        self.usage["calls"] += 1
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        if choice is None:
            self.usage["errors"] += 1
            if pick_mode:  # single cards may be too few: a legal random set
                options.append(request.sample_response(self.rng))
                labels.append(describe(request, options[-1], self.db))
                choice = len(options) - 1
            else:
                choice = self.rng.randrange(len(options))
            why, say = "(model call failed; random legal action)", ""
        if waiting is not None:
            names = [n.strip().lower() for n in str(
                (data or {}).get("wait_for", "") if choice is not None and
                options[choice] == waiting else "").split(",") if n.strip()]
            self._wait = ((duel.turn, duel.phase), set(names)) if names else None
        if options[choice] is None:  # "Run combo line: ..."
            line = offers[choice - (len(options) - len(offers))]
            from .combos import LineRunner
            self._runner = LineRunner(line, self.db)
            self._line_turn = duel.turn
            got = self._line_step(duel, request, options[:len(options) - len(offers)])
            if isinstance(got, bytes):
                resp = got
            else:  # the first step is not on offer after all
                self._runner = None
                resp = options[0] if options[0] is not None else next(o for o in options if o)
        else:
            resp = options[choice]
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
        self._last_label = labels[choice] if choice < len(labels) else ""
        if self.verbose:
            print(f"[{self.name}] T{duel.turn} -> {labels[choice]}"
                  f"  | {why}"
                  f"{'  !! ' + err if err else ''}  ({self.last_ms:.0f} ms, "
                  f"${use_total.get('cost_usd', 0):.4f})", flush=True)
        return resp

    # -- combo lines ------------------------------------------------------
    def _line_step(self, duel, request, options):
        """With a line running: the response it gives (bytes), or the text
        of the step that leaves this choice to the model, or None when the
        line is over (it finished or broke; a note says which)."""
        from .state import current_chain
        r = self._runner
        if duel.turn != self._line_turn:
            self._runner = None
            return None
        labels = [describe(request, o, self.db) for o in options]
        chain = current_chain(duel)
        if isinstance(request, M.SelectChain) and chain and \
                chain[-1].get("controller") not in (None, request.player):
            # the opponent responded: that decision is the model's, and the
            # line carries on afterwards if it still can
            return f"the opponent has responded ({self.db.name(chain[-1]['code'])})."
        j = r.choose(request, options, labels, chain_links=len(chain))
        if j is not None:
            self.usage["line_auto"] = self.usage.get("line_auto", 0) + 1
            self.last_line = f"{r.line.name}, step {r.i + 1}"
            return options[j]
        if r.deferred:
            return r.line.steps[r.i].text if r.i >= 0 else r.line.name
        self._line_note = (f"(The combo line \"{r.line.name}\" "
                           + ("is complete." if r.done and not r.broke else
                              f"stopped: {r.broke or 'it did not fit this prompt'}. "
                              "You are playing on your own from here.") + ")")
        self._runner = None
        return None

    def _line_offers(self, duel, request, options, labels):
        """Lines to offer: own Main Phase, no line run yet this turn, the
        starting cards in hand and the first step available now."""
        if not self.lines or self._runner is not None or \
                not isinstance(request, M.SelectIdleCmd) or \
                duel.turn_player != request.player or self._line_turn == duel.turn:
            return []
        from .combos import LineRunner, hand_has
        hand = [self.db.name(c.code).lower()
                for c in snapshot(duel)[request.player].hand if c]
        out = []
        for ln in self.lines:
            if hand_has(ln, hand) and \
                    LineRunner(ln, self.db)._start_step(0, options, labels) is not None:
                out.append(ln)
        return out[:4]


    _last_label = ""  # the label of the model's last choice

    def _zone_matters(self, request):
        """A zone choice worth a model call: a zone to lock, or placing a
        card whose text cares about columns (Infinite Impermanence)."""
        if request.disfield:
            return True
        if not any(p[1] == 8 for p in request.free_places()):
            return False
        if not hasattr(self, "_column_names"):
            self._column_names = [
                self.db.name(c).lower() for c in self._known
                if "column" in (self.db.text(c) or "").lower()]
        lab = self._last_label.lower()
        return any(n and n in lab for n in self._column_names)

    _wait = None  # ((turn, phase), {card names}) while holding a response

    def _waiting_window(self, duel, request):
        """The pass response if this is an optional response window in the
        opponent's turn (where hand traps are held), else None."""
        if not isinstance(request, M.SelectChain) or request.forced \
                or not request.chains or duel.turn_player == request.player:
            return None
        resp = request.encode(None)
        return resp

    def _wait_hit(self, duel):
        """True when a model call is due: no wait list for this phase, a
        card it names is on the chain, or the chain targets your cards."""
        if self._wait is None or self._wait[0] != (duel.turn, duel.phase):
            self._wait = None
            return True
        try:
            from .state import current_chain
            names = {self.db.name(l["code"]).lower() for l in current_chain(duel)}
        except Exception:
            return True
        if names & self._wait[1]:
            self._wait = None
            return True
        if self._me in getattr(duel, "targeted", ()):
            return True  # one of your cards is targeted: worth a look
        return False

    DEBRIEF = (
        "Before you go, a short post-game review. Answer with only a JSON "
        "object with these keys (plain strings; empty if nothing to say):\n"
        '"rulings": card interactions or rules that resolved differently '
        "from what you expected, or that you were unsure about. Name the "
        "cards and say what happened.\n"
        '"decisive_play": the play that most decided the result, by either '
        "player: the turn the game swung, whether or not the play took any "
        "skill (a timely Snatch Steal or Black Luster Soldier counts). Say "
        "whose it was and why it mattered.\n"
        '"worst_play": the worst play or biggest mistake of the game, by '
        "either player (your own included). Say whose it was and why.\n"
        '"deck_change": one change you would make to your decklist (a card '
        'out, a card in) and why, or "none".')

    def debrief(self, duel, me):
        """After the game: ask the pilot what surprised it, the best and
        worst plays, and a deck change. In chat mode it has the whole game
        in its context; otherwise it gets only its note and the end of the
        log. Returns a dict (keys as in DEBRIEF, plus usage), or None for a
        pilot that never made a decision."""
        if self._narrator is None or self._system is None:
            return None
        if self._glog is not None:
            self.log.extend(_youify(t) for t in self._glog.feed(duel.events))
        chat = self.memory == "chat" and self.backend == "cli" \
            and self._proc is not None and self._proc.poll() is None
        tail = self.log[self._log_seen:] if chat else self.log[-60:]
        w = duel.winner
        res = ("you won" if w == me else "you lost" if w in (0, 1)
               else "it was a draw")
        try:
            p = snapshot(duel)
            lp = f" Final LP: you {p[me].lp}, opponent {p[1 - me].lp}."
        except Exception:
            lp = ""
        user = f"The duel is over: {res} on turn {duel.turn}.{lp}\n"
        if tail:
            user += "Game log " + ("since your last decision" if chat
                                   else "(the end of the game)") \
                + ":\n  " + "\n  ".join(tail) + "\n"
        if not chat and self.note:
            user += f"Your private note from the game: {self.note}\n"
        user += "\n" + self.DEBRIEF
        try:
            if chat:
                text, use = self._ask_chat(self._system, user, raw=True)
            elif self.backend == "cli":
                text, use = self._ask_cli(self._system, user, raw=True)
            else:
                return None  # the API path forces the move schema
        except Exception as e:
            return dict(error=f"{type(e).__name__}: {e}"[:300])
        self._count(use)
        out = dict(usage=use, raw=text[:4000])
        m = re.search(r"\{.*\}", text or "", re.S)
        try:
            data = json.loads(m.group(0)) if m else {}
        except ValueError:
            data = {}
        for k in ("rulings", "decisive_play", "best_play", "worst_play", "deck_change"):
            v = data.get(k, "")
            out[k] = v if isinstance(v, str) else json.dumps(v)
        return out

def _picks_response(request, data):
    """The SelectCard response for a pick-mode answer ("picks", else the
    lone "choice"), or None if the picks are not a legal set."""
    picks = data.get("picks")
    if not isinstance(picks, list) or not picks:
        picks = [data.get("choice", -1)]
    try:
        picks = sorted({int(x) for x in picks})
    except (TypeError, ValueError):
        return None
    if request.min <= len(picks) <= request.max and \
            all(0 <= x < len(request.cards) for x in picks):
        return request.encode(picks)
    return None


class _CallError(RuntimeError):
    def __init__(self, msg, use):
        super().__init__(msg)
        self.use = use
