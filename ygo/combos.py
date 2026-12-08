"""Scripted combo lines for decks whose turns are long fixed sequences.

decks/combos/<deck>.md holds a deck's standard lines (see the format at the
top of each file). A pilot holding a line's starting cards in its Main
Phase may pick "Run line: ..." as one option; from then on a LineRunner
answers each engine prompt that the line's current step covers, without a
model call, and gives control back (with a note saying where) as soon as
a prompt falls outside the line: an opponent's negation, a missing search
target, a card already used. The model never loses the ability to deviate;
it only stops paying a call for every click of a known sequence.

Step format (one engine action per step):
  N. <Verb> <Card> [(where)] [using A + B] [→ choices: costs, targets,
     cards searched/sent/summoned, in the order the engine asks]
Verbs: Normal Summon, Set, Special Summon, Link/Synchro/Xyz/Fusion/Ritual/
Pendulum Summon, Activate, (anything else is matched by card name only).
"""
import os
import re
from dataclasses import dataclass, field

from . import messages as M
from .describe import describe

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMBO_DIR = os.path.join(REPO, "decks", "combos")


@dataclass
class Step:
    text: str
    verb: str            # summon / set / special / activate / any
    card: str | None     # the card the step acts with, lowercase
    picks: list = field(default_factory=list)   # names chosen in the step
    via: str | None = None   # Fusion/Ritual: the spell that does it
    optional: bool = False   # "(if ...)", "skip if", "optional": skipped if unavailable
    trigger: bool = False    # "X trigger → ...": begun only from a chain window
    alts: list = field(default_factory=list)  # "Havnis, Merrli or Scheiren was milled": any of them


@dataclass
class Line:
    name: str
    start: list          # card names needed in hand (lowercase, with repeats)
    ends: str
    choke: str
    steps: list
    text: str            # the line as written, for the prompt
    start_text: str = ""
    runnable: bool = True    # False: a pattern for the opponent's turn (text only)
    names: list = field(default_factory=list)    # the deck's card names
    aliases: dict = field(default_factory=dict)


_COMMON = {"dark", "light", "water", "earth", "fire", "wind", "divine", "black",
           "white", "great", "super", "mystical", "card", "monster", "spell",
           "trap", "call", "the", "number", "infinite", "called", "triple",
           "forbidden", "pot", "book", "solemn", "crossout", "foolish",
           "instant", "one", "there", "maxx", "ghost", "effect", "royal",
           "pendulum", "fusion", "ritual", "synchro", "xyz", "link", "summon",
           "special", "normal", "quick", "field", "deck", "hand", "chain"}


def _aliases(names):
    """Short forms writers use for a deck's cards ('Kagari' for 'Sky
    Striker Ace - Kagari', 'Shurit' for 'Shurit, Strategist of the Nekroz',
    'Hedgehog' for 'Shaddoll Hedgehog'), kept only when unambiguous."""
    cand = {}
    for n in names:
        forms = {n.split(" - ")[-1], n.split(",")[0], n.split()[-1],
                 " ".join(n.split()[-2:])}
        if n.split()[0] not in _COMMON:  # "Kelbek" for Kelbek the Ancient Vanguard
            forms.add(n.split()[0])
        for f in forms:
            f = f.strip()
            if len(f) >= 4 and f != n:
                cand.setdefault(f, set()).add(n)
    return {f: next(iter(v)) for f, v in cand.items()
            if len(v) == 1 and f not in names and f.lower() not in _COMMON}


def _names_in(text, names, aliases=None):
    """Card names from `names` in `text`, in order of appearance, longest
    match first so 'Kashtira Fenrir' beats 'Kashtira'."""
    low = text.lower()
    found, taken = [], [False] * len(low)
    aliases = aliases or {}
    for n in sorted(list(names) + list(aliases), key=len, reverse=True):
        start = 0
        while True:
            i = low.find(n, start)
            if i < 0:
                break
            edge = (i == 0 or not low[i - 1].isalnum()) and (
                i + len(n) >= len(low) or not low[i + len(n)].isalnum())
            if edge and not any(taken[i:i + len(n)]):
                found.append((i, aliases.get(n, n)))
                for k in range(i, i + len(n)):
                    taken[k] = True
            start = i + 1
    return [n for _, n in sorted(found)]


_VERBS = (("normal summon", "summon"), ("tribute summon", "summon"),
          ("set", "set"), ("pendulum summon", "pendulum"),
          ("fusion summon", "fusion"), ("ritual summon", "ritual"),
          ("link summon", "special"), ("synchro summon", "special"),
          ("xyz summon", "special"), ("special summon", "special"),
          ("activate", "activate"), ("chain", "activate"))


def parse_step(text, names, aliases=None):
    body = re.sub(r"^\s*\d+[.)]\s*", "", text).strip()
    low = body.lower()
    # optional: conditional on a mill or on what is held, or discretionary
    # backrow; the runner skips it when it is not on offer
    optional = bool(re.match(r"\(?\s*(if |optional|skip |branch|set spell|set .* from hand|set (the |any |your )?(\w+ )?(traps?|backrow|spells?)\b)", low)) or \
        bool(re.search(r"\b(skip if|optional\b|if able|if held|e\.g\.)", low))
    lead = re.sub(r"^\([^)]*\)\s*", "", low)
    verb = next((v for k, v in _VERBS if lead.startswith(k)), "any")
    head, _, tail = body.partition("→")
    # parentheticals are commentary ("(the effect it gains from Ratpier)",
    # "(e.g. Scheiren after a Havnis)"): their names are not picks
    bare = lambda t: re.sub(r"\([^()]*\)", " ", re.sub(r"\([^()]*\)", " ", t))
    head_names = _names_in(bare(head), names, aliases) or _names_in(head, names, aliases)
    card = head_names[0] if head_names else None
    picks = head_names[1:] + _names_in(bare(tail), names, aliases)
    # a trigger step ("Kitkallos trigger (Special Summoned) → ...", "Branch
    # (Havnis, Merrli or Scheiren was milled) → A's trigger → ..."): it can
    # only begin where the engine offers the trigger, never from the menu
    segs = body.split("→")
    trigger = verb == "any" and bool(re.search(
        r"\btrigger", " ".join(segs[:2]), re.I)) and not re.search(
        r"\b(CL ?\d|chain link|in one chain|fire together|chain both)", body, re.I)
    alts = []
    if trigger and len(head_names) > 1 and re.search(r"\bor\b", head, re.I):
        alts, card = head_names, head_names[0]
        picks = _names_in(bare(tail), names, aliases)
    via = None
    if verb in ("fusion", "ritual"):
        m = re.search(r"\((?:via|with|using)\s+([^)]*)\)", head, re.I)
        vn = _names_in(m.group(1), names, aliases) if m else []
        via = vn[0] if vn else None
    return Step(text=body, verb=verb, card=card, picks=picks, via=via,
                optional=optional, trigger=trigger, alts=alts)


def parse_file(path, names):
    """Lines from a combos file. `names`: lowercase card names of the deck
    (main + extra), so steps resolve to real cards."""
    with open(path) as f:
        raw = f.read()
    out = []
    aliases = _aliases(names)
    for block in re.split(r"(?m)^==\s*Line:\s*", raw)[1:]:
        title, _, rest = block.partition("\n")
        fields, steps, last = {}, [], None
        for ln in rest.splitlines():
            m = re.match(r"\s*(start|ends|choke|source|confidence):\s*(.*)", ln, re.I)
            if m:
                last = m.group(1).lower()
                fields[last] = m.group(2).strip()
            elif re.match(r"\s*\d+[.)]\s", ln):
                st = parse_step(ln, names, aliases)
                if steps and re.match(r"[^→]{0,60}\bresolves?\b", st.text, re.I):
                    # "Multirole resolves → Set Engage": the choices inside an
                    # earlier step's chain, not a new action
                    prev = steps[-1]
                    prev.picks += ([st.card] if st.card else []) + st.picks
                    prev.text += " " + st.text
                    continue
                steps.append(st)
                last = "step"
            elif not ln.strip() or ln.lstrip().startswith(("#", "==")):
                continue
            elif last == "step":
                steps[-1] = parse_step(steps[-1].text + " " + ln.strip(), names, aliases)
            elif last:
                fields[last] += "\n  " + ln.strip()
        if not steps:
            continue
        # the line is played up to the Battle Phase; battle and what follows
        # are the pilot's (they stay in the text the model reads)
        cut = next((k for k, st in enumerate(steps) if k and re.match(
            r"\(?\s*(enter (the )?battle phase|battle phase|attack|declare an attack|in the battle phase)",
            st.text, re.I)), None)
        exec_steps = steps[:cut] if cut else steps
        start = []
        # the cards to hold: the start text up to "in hand" (else up to the
        # first ; or .), parentheticals ("(or Terraforming)") dropped;
        # names keep their commas, "2x Name" counts
        st = fields.get("start", "").split("\n")[0]
        m = re.search(r"\bin (your )?hand\b", st, re.I)
        seg = st[:m.start()] if m else re.split(r"[;.](\s|$)", st)[0]
        seg = re.sub(r"\([^)]*\)", "", seg)
        seg = re.sub(r"\s+or\s+[^+;,]*", "", seg)  # "X or Y": X
        for n in _names_in(seg, names, aliases):
            at = seg.lower().find(n)
            c = re.search(r"(\d+)\s*x\s*$", seg.lower()[:at]) if at >= 0 else None
            start += [n] * (int(c.group(1)) if c else 1)
        text = "\n".join([f"Line: {title.strip()}",
                          f"start: {fields.get('start', '')}",
                          f"ends: {fields.get('ends', '')}"]
                         + [f"{i + 1}. {s.text}" for i, s in enumerate(steps)]
                         + ([f"choke: {fields['choke']}"] if fields.get("choke") else []))
        out.append(Line(name=title.strip(), start=start,
                        ends=fields.get("ends", ""), choke=fields.get("choke", ""),
                        steps=exec_steps, text=text, names=names, aliases=aliases,
                        start_text=fields.get("start", ""),
                        runnable=not re.search(r"opponent's turn", title, re.I)))
    return out


VERIFIED = os.path.join(COMBO_DIR, "verified.json")
MIN_RATE = 0.75  # a line is run for the pilot only if it finished this often


def verified():
    """{deck: {line name: [finished, runs]}} from llm/test_combos.py --record."""
    if not os.path.exists(VERIFIED):
        return {}
    import json
    with open(VERIFIED) as f:
        return json.load(f)


def deck_lines(deck_key, db, codes, verified_only=False):
    """The combo lines for a registered deck (empty if it has none).
    verified_only: lines the engine tester finished often enough are
    runnable; the others are kept as text (runnable False)."""
    path = os.path.join(COMBO_DIR, f"{deck_key}.md")
    if not os.path.exists(path):
        return []
    names = sorted({db.name(c).lower() for c in codes})
    lines = parse_file(path, names)
    if verified_only:
        ok = verified().get(deck_key, {})
        for ln in lines:
            fin, runs = ok.get(ln.name, (0, 0))
            if not runs or fin / runs < MIN_RATE:
                ln.runnable = False
    return lines


def hand_has(line, hand_names):
    if not line.runnable or not line.start:
        return False
    pool = list(hand_names)
    for n in line.start:
        if n in pool:
            pool.remove(n)
        else:
            return False
    return True


class LineRunner:
    """Answers the prompts one line covers. choose() returns an option
    index, or None: either the line no longer fits (`broke` says why and
    control goes back to the model for good) or the step leaves this one
    choice open (`deferred` is set: the model answers this prompt and the
    line carries on)."""

    def __init__(self, line, db):
        self.line, self.db = line, db
        self.i = -1           # index of the step being carried out
        self.pending = []     # names still to pick inside that step
        self.broke = None
        self.deferred = False
        self._chained = False
        self.auto = 0         # prompts answered without a model call
        self.used = []        # cards whose trigger a step began (once per turn)
        self.owed = None      # a step to chain under the one just begun

    @property
    def done(self):
        return self.i >= len(self.line.steps) - 1

    def _label_names(self, label):
        label = re.sub(r"\s+—[^(]*?(?=\s*\(|$)", "", label)  # drop effect descriptions
        if self.line.names:
            body = re.sub(r"\((?:your|opp)[^)]*\)", "", label.split(":", 1)[-1])
            return _names_in(body, self.line.names)
        return [n.lower().strip() for n in re.findall(r"(?:Select|Unselect|Activate|Chain|Resolve|Summon|Special Summon|Set monster|Set spell/trap|Declare):\s*([^(,]+?)(?:\s*\(|,|$)", label)] + \
            [n.lower().strip() for n in re.findall(r",\s*([^(,]+?)\s*\((?:your|opp)", label)]

    def trigger_cards(self, k):
        """The cards whose trigger begins trigger step k: the ones it names
        ("Havnis, Merrli or Scheiren"), or for "that monster's trigger" the
        cards the step before it names, less those whose trigger the line
        has already used."""
        s = self.line.steps[k]
        if s.alts:
            got = list(s.alts)
        elif s.card:
            return [s.card]
        elif k:
            got = _names_in(self.line.steps[k - 1].text, self.line.names, self.line.aliases)
        else:
            got = []
        return [n for n in got if n not in self.used]

    def _start_step(self, k, options, labels):
        """Index of the option that begins step k, or None."""
        s = self.line.steps[k]
        if s.trigger:
            ok = self.trigger_cards(k)
            hits = [j for j, lab in enumerate(labels)
                    if lab.startswith(("Chain:", "Resolve:"))
                    and self._label_names(lab)[:1] and self._label_names(lab)[0] in ok]
            if s.alts or not s.card:  # the order the step names them in
                hits.sort(key=lambda j: ok.index(self._label_names(labels[j])[0]))
            return hits[0] if hits else None
        want = s.via if s.verb in ("fusion", "ritual") and s.via else s.card
        if s.verb == "pendulum":
            j = next((j for j, lab in enumerate(labels) if lab.startswith("Pendulum Summon")), None)
            if j is not None:
                return j
        if want is None:
            return None
        prefixes = {"summon": ("Summon:",), "set": ("Set monster:", "Set spell/trap:"),
                    "special": ("Special Summon:",), "pendulum": ("Special Summon:", "Activate:"),
                    "activate": ("Activate:", "Chain:", "Resolve:"),
                    "fusion": ("Activate:", "Chain:"), "ritual": ("Activate:", "Chain:"),
                    "any": ("Activate:", "Chain:", "Resolve:", "Summon:", "Special Summon:",
                            "Set monster:", "Set spell/trap:")}[s.verb]
        hits = [j for j, lab in enumerate(labels)
                if lab.startswith(prefixes) and self._label_names(lab)[:1] == [want]]
        if not hits:
            return None
        if len(hits) > 1:  # several effects of one card: pick by the step's words
            # score the effect description only; on a tie the plain card
            # activation (no description) wins
            words = set(re.findall(r"[a-z]{4,}", s.text.lower()))

            def score(j):
                desc = labels[j].split("—", 1)[1] if "—" in labels[j] else ""
                return (-len(words & set(re.findall(r"[a-z]{4,}", desc.lower()))), bool(desc))
            hits.sort(key=score)
        return hits[0]

    def choose(self, request, options, labels, chain_links=None):
        """chain_links: links on the chain right now (from the duel state),
        to tell a chain still being built from a fresh window."""
        self.deferred = False
        if self.broke:
            return None
        steps = self.line.steps
        top = isinstance(request, (M.SelectIdleCmd, M.SelectChain))
        # a chain window straight after one of our own chain links is the
        # same chain still being built: start another step in it only if
        # the line says to chain it (otherwise a trigger meant to resolve
        # afterwards would resolve first)
        building = isinstance(request, M.SelectChain) and (
            chain_links > 0 if chain_links is not None else self._chained)
        self._chained = False
        if top:
            if self.owed is not None and isinstance(request, M.SelectChain):
                # chain the step held back so that it is the last link
                k, self.owed = self.owed, None
                j = self._start_step(k, options, labels)
                if j is not None:
                    self._chained = True
                    self.auto += 1
                    return j
            # the next step starts here (a chain window or the main menu);
            # optional steps that are not on offer are skipped
            nxt = self.i + 1
            k = nxt
            while k < len(steps):
                j = self._start_step(k, options, labels)
                # mid-chain, start a step only if the line says to chain it;
                # a trigger is always taken in the window that offers it
                # (passing it loses it)
                if j is not None and building and not steps[k].trigger and not re.search(
                        r"\bchain|\bCL ?\d|in response|respond", steps[k].text, re.I):
                    j = None
                if j is not None and isinstance(request, M.SelectChain) and re.search(
                        r"last (chain )?link|as the last|above any", steps[k].text, re.I):
                    # "chain it as the LAST link": a later trigger step
                    # offered in this same window goes on first
                    k2 = k + 1
                    while k2 < len(steps):
                        j2 = self._start_step(k2, options, labels) if steps[k2].trigger else None
                        if j2 is not None:
                            self.owed, k, j = k, k2, j2
                            break
                        if not steps[k2].optional:
                            break
                        k2 += 1
                if j is not None:
                    self._chained = labels[j].startswith("Chain")
                    self.i, self.pending = k, list(steps[k].picks)
                    if labels[j].startswith("Pendulum Summon") and steps[k].card:
                        self.pending.insert(0, steps[k].card)  # the monster(s) to summon
                    if steps[k].trigger:
                        got = self._label_names(labels[j])[:1]
                        self.used += got
                        if steps[k].alts or not steps[k].card:
                            self.pending += got  # "using A (GY)": the card itself
                    self.auto += 1
                    return j
                if not steps[k].optional:
                    break
                k += 1
            if isinstance(request, M.SelectIdleCmd):
                # the next real step happens in the End Phase: end the turn
                k = next((k for k in range(nxt, len(steps)) if not steps[k].optional), None)
                if k is not None and re.match(r"\(?\s*(in the )?end phase", steps[k].text, re.I):
                    j = next((j for j, lab in enumerate(labels) if lab == "End turn"), None)
                    if j is not None:
                        self.i = k - 1
                        self.auto += 1
                        return j
            if isinstance(request, M.SelectChain) and self.i >= 0 and re.search(
                    r"\bCL ?\d|chain link|chain (them )?both|in one chain|fire together|chain all",
                    steps[self.i].text, re.I):
                # a step that chains several triggers ("CL1 X ...; CL2 Y"):
                # chain the ones it names that are still pending
                for j, lab in enumerate(labels):
                    got = self._label_names(lab) if lab.startswith("Chain") else []
                    if got and got[0] in self.pending:
                        self.pending.remove(got[0])
                        self.auto += 1
                        self._chained = True
                        return j
            if isinstance(request, M.SelectChain):
                pas = next((j for j, lab in enumerate(labels) if lab.startswith("Pass")), None)
                if pas is not None and not request.forced:
                    # a window the line does not use: keep going, unless
                    # the opponent just activated something (that is a
                    # decision for the pilot)
                    return pas if not getattr(request, "_opp_on_chain", False) else None
            if nxt >= len(steps) or all(t.optional for t in steps[nxt:]):
                self.i = len(steps) - 1
                return None  # line finished: the pilot takes over
            self.broke = f"step {nxt + 1} ({steps[nxt].text}) was not available"
            return None
        if self.i < 0:
            return None
        s = steps[self.i]
        if isinstance(request, (M.SelectCard, M.SelectTribute, M.SelectSum)):
            # the name the step mentions first wins, then the option
            # covering the most pending names
            best, score = None, None
            for j, lab in enumerate(labels):
                got = self._label_names(lab)
                if got and all(got.count(g) <= self.pending.count(g) for g in got):
                    sc = (min(self.pending.index(g) for g in got), -len(got))
                    if score is None or sc < score:
                        best, score = j, sc
            if best is None:
                self.deferred = True  # a choice the step leaves open
                return None
            for g in self._label_names(labels[best]):
                self.pending.remove(g)
            self.auto += 1
            return best
        if isinstance(request, M.SelectUnselectCard):
            for j, lab in enumerate(labels):
                got = self._label_names(lab)
                if lab.startswith("Select:") and got and got[0] in self.pending:
                    self.pending.remove(got[0])
                    self.auto += 1
                    return j
            done = next((j for j, lab in enumerate(labels) if lab.startswith("Done")), None)
            if done is not None:
                self.auto += 1
                return done
            self.deferred = True
            return None
        if isinstance(request, M.SelectPosition):
            want = "Defense" if re.search(r"defen[cs]e", s.text, re.I) else "Attack"
            j = next((j for j, lab in enumerate(labels) if want in lab and "down" not in lab.lower()), 0)
            self.auto += 1
            return j
        if isinstance(request, (M.SelectYesNo, M.SelectEffectYn)
                      if hasattr(M, "SelectEffectYn") else M.SelectYesNo):
            yes = next((j for j, lab in enumerate(labels) if lab.startswith("Yes")), None)
            card = getattr(request, "card", None)
            who = self.db.name(card.code).lower() if card is not None else None
            # an optional trigger asked as yes/no: it may begin the next step
            k = self.i + 1
            while who and k < len(steps):
                if steps[k].card == who or (steps[k].trigger and who in self.trigger_cards(k)):
                    self.i, self.pending = k, list(steps[k].picks)
                    if steps[k].trigger:
                        self.used.append(who)
                        if steps[k].alts or not steps[k].card:
                            self.pending.append(who)
                    break
                if not steps[k].optional:
                    break
                k += 1
            no = next((j for j, lab in enumerate(labels) if lab.startswith("No")), None)
            cur = steps[self.i].text.lower() if self.i >= 0 else ""
            say_no = False
            if who:  # an optional effect: the step may say to decline it
                for m in re.finditer(r"\bdecline\b|do not activate|don't activate", cur):
                    clause = " ".join(re.split(r"(?<=[.;])\s", cur[:m.start()])[-2:])
                    named = _names_in(clause, self.line.names, self.line.aliases)
                    # "decline it" refers to the last card named before it
                    # in the sentence (or to the step's own card)
                    if (named[-1] if named else steps[self.i].card) == who:
                        say_no = True
            else:   # a question ("Pendulum Zone?"): "not place it in the Pendulum Zone"
                q = (self.db.string(request.description) or "").lower().strip(" ?") \
                    if hasattr(self.db, "string") else ""
                at = cur.find(q) if len(q) >= 4 else -1
                say_no = at >= 0 and bool(re.search(r"\b(not|never|instead of|rather than)\b[^.;]{0,30}$", cur[:at]))
            if say_no and no is not None:
                self.auto += 1
                return no
            if yes is not None:
                self.auto += 1
            return yes
        if isinstance(request, M.SelectOption):
            words = set(re.findall(r"[a-z]{4,}", s.text.lower()))
            scored = sorted(range(len(labels)), key=lambda j: -len(
                words & set(re.findall(r"[a-z]{4,}", labels[j].lower()))))
            if scored and len(words & set(re.findall(r"[a-z]{4,}", labels[scored[0]].lower()))) > 0:
                self.auto += 1
                return scored[0]
            self.deferred = True
            return None
        if isinstance(request, M.SelectPlace) and options:
            self.auto += 1
            return 0
        self.deferred = True  # a prompt kind the line does not script
        return None
