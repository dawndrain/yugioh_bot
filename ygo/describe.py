"""Human-readable labels for candidate responses (for the play UI)."""
import struct

from . import messages as M

POS_NAMES = {1: "Attack", 2: "Face-down Attack", 4: "Defense",
             8: "Set (face-down defense)"}

# HINT_SELECTMSG string ids the core sends before a selection prompt
SELECT_HINTS = {500: "to tribute", 501: "to discard", 502: "to destroy",
                503: "to banish", 504: "to send to the graveyard",
                505: "to return", 506: "to add to hand",
                507: "to return to the deck", 508: "to summon",
                509: "to special summon", 510: "to set",
                514: "to turn face-up", 515: "to turn face-down",
                516: "to attack", 518: "as target", 525: "to tribute",
                528: "to attack", 529: "to equip"}
LOC_NAMES = {0x1: "deck", 0x2: "hand", 0x4: "monster zone", 0x8: "S/T zone",
             0x10: "graveyard", 0x20: "banished", 0x40: "extra deck"}


ATTRIBUTES = {1: "EARTH", 2: "WATER", 4: "FIRE", 8: "WIND", 0x10: "LIGHT",
              0x20: "DARK", 0x40: "DIVINE"}
RACES = {1: "Warrior", 2: "Spellcaster", 4: "Fairy", 8: "Fiend",
         0x10: "Zombie", 0x20: "Machine", 0x40: "Aqua", 0x80: "Pyro",
         0x100: "Rock", 0x200: "Winged Beast", 0x400: "Plant",
         0x800: "Insect", 0x1000: "Thunder", 0x2000: "Dragon",
         0x4000: "Beast", 0x8000: "Beast-Warrior", 0x10000: "Dinosaur",
         0x20000: "Fish", 0x40000: "Sea Serpent", 0x80000: "Reptile",
         0x100000: "Psychic", 0x200000: "Divine-Beast"}


def card_label(entry, me, db, revealed=()):
    """'Creature Swap (opp, set S/T zone)': name plus whose and where."""
    who = "your" if entry.controller == me else "opp"
    loc = LOC_NAMES.get(entry.location & 0x7F, "?")
    if entry.location & 0x4 and entry.sequence >= 5:
        loc = f"Extra Monster Zone {entry.sequence - 4}"
    elif entry.location & 0xC:  # field zones: number them so twins differ
        loc += f" {entry.sequence + 1}"
    fd = "set " if entry.position & 0xA and entry.location & 0xC else ""
    # the core names every selectable card, the opponent's hidden ones
    # too; a player choosing a target must not learn what a set card or a
    # card in the opponent's hand or deck is from the option list
    shown = (entry.controller, entry.location, entry.sequence, entry.code) in revealed
    if entry.controller != me and (fd or entry.location & 0x3) and not shown:
        what = "face-down card" if fd else "card"
        return f"{what} ({who}, {fd}{loc})"
    return f"{db.name(entry.code)} ({who}, {fd}{loc})"


def _i32(b):
    return struct.unpack_from("<i", b, 0)[0]


def _eff(db, desc):
    """' — <effect string>' when the core's description id names a
    per-card string we have, else ''."""
    s = db.string(desc) if hasattr(db, "string") else None
    return f" — {s}" if s else ""


def mandatory_entry(request, e):
    """In a forced chain window (the engine allows no pass), the entries
    that are the pending mandatory trigger: Snatch Steal or Nightmare Wheel
    at Standby, Tsukuyomi's or Swords' End Phase effect. The message does
    not flag them; they are the effects of face-up cards, while the optional
    extras offered with them are activations from the hand or of Set cards."""
    return bool(request.forced) and e.location != 0x2 and not e.position & 0xA


def describe(request, resp, db):
    name = lambda c: db.name(c)
    if isinstance(request, M.SelectIdleCmd):
        v = _i32(resp)
        t, s = v & 0xFFFF, v >> 16
        lists = [request.summonable, request.spsummonable,
                 request.repositionable, request.msetable,
                 request.ssetable, request.activatable]
        verbs = ["Summon", "Special Summon", "Reposition", "Set monster",
                 "Set spell/trap", "Activate"]
        if t < 6:
            e = lists[t][s]
            if t == 1 and e.location == 0x08:
                # the core offers the Pendulum Summon through a scale card
                return "Pendulum Summon (from your hand and Extra Deck)"
            eff = _eff(db, e.description) if t == 5 else ""
            return f"{verbs[t]}: {name(e.code)}{eff}"
        return {6: "Enter Battle Phase", 7: "End turn",
                8: "Shuffle hand"}.get(t, "?")
    if isinstance(request, M.SelectBattleCmd):
        v = _i32(resp)
        t, s = v & 0xFFFF, v >> 16
        if t == 0:
            e = request.activatable[s]
            return f"Activate: {name(e.code)}{_eff(db, e.description)}"
        if t == 1:
            e = request.attackable[s]
            direct = " (direct)" if e.extra else ""
            return f"Attack with {name(e.code)}{direct}"
        return {2: "Main Phase 2", 3: "End turn"}.get(t, "?")
    if isinstance(request, M.SelectChain):
        v = _i32(resp)
        if v < 0:
            return "Pass (no chain)"
        e = request.chains[v]
        if mandatory_entry(request, e):
            alone = sum(mandatory_entry(request, c) for c in request.chains) == 1
            return (f"Resolve: {name(e.code)}{_eff(db, e.description)} (mandatory"
                    + ("; choose this to chain nothing else)" if alone and
                       len(request.chains) > 1 else ")"))
        return f"Chain: {name(e.code)}{_eff(db, e.description)}"
    if isinstance(request, M.SelectYesNo):
        v = _i32(resp)
        what = f" ({name(request.card.code)})" if request.card else ""
        return ("Yes" if v else "No") + what
    if isinstance(request, (M.SelectCard, M.SelectTribute, M.SelectSum)):
        if _i32(resp) == -1:
            return "Cancel"
        n = struct.unpack_from("<I", resp, 4)[0]
        idxs = [struct.unpack_from("<I", resp, 8 + 4 * k)[0]
                for k in range(n)]
        src = request.cards
        return "Select: " + ", ".join(
            card_label(src[i], request.player, db, getattr(request, "revealed", ())) for i in idxs
            if i < len(src))
    if isinstance(request, M.SelectUnselectCard):
        if len(resp) == 4:
            return "Done / Cancel"
        i = struct.unpack_from("<i", resp, 4)[0]
        allc = request.selectable + request.unselectable
        if i >= len(allc):
            return "?"
        verb = "Select" if i < len(request.selectable) else "Unselect"
        return f"{verb}: {card_label(allc[i], request.player, db, getattr(request, 'revealed', ()))}"
    if isinstance(request, M.SelectPosition):
        return f"{POS_NAMES.get(_i32(resp), '?')} Position"
    if isinstance(request, M.SelectPlace):
        if len(resp) >= 3:
            loc = "monster zone" if resp[1] == 4 else "spell/trap zone"
            side = "your" if resp[0] == request.player else "opponent's"
            verb = "Lock (make unusable)" if request.disfield else "Place in"
            if resp[1] == 4 and resp[2] >= 5:
                return f"{verb} {side} Extra Monster Zone {resp[2] - 4}"
            return f"{verb} {side} {loc} {resp[2] + 1}"
        return "Place"
    if isinstance(request, M.SelectOption):
        i = _i32(resp)
        s = db.string(request.options_desc[i]) if hasattr(db, "string") \
            and i < len(request.options_desc) else None
        return f"Option {i + 1}" + (f": {s}" if s else "")
    if isinstance(request, M.AnnounceCard):
        return f"Declare: {name(_i32(resp))}"
    if isinstance(request, M.AnnounceNumber):
        i = _i32(resp)
        return f"Declare: {request.options_values[i]}" \
            if i < len(request.options_values) else "?"
    if isinstance(request, M.AnnounceBits):
        bits = struct.unpack_from("<Q" if request.wide else "<I", resp)[0]
        table = RACES if request.wide else ATTRIBUTES
        return "Declare: " + ", ".join(
            n for b, n in table.items() if bits & b) or "?"
    if isinstance(request, M.SortCard):
        return "Keep current order"
    if isinstance(request, M.RockPaperScissors):
        return {1: "Scissors", 2: "Rock", 3: "Paper"}.get(_i32(resp), "?")
    return resp.hex()


def prompt_title(request, db, hint=0):
    """hint: the HINT_SELECTMSG id seen before this prompt (Duel tracks it
    as last_select_hint); it says what the selection is for."""
    if isinstance(request, M.SelectIdleCmd):
        return "Main Phase — choose an action"
    if isinstance(request, M.SelectBattleCmd):
        return "Battle Phase — choose an action"
    if isinstance(request, M.SelectChain):
        if request.forced:
            return ("Chain window — a mandatory effect must go on the chain "
                    "(there is no pass)")
        return "Chain window — respond?"
    if isinstance(request, (M.SelectCard, M.SelectTribute)):
        lo, hi = request.min, request.max
        why = SELECT_HINTS.get(hint, "")
        return f"Select cards ({lo}–{hi}){' ' + why if why else ''}"
    if isinstance(request, M.SelectUnselectCard):
        why = SELECT_HINTS.get(hint, "")
        # asked once per card (a Pendulum Summon's monsters, say), so the
        # engine's min/max read like a one-card limit; say how it works
        return ("Select cards one at a time: pick one now; you will be asked "
                "again for the next" + (", or finish" if request.finishable
                                       else "")
                + (f" ({why})" if why else ""))
    if isinstance(request, M.SelectSum):
        return f"Select cards summing to {request.acc}"
    if isinstance(request, M.SelectPosition):
        return f"Choose position for {db.name(request.code)}"
    if isinstance(request, M.SelectYesNo):
        s = db.string(request.description) if hasattr(db, "string") else None
        if s:
            return s
        if request.card:
            return f"Use the effect of {db.name(request.card.code)}?"
        return "Use effect?"
    if isinstance(request, M.AnnounceCard):
        return "Declare a card name"
    if isinstance(request, M.AnnounceNumber):
        return "Declare a number"
    if isinstance(request, M.AnnounceBits):
        return ("Declare a monster Type" if request.wide
                else "Declare an Attribute")
    if isinstance(request, M.SelectPlace):
        return "Choose a zone"
    if isinstance(request, M.RockPaperScissors):
        return "Rock, paper, scissors"
    return type(request).__name__


def option_card(request, resp):
    """The card a candidate response is mainly about (for a thumbnail
    next to the option), or 0."""
    try:
        if isinstance(request, M.SelectIdleCmd):
            v = _i32(resp)
            t, s = v & 0xFFFF, v >> 16
            lists = [request.summonable, request.spsummonable,
                     request.repositionable, request.msetable,
                     request.ssetable, request.activatable]
            return lists[t][s].code if t < 6 else 0
        if isinstance(request, M.SelectBattleCmd):
            v = _i32(resp)
            t, s = v & 0xFFFF, v >> 16
            if t == 0:
                return request.activatable[s].code
            if t == 1:
                return request.attackable[s].code
            return 0
        if isinstance(request, M.SelectChain):
            v = _i32(resp)
            return request.chains[v].code if v >= 0 else 0
        if isinstance(request, M.SelectYesNo):
            return request.card.code if request.card else 0
        if isinstance(request, (M.SelectCard, M.SelectTribute, M.SelectSum)):
            if _i32(resp) == -1:
                return 0
            n = struct.unpack_from("<I", resp, 4)[0]
            if n:
                i = struct.unpack_from("<I", resp, 8)[0]
                return request.cards[i].code if i < len(request.cards) else 0
            return 0
        if isinstance(request, M.SelectUnselectCard):
            if len(resp) == 4:
                return 0
            i = struct.unpack_from("<i", resp, 4)[0]
            allc = request.selectable + request.unselectable
            return allc[i].code if i < len(allc) else 0
        if isinstance(request, M.SelectPosition):
            return request.code
    except Exception:
        pass
    return 0
