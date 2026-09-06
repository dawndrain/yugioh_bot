"""Game-state observation via the OCG query API, and a heuristic eval.

Query wire format (ocgapi.cpp / card::get_infos): OCG_DuelQueryLocation
returns [u32 total_size] then per card either [i16 0] (empty zone slot) or
a TLV run [u16 size][u32 query_flag][payload(size-4)] ... terminated by
[u16 4][u32 QUERY_END]. The host sees everything (opponent hand/deck
included) — fair-play agents must mask accordingly.
"""
import struct
from ctypes import byref, c_uint32, string_at
from dataclasses import dataclass, field

from .ocgcore import (
    LOCATION_DECK, LOCATION_EXTRA, LOCATION_GRAVE, LOCATION_HAND,
    LOCATION_MZONE, LOCATION_REMOVED, LOCATION_SZONE, OCG_QueryInfo,
    POS_FACEUP_ATTACK, POS_FACEUP_DEFENSE, QUERY_ATTACK, QUERY_CODE,
    QUERY_DEFENSE, QUERY_END, QUERY_LEVEL, QUERY_POSITION, TYPE_MONSTER,
)

CARD_QUERY_FLAGS = (QUERY_CODE | QUERY_POSITION | QUERY_LEVEL
                    | QUERY_ATTACK | QUERY_DEFENSE)
POS_FACEUP = POS_FACEUP_ATTACK | POS_FACEUP_DEFENSE

ALL_LOCATIONS = [
    ("mzone", LOCATION_MZONE), ("szone", LOCATION_SZONE),
    ("hand", LOCATION_HAND), ("grave", LOCATION_GRAVE),
    ("removed", LOCATION_REMOVED), ("deck", LOCATION_DECK),
    ("extra", LOCATION_EXTRA),
]


@dataclass
class CardState:
    code: int = 0
    position: int = 0
    level: int = 0
    attack: int = 0
    defense: int = 0

    @property
    def face_up(self):
        return bool(self.position & POS_FACEUP)


@dataclass
class PlayerState:
    lp: int = 8000
    mzone: list = field(default_factory=list)
    szone: list = field(default_factory=list)
    hand: list = field(default_factory=list)
    grave: list = field(default_factory=list)
    removed: list = field(default_factory=list)
    deck: list = field(default_factory=list)
    extra: list = field(default_factory=list)


def _parse_location(buf):
    """Parse an OCG_DuelQueryLocation buffer into CardState list (None for
    empty zone slots)."""
    cards = []
    pos = 4  # skip leading u32 total size
    n = len(buf)
    while pos + 2 <= n:
        (size,) = struct.unpack_from("<h", buf, pos)
        if size == 0:
            cards.append(None)
            pos += 2
            continue
        card = CardState()
        while pos + 2 <= n:
            (size,) = struct.unpack_from("<H", buf, pos)
            pos += 2
            (flag,) = struct.unpack_from("<I", buf, pos)
            payload_off = pos + 4
            pos += size
            if flag == QUERY_END:
                break
            if flag == QUERY_CODE:
                (card.code,) = struct.unpack_from("<I", buf, payload_off)
            elif flag == QUERY_POSITION:
                (card.position,) = struct.unpack_from("<I", buf, payload_off)
            elif flag == QUERY_LEVEL:
                (card.level,) = struct.unpack_from("<I", buf, payload_off)
            elif flag == QUERY_ATTACK:
                (card.attack,) = struct.unpack_from("<i", buf, payload_off)
            elif flag == QUERY_DEFENSE:
                (card.defense,) = struct.unpack_from("<i", buf, payload_off)
        cards.append(card)
    return cards


def query_location(duel, player, location, flags=CARD_QUERY_FLAGS):
    info = OCG_QueryInfo(flags=flags, con=player, loc=location,
                         seq=0, overlay_seq=0)
    length = c_uint32()
    ptr = duel.lib.OCG_DuelQueryLocation(duel._duel, byref(length),
                                         byref(info))
    if not ptr or not length.value:
        return []
    return _parse_location(string_at(ptr, length.value))


def snapshot(duel):
    """Full (omniscient) game state: [PlayerState, PlayerState]."""
    length = c_uint32()
    ptr = duel.lib.OCG_DuelQueryField(duel._duel, byref(length))
    buf = string_at(ptr, length.value)
    players = [PlayerState(), PlayerState()]
    # field buffer: u32 duel_options, then per player: u32 lp,
    # 7 mzone + 8 szone slots (u8 exists [+u8 pos +u32 overlays]),
    # u32 deck/hand/grave/removed/extra/extra_p counts, then chain info.
    pos = 4
    for p in players:
        (p.lp,) = struct.unpack_from("<i", buf, pos)  # LP goes negative on the killing blow
        pos += 4
        for _ in range(15):
            exists = buf[pos]
            pos += 1
            if exists:
                pos += 5
        pos += 24
    for pid, p in enumerate(players):
        for name, loc in ALL_LOCATIONS:
            setattr(p, name, query_location(duel, pid, loc))
    return players


def current_chain(duel):
    """Links currently on the chain: [{'code', 'controller'}] (controller =
    triggering player). Parsed from the tail of OCG_DuelQueryField."""
    length = c_uint32()
    ptr = duel.lib.OCG_DuelQueryField(duel._duel, byref(length))
    if not ptr or not length.value:
        return []
    buf = string_at(ptr, length.value)
    pos = 4
    for _ in range(2):
        pos += 4  # lp
        for _ in range(7 + 8):
            exists = buf[pos]
            pos += 1
            if exists:
                pos += 5
        pos += 24  # deck/hand/grave/removed/extra/extra_p counts
    (n,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    links = []
    for _ in range(n):
        (code,) = struct.unpack_from("<I", buf, pos)
        pos += 14  # code + loc_info
        tc = buf[pos]
        pos += 14  # tc, tl, ts, desc
        links.append({"code": code, "controller": tc})
    return links


# --- heuristic evaluation --------------------------------------------------
# v1: material + LP (tactics-arena style).
# v2: face-down monsters discounted (a set Zaborg is not a 2400 wall — it's
# Nobleman bait with an unspent on-summon effect); card advantage weighted
# above small LP swings so Upstart/Duo/Pot read as the plusses they are;
# set s/t nearly hand-parity so Dustshoot isn't taxed for being set.

TOKEN_CODES = set()  # filled by CoreLib from the card database (TYPE_TOKEN)
NORMAL_SPELL_CODES = set()  # spells with no quick-play/continuous/equip/field/ritual bit
EQUIP_SPELL_CODES = set()   # spells with the equip bit (0x40000)
SET_DEAD_W = 0.3  # v7: a set equip or set normal spell is worth this much of a card (in hand it is 1.0)
TRAP_CODES = set()          # traps (type bit 0x4)
QUICK_SPELL_CODES = set()   # quick-play spells (0x10000)
FLIP_CODES = set()          # flip-effect monsters (0x200000)
SET_LIVE_W = 1.0   # v8: a set trap or quick-play is a whole card: it is where it wants to be
FLIP_SET_BONUS = 0.3  # v8: a face-down flip-effect monster counts its face-up value plus this
ALIAS = {}  # code -> alias (tokens of one card, errata copies): the canonical identity


def _monster_value(card, version=1):
    if card is None:
        return 0.0
    if version >= 8 and card.code in FLIP_CODES and not card.face_up:
        # v8: a set flip-effect monster is worth its face-up value plus a
        # bonus for the pending flip (Dawn: flip monsters should want to be set)
        return 1.0 + max(card.defense, 0) / 3000.0 + FLIP_SET_BONUS
    if version >= 4 and card.code in TOKEN_CODES:
        # v4: a token is worth a quarter of a card (Dawn's rule); real
        # monsters keep the v3 valuation
        return 0.25 * _monster_value(card, 3)
    if version >= 3:
        # the stat the position actually uses: a 0/0 token turned to
        # attack is not a 0-DEF wall and search must be able to see that
        stat = card.attack if (card.position & 0x3) else card.defense
        stat = max(stat, 0)
        if not card.face_up:
            return 1.0 + stat / 6000.0
        return 1.0 + stat / 3000.0
    stat = max(max(card.attack, card.defense), 0)
    if version >= 2 and not card.face_up:
        return 1.0 + stat / 6000.0
    return 1.0 + stat / 3000.0


EXPOSURE_FLOOR = 1800  # v5: what a normal summon brings next turn (goat beaters)


LETHAL_W = 0.5  # v9: the raw-score penalty when next turn's on-board damage reaches my LP


def _threat(mine, theirs, floor=0):
    """Battle damage (LP) the opponent's attack-position monsters could deal
    next turn, uncapped: the sum of their ATK into an empty field, else the
    excess of their best attacker over each of my attack-position monsters.
    `floor`: the opponent is assumed to at least summon an 1800 beater."""
    opp_atk = max((c.attack for c in theirs.mzone if c is not None
                   and (c.position & 0x3)), default=0)
    opp_atk = max(opp_atk, floor)
    if not any(c is not None for c in mine.mzone):
        opp_total = sum(max(c.attack, 0) for c in theirs.mzone
                        if c is not None and (c.position & 0x3))
        return max(opp_total, floor)
    exp = 0
    for c in mine.mzone:
        if c is None or not (c.position & 0x3):
            continue
        exp += max(0, opp_atk - max(c.attack, 0))
    return exp


def _exposure(mine, theirs, floor=0):
    """v3: battle damage the opponent could take from my attack-position
    monsters next turn (their best ATK minus mine), and a direct hit when
    I have no monsters at all. Half-weighted: the opponent may not attack.
    v5 adds `floor`: the opponent is assumed to at least summon a beater,
    so a 0-ATK token flipped to attack against an empty field is seen as
    the 1800-damage liability it is (the flip was value-neutral before)."""
    opp_atk = max((c.attack for c in theirs.mzone if c is not None
                   and (c.position & 0x3)), default=0)
    opp_atk = max(opp_atk, floor)
    if not any(c is not None for c in mine.mzone):
        opp_total = sum(max(c.attack, 0) for c in theirs.mzone
                        if c is not None and (c.position & 0x3))
        opp_total = max(opp_total, floor)
        return min(opp_total, mine.lp) / 8000.0
    exp = 0.0
    for c in mine.mzone:
        if c is None or not (c.position & 0x3):
            continue
        exp += max(0, opp_atk - max(c.attack, 0))
    return min(exp, mine.lp) / 8000.0


EVAL_VERSION = 1


def _szone_value(card, version, szone_w):
    if version >= 7 and not card.face_up and (
            card.code in EQUIP_SPELL_CODES or card.code in NORMAL_SPELL_CODES):
        return SET_DEAD_W
    if version >= 8 and not card.face_up and (
            card.code in TRAP_CODES or card.code in QUICK_SPELL_CODES):
        return SET_LIVE_W
    return szone_w


def heuristic_eval(players, me, version=None):
    """Score in [-1, 1]-ish from player `me`'s perspective."""
    v = EVAL_VERSION if version is None else version
    if v >= 6:
        # v6: a card is worth ~1600 LP (was 800): Duo/Pot/Graceful read as
        # plusses, Ring on a token as the -1 it is
        # v7: a set equip (or set normal spell) counts SET_DEAD_W instead of
        # szone_w: it does nothing face-down and dies to S/T removal, so the
        # search keeps equips in hand (Dawn's rule)
        card_w, szone_w, lp_w = 0.10, 0.7, 0.5
    elif v >= 3:
        card_w, szone_w, lp_w = 0.05, 0.7, 0.5
    else:
        card_w, szone_w, lp_w = (0.05, 0.7, 0.5) if v < 2 else (0.08, 0.9, 0.4)
    score = 0.0
    for pid, p in enumerate(players):
        sign = 1.0 if pid == me else -1.0
        material = sum(_monster_value(c, v) for c in p.mzone if c)
        material += sum(_szone_value(c, v, szone_w) for c in p.szone if c)
        material += 1.0 * len(p.hand)
        score += sign * (material * card_w + (p.lp / 8000.0) * lp_w)
        # deck-out pressure only matters when low
        if len(p.deck) < 8:
            score -= sign * (8 - len(p.deck)) * 0.03
        if v >= 3:
            score -= sign * 0.5 * lp_w * _exposure(
                p, players[1 - pid], EXPOSURE_FLOOR if v >= 5 else 0)
        if v >= 9 and _threat(p, players[1 - pid], EXPOSURE_FLOOR) >= p.lp:
            # v9: lethal on board is a near-loss, not a few hundredths (the
            # exposure term tops out at LP/8000 even when the damage kills)
            score -= sign * LETHAL_W
    return score
