"""Parsing of ocgcore message frames and encoding of responses.

Wire format (from duel::generate_buffer / playerop.cpp, API v11):
the buffer from OCG_DuelGetMessage is a sequence of frames
[u32 length][u8 msg_type][payload...]; everything is little-endian and
packed. loc_info serializes as (u8 controller, u8 location, u32 sequence,
u32 position). When OCG_DuelProcess returns AWAITING, the last frame is a
request; its response goes back through OCG_DuelSetResponse as a typed
little-endian array (ProgressiveBuffer semantics: at<T>(i) = element i of
a T-array).
"""
import random
import struct
from dataclasses import dataclass, field

MSG_RETRY = 1
MSG_HINT = 2
MSG_WIN = 5
MSG_SELECT_BATTLECMD = 10
MSG_SELECT_IDLECMD = 11
MSG_SELECT_EFFECTYN = 12
MSG_SELECT_YESNO = 13
MSG_SELECT_OPTION = 14
MSG_SELECT_CARD = 15
MSG_SELECT_CHAIN = 16
MSG_SELECT_PLACE = 18
MSG_SELECT_POSITION = 19
MSG_SELECT_TRIBUTE = 20
MSG_SORT_CHAIN = 21
MSG_SELECT_COUNTER = 22
MSG_SELECT_SUM = 23
MSG_SELECT_DISFIELD = 24
MSG_SORT_CARD = 25
MSG_SELECT_UNSELECT_CARD = 26
MSG_NEW_TURN = 40
MSG_NEW_PHASE = 41
MSG_ROCK_PAPER_SCISSORS = 132
MSG_ANNOUNCE_RACE = 140
MSG_ANNOUNCE_ATTRIB = 141
MSG_ANNOUNCE_CARD = 142
MSG_ANNOUNCE_NUMBER = 143

REQUEST_MSGS = {
    MSG_SELECT_BATTLECMD, MSG_SELECT_IDLECMD, MSG_SELECT_EFFECTYN,
    MSG_SELECT_YESNO, MSG_SELECT_OPTION, MSG_SELECT_CARD, MSG_SELECT_CHAIN,
    MSG_SELECT_PLACE, MSG_SELECT_POSITION, MSG_SELECT_TRIBUTE,
    MSG_SORT_CHAIN, MSG_SELECT_COUNTER, MSG_SELECT_SUM, MSG_SELECT_DISFIELD,
    MSG_SORT_CARD, MSG_SELECT_UNSELECT_CARD, MSG_ROCK_PAPER_SCISSORS,
    MSG_ANNOUNCE_RACE, MSG_ANNOUNCE_ATTRIB, MSG_ANNOUNCE_CARD,
    MSG_ANNOUNCE_NUMBER,
}


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def _get(self, fmt, size):
        val = struct.unpack_from(fmt, self.data, self.pos)[0]
        self.pos += size
        return val

    def u8(self):
        return self._get("<B", 1)

    def i8(self):
        return self._get("<b", 1)

    def u16(self):
        return self._get("<H", 2)

    def u32(self):
        return self._get("<I", 4)

    def i32(self):
        return self._get("<i", 4)

    def u64(self):
        return self._get("<Q", 8)

    def loc_info(self):
        return (self.u8(), self.u8(), self.u32(), self.u32())


def split_frames(buf):
    """Split the raw OCG_DuelGetMessage buffer into (msg_type, payload)."""
    frames = []
    pos = 0
    n = len(buf)
    while pos + 4 <= n:
        (size,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        frames.append((buf[pos], buf[pos + 1:pos + size]))
        pos += size
    return frames


# ---------------------------------------------------------------------------
# Requests. Each knows the acting player, its option structure, and how to
# encode a response. sample_response() gives uniform-random legal play.
# ---------------------------------------------------------------------------

@dataclass
class CardEntry:
    code: int
    controller: int
    location: int
    sequence: int
    position: int = 0
    description: int = 0
    client_mode: int = 0
    extra: int = 0  # release_param / sum_param / counter count / direct


def _indices_response(indices):
    """Response for parse_response_cards: [i32 type=0][u32 n][u32 idx...]."""
    return struct.pack("<iI", 0, len(indices)) + b"".join(
        struct.pack("<I", i) for i in indices)


@dataclass
class Request:
    msg: int
    player: int

    def sample_response(self, rng: random.Random) -> bytes:
        raise NotImplementedError


@dataclass
class SelectBattleCmd(Request):
    activatable: list
    attackable: list
    to_m2: bool
    to_ep: bool

    def options(self):
        opts = [(0, i) for i in range(len(self.activatable))]
        opts += [(1, i) for i in range(len(self.attackable))]
        if self.to_m2:
            opts.append((2, 0))
        if self.to_ep:
            opts.append((3, 0))
        return opts

    def encode(self, opt):
        t, s = opt
        return struct.pack("<i", t | (s << 16))

    def sample_response(self, rng):
        return self.encode(rng.choice(self.options()))


@dataclass
class SelectIdleCmd(Request):
    summonable: list
    spsummonable: list
    repositionable: list
    msetable: list
    ssetable: list
    activatable: list
    to_bp: bool
    to_ep: bool
    can_shuffle: bool

    def options(self):
        opts = []
        lists = [self.summonable, self.spsummonable, self.repositionable,
                 self.msetable, self.ssetable, self.activatable]
        for t, lst in enumerate(lists):
            opts += [(t, i) for i in range(len(lst))]
        if self.to_bp:
            opts.append((6, 0))
        if self.to_ep:
            opts.append((7, 0))
        return opts

    def encode(self, opt):
        t, s = opt
        return struct.pack("<i", t | (s << 16))

    def sample_response(self, rng):
        return self.encode(rng.choice(self.options()))


@dataclass
class SelectYesNo(Request):
    description: int
    card: CardEntry = None  # set for EFFECTYN

    def encode(self, yes):
        return struct.pack("<i", 1 if yes else 0)

    def sample_response(self, rng):
        return self.encode(rng.random() < 0.5)


@dataclass
class SelectOption(Request):
    options_desc: list

    def encode(self, idx):
        return struct.pack("<i", idx)

    def sample_response(self, rng):
        return self.encode(rng.randrange(len(self.options_desc)))


@dataclass
class SelectCard(Request):
    cancelable: bool
    min: int
    max: int
    cards: list

    def encode(self, indices):
        return _indices_response(indices)

    def encode_cancel(self):
        return struct.pack("<i", -1)

    def sample_response(self, rng):
        # never cancel: whether an effect is worth using is decided at
        # activation time, not after seeing the target prompt (cancel
        # candidates also enable deterministic activate/cancel loops)
        lo = min(self.min, len(self.cards))
        hi = min(self.max, len(self.cards))
        k = max(rng.randint(lo, hi) if hi >= lo else lo, 1)
        k = min(k, len(self.cards))
        return self.encode(rng.sample(range(len(self.cards)), k))


@dataclass
class SelectChain(Request):
    spe_count: int
    forced: bool
    hint_timing: tuple
    chains: list

    def encode(self, idx):
        """idx None = decline to chain."""
        return struct.pack("<i", -1 if idx is None else idx)

    def sample_response(self, rng):
        if self.forced:
            return self.encode(rng.randrange(len(self.chains)))
        # Bias toward declining, like a human passing priority most of the
        # time; uniform over [decline + each chain] otherwise loops abound.
        opts = [None] + list(range(len(self.chains)))
        return self.encode(rng.choice(opts))


@dataclass
class SelectPlace(Request):
    count: int
    flag: int  # bit SET means zone NOT available (player-relative halves)
    disfield: bool = False

    def free_places(self):
        """(player, location, sequence) triplets currently selectable.

        Low 16 bits of flag are the requesting player's zones, high 16 the
        opponent's: bits 0-6 mzone, 8-12 szone, 13 field, 14-15 pzone.
        """
        places = []
        from .ocgcore import LOCATION_MZONE, LOCATION_SZONE
        # a zone to lock (Kashtira Shangri-Ira): the opponent's come first,
        # so default picks never lock one's own zone
        for side in ((1, 0) if self.disfield else (0, 1)):
            player = self.player if side == 0 else 1 - self.player
            base = side * 16
            for seq in range(7):
                if not (self.flag >> (base + seq)) & 1:
                    places.append((player, LOCATION_MZONE, seq))
            for seq in range(8):
                if not (self.flag >> (base + 8 + seq)) & 1:
                    places.append((player, LOCATION_SZONE, seq))
        return places

    def encode(self, places):
        return b"".join(struct.pack("<BBB", p, l, s) for p, l, s in places)

    def sample_response(self, rng):
        places = self.free_places()
        return self.encode(rng.sample(places, min(self.count, len(places))))


@dataclass
class SelectPosition(Request):
    code: int
    positions: int

    def encode(self, pos):
        return struct.pack("<i", pos)

    def sample_response(self, rng):
        opts = [p for p in (1, 2, 4, 8) if self.positions & p]
        return self.encode(rng.choice(opts))


@dataclass
class SelectTribute(Request):
    cancelable: bool
    min: int
    max: int
    cards: list  # extra = release_param

    def encode(self, indices):
        return _indices_response(indices)

    def sample_response(self, rng):
        idxs = list(range(len(self.cards)))
        rng.shuffle(idxs)
        chosen, total = [], 0
        for i in idxs:
            if total >= self.min or len(chosen) >= self.max:
                break
            chosen.append(i)
            total += self.cards[i].extra
        return self.encode(chosen)


@dataclass
class SortCard(Request):
    cards: list
    is_chain: bool = False

    def encode(self, order=None):
        if order is None:
            return struct.pack("<b", -1)
        return b"".join(struct.pack("<b", v) for v in order)

    def sample_response(self, rng):
        return self.encode(None)


@dataclass
class SelectCounter(Request):
    counter_type: int
    count: int
    cards: list  # extra = counters available on that card

    def encode(self, per_card):
        return b"".join(struct.pack("<h", c) for c in per_card)

    def sample_response(self, rng):
        need = self.count
        out = []
        for i, c in enumerate(self.cards):
            remaining_capacity = sum(x.extra for x in self.cards[i + 1:])
            lo = max(0, need - remaining_capacity)
            hi = min(c.extra, need)
            take = rng.randint(lo, hi)
            out.append(take)
            need -= take
        return self.encode(out)


@dataclass
class SelectSum(Request):
    overshoot: bool  # True: reach at least acc (min-overshoot rule)
    acc: int
    min: int
    max: int
    must_cards: list  # extra = sum_param
    cards: list

    def _values(self, entry):
        o1 = entry.extra & 0xFFFF
        o2 = entry.extra >> 16
        return (o1, o2) if o2 else (o1,)

    def solutions(self, limit=None):
        """Index subsets of self.cards satisfying the engine's check."""
        base_vals = [self._values(c) for c in self.must_cards]
        vals = [self._values(c) for c in self.cards]
        n = len(vals)
        results = []

        def exact_ok(chosen):
            opts = base_vals + [vals[i] for i in chosen]

            def dfs(i, acc):
                if acc == 0:
                    return all(0 in o for o in opts[i:]) if False else i == len(opts)
                if i == len(opts):
                    return False
                return any(v <= acc and dfs(i + 1, acc - v) if v != acc or i != len(opts) - 1 else True
                           for v in opts[i])

            # mirror select_sum_check1: last element must land exactly
            def check(i, acc):
                if acc == 0 or i == len(opts):
                    return False
                if i == len(opts) - 1:
                    return acc in opts[i]
                return any(acc > v and check(i + 1, acc - v)
                           for v in opts[i])

            return check(0, self.acc) if opts else False

        def overshoot_ok(chosen):
            opts = base_vals + [vals[i] for i in chosen]
            if not opts:
                return False
            mins = [min(o) for o in opts]
            maxs = [max(o) for o in opts]
            return (sum(maxs) >= self.acc
                    and sum(mins) - min(mins) < self.acc)

        ok = overshoot_ok if self.overshoot else exact_ok
        lo = 0 if self.overshoot else self.min
        hi = n if self.overshoot else min(self.max, n)
        from itertools import combinations
        for k in range(max(lo, 0), hi + 1):
            for combo in combinations(range(n), k):
                if ok(list(combo)):
                    results.append(list(combo))
                    if limit and len(results) >= limit:
                        return results
        return results

    def encode(self, indices):
        return _indices_response(indices)

    def sample_response(self, rng):
        sols = self.solutions(limit=64)
        if not sols:
            raise RuntimeError(f"SelectSum: no solution found: {self}")
        return self.encode(rng.choice(sols))


@dataclass
class SelectUnselectCard(Request):
    finishable: bool
    cancelable: bool
    min: int
    max: int
    selectable: list
    unselectable: list

    def encode(self, idx):
        """idx None = finish/cancel; else index into selectable+unselectable."""
        if idx is None:
            return struct.pack("<i", -1)
        return struct.pack("<ii", 1, idx)

    def sample_response(self, rng):
        # "finish" (done selecting) is a real action; bare "cancel" is not.
        # Unselecting is never offered: whatever you would unselect could
        # simply not have been selected, and offering it lets the search
        # toggle a card on and off forever (seen with BLS's summon cost).
        opts = list(range(len(self.selectable)))
        if self.finishable:
            opts.append(None)
        if not opts:  # nothing selectable and not finishable: must unselect
            opts = list(range(len(self.selectable) + len(self.unselectable)))
        return self.encode(rng.choice(opts))


@dataclass
class AnnounceBits(Request):
    count: int
    available: int
    wide: bool  # True: u64 response (race), False: u32 (attribute)

    def encode(self, bits):
        return struct.pack("<Q" if self.wide else "<I", bits)

    def sample_response(self, rng):
        avail = [b for b in range(64) if (self.available >> b) & 1]
        chosen = rng.sample(avail, self.count)
        bits = 0
        for b in chosen:
            bits |= 1 << b
        return self.encode(bits)


@dataclass
class AnnounceCard(Request):
    opcodes: list

    def encode(self, code):
        return struct.pack("<i", code)

    def declarable(self, row):
        """Whether the engine accepts this card (a CardDatabase row) as the
        declared name: card.cpp is_declarable, a stack machine over the
        opcodes the effect supplied."""
        B = 0x4000000000000000
        st, alias, token = [], False, False
        binops = {0x000: lambda a, b: a + b, 0x001: lambda a, b: a - b,
                  0x002: lambda a, b: a * b, 0x003: lambda a, b: a // b if b else 0,
                  0x004: lambda a, b: int(bool(a) and bool(b)),
                  0x005: lambda a, b: int(bool(a) or bool(b)),
                  0x008: lambda a, b: a & b, 0x009: lambda a, b: a | b,
                  0x011: lambda a, b: a ^ b, 0x012: lambda a, b: a << b,
                  0x013: lambda a, b: a >> b}
        unops = {0x006: lambda a: -a, 0x007: lambda a: int(not a),
                 0x010: lambda a: ~a,
                 0x100: lambda a: int(row["id"] == (a & 0xFFFFFFFF)),
                 0x102: lambda a: row["type"] & a,
                 0x103: lambda a: row["race"] & a,
                 0x104: lambda a: row["attribute"] & a}
        gets = {0x105: "id", 0x107: "type", 0x108: "race", 0x109: "attribute"}
        for op in self.opcodes:
            k = (op >> 32) & 0xFFF if op & B and not op & 0xFFFFFFFF else None
            if k in binops and len(st) >= 2:
                b, a = st.pop(), st.pop()
                st.append(binops[k](a, b))
            elif k in unops and st:
                st.append(unops[k](st.pop()))
            elif k in gets:
                st.append(row[gets[k]])
            elif k == 0x101 and st:  # ISSETCARD
                sc, want = row["setcode"] & 0xFFFFFFFFFFFFFFFF, st.pop()
                hit = False
                while sc:
                    c = sc & 0xFFFF
                    if c and (c & 0xFFF) == (want & 0xFFF) and \
                            (c & 0xF000 & want) == (want & 0xF000):
                        hit = True
                    sc >>= 16
                st.append(int(hit))
            elif k == 0x014:
                alias = True
            elif k == 0x015:
                token = True
            elif k is None:
                st.append(op)
        if self.opcodes and (len(st) != 1 or st[0] == 0):
            return False
        return (alias or not row["alias"]) and \
            (token or (row["type"] & 0x4001) != 0x4001)

    def sample_response(self, rng):
        raise NotImplementedError(
            "AnnounceCard needs a card-db-aware agent (ClaudeAgent has one)")


@dataclass
class AnnounceNumber(Request):
    options_values: list

    def encode(self, idx):
        return struct.pack("<i", idx)

    def sample_response(self, rng):
        return self.encode(rng.randrange(len(self.options_values)))


@dataclass
class RockPaperScissors(Request):
    def encode(self, hand):
        return struct.pack("<i", hand)  # 1 rock? 2 paper 3 scissors

    def sample_response(self, rng):
        return self.encode(rng.randint(1, 3))


# ---------------------------------------------------------------------------
# Frame parsing
# ---------------------------------------------------------------------------

def _read_list(r, seq_width, desc=False, extra=None):
    out = []
    n = r.u32()
    for _ in range(n):
        code = r.u32()
        con = r.u8()
        loc = r.u8()
        seq = r.u32() if seq_width == 4 else r.u8()
        e = CardEntry(code, con, loc, seq)
        if desc:
            e.description = r.u64()
            e.client_mode = r.u8()
        if extra == "u8":
            e.extra = r.u8()
        elif extra == "u16":
            e.extra = r.u16()
        out.append(e)
    return out


def _read_loc_list(r, extra_u32=False):
    out = []
    n = r.u32()
    for _ in range(n):
        code = r.u32()
        con, loc, seq, pos = r.loc_info()
        e = CardEntry(code, con, loc, seq, pos)
        if extra_u32:
            e.extra = r.u32()
        out.append(e)
    return out


def parse_request(msg, payload):
    r = Reader(payload)
    if msg == MSG_SELECT_BATTLECMD:
        player = r.u8()
        act = _read_list(r, 4, desc=True)
        atk = _read_list(r, 1, extra="u8")
        return SelectBattleCmd(msg, player, act, atk,
                               bool(r.u8()), bool(r.u8()))
    if msg == MSG_SELECT_IDLECMD:
        player = r.u8()
        summon = _read_list(r, 4)
        sp = _read_list(r, 4)
        repos = _read_list(r, 1)
        mset = _read_list(r, 4)
        sset = _read_list(r, 4)
        act = _read_list(r, 4, desc=True)
        return SelectIdleCmd(msg, player, summon, sp, repos, mset, sset, act,
                             bool(r.u8()), bool(r.u8()), bool(r.u8()))
    if msg == MSG_SELECT_EFFECTYN:
        player = r.u8()
        code = r.u32()
        con, loc, seq, pos = r.loc_info()
        desc = r.u64()
        return SelectYesNo(msg, player, desc,
                           CardEntry(code, con, loc, seq, pos))
    if msg == MSG_SELECT_YESNO:
        player = r.u8()
        return SelectYesNo(msg, player, r.u64())
    if msg == MSG_SELECT_OPTION:
        player = r.u8()
        n = r.u8()
        return SelectOption(msg, player, [r.u64() for _ in range(n)])
    if msg == MSG_SELECT_CARD:
        player = r.u8()
        cancelable = bool(r.u8())
        mn, mx = r.u32(), r.u32()
        return SelectCard(msg, player, cancelable, mn, mx, _read_loc_list(r))
    if msg == MSG_SELECT_CHAIN:
        player = r.u8()
        spe = r.u8()
        forced = bool(r.u8())
        hints = (r.u32(), r.u32())
        chains = []
        n = r.u32()
        for _ in range(n):
            code = r.u32()
            con, loc, seq, pos = r.loc_info()
            e = CardEntry(code, con, loc, seq, pos, r.u64(), r.u8())
            chains.append(e)
        return SelectChain(msg, player, spe, forced, hints, chains)
    if msg in (MSG_SELECT_PLACE, MSG_SELECT_DISFIELD):
        player = r.u8()
        count = r.u8()
        return SelectPlace(msg, player, count, r.u32(),
                           disfield=(msg == MSG_SELECT_DISFIELD))
    if msg == MSG_SELECT_POSITION:
        player = r.u8()
        return SelectPosition(msg, player, r.u32(), r.u8())
    if msg == MSG_SELECT_TRIBUTE:
        player = r.u8()
        cancelable = bool(r.u8())
        mn, mx = r.u32(), r.u32()
        return SelectTribute(msg, player, cancelable, mn, mx,
                             _read_list(r, 4, extra="u8"))
    if msg in (MSG_SORT_CARD, MSG_SORT_CHAIN):
        player = r.u8()
        cards = []
        n = r.u32()
        for _ in range(n):
            code = r.u32()
            con = r.u8()
            loc = r.u32()
            seq = r.u32()
            cards.append(CardEntry(code, con, loc, seq))
        return SortCard(msg, player, cards, is_chain=(msg == MSG_SORT_CHAIN))
    if msg == MSG_SELECT_COUNTER:
        player = r.u8()
        ctype = r.u16()
        count = r.u16()
        return SelectCounter(msg, player, ctype, count,
                             _read_list(r, 1, extra="u16"))
    if msg == MSG_SELECT_SUM:
        player = r.u8()
        overshoot = bool(r.u8())
        acc = r.u32()
        mn, mx = r.u32(), r.u32()
        must = _read_loc_list(r, extra_u32=True)
        cards = _read_loc_list(r, extra_u32=True)
        return SelectSum(msg, player, overshoot, acc, mn, mx, must, cards)
    if msg == MSG_SELECT_UNSELECT_CARD:
        player = r.u8()
        finishable = bool(r.u8())
        cancelable = bool(r.u8())
        mn, mx = r.u32(), r.u32()
        sel = _read_loc_list(r)
        unsel = _read_loc_list(r)
        return SelectUnselectCard(msg, player, finishable, cancelable,
                                  mn, mx, sel, unsel)
    if msg == MSG_ANNOUNCE_RACE:
        player = r.u8()
        count = r.u8()
        return AnnounceBits(msg, player, count, r.u64(), wide=True)
    if msg == MSG_ANNOUNCE_ATTRIB:
        player = r.u8()
        count = r.u8()
        return AnnounceBits(msg, player, count, r.u32(), wide=False)
    if msg == MSG_ANNOUNCE_CARD:
        player = r.u8()
        n = r.u8()
        return AnnounceCard(msg, player, [r.u64() for _ in range(n)])
    if msg == MSG_ANNOUNCE_NUMBER:
        player = r.u8()
        n = r.u8()
        return AnnounceNumber(msg, player, [r.u64() for _ in range(n)])
    if msg == MSG_ROCK_PAPER_SCISSORS:
        return RockPaperScissors(msg, r.u8())
    raise ValueError(f"unhandled request msg {msg}")


MSG_MOVE = 50
MSG_POS_CHANGE = 53
MSG_SET = 54
MSG_SUMMONING = 60
MSG_SPSUMMONING = 62
MSG_FLIPSUMMONING = 64
MSG_SUMMONED, MSG_SPSUMMONED, MSG_FLIPSUMMONED = 61, 63, 65
MSG_CHAIN_END = 74
MSG_CHAINING = 70
MSG_CHAIN_SOLVED = 73
MSG_DRAW = 90
MSG_DAMAGE = 91
MSG_RECOVER = 92
MSG_LPUPDATE = 94
MSG_ATTACK = 110
MSG_BATTLE = 111


def parse_info(msg, payload):
    """Light parsing of informational frames we care about."""
    r = Reader(payload)
    if msg == MSG_NEW_TURN:
        return {"msg": "new_turn", "player": r.u8()}
    if msg == MSG_NEW_PHASE:
        return {"msg": "new_phase", "phase": r.u16()}
    if msg == MSG_WIN:
        return {"msg": "win", "player": r.u8(), "reason": r.u8()}
    if msg == MSG_HINT:
        return {"msg": "hint", "hint": r.u8(), "player": r.u8(),
                "data": r.u64()}
    if msg == MSG_RETRY:
        return {"msg": "retry"}
    if msg == MSG_MOVE:
        return {"msg": "move", "code": r.u32(), "from": r.loc_info(),
                "to": r.loc_info(), "reason": r.u32()}
    if msg == MSG_POS_CHANGE:
        return {"msg": "pos_change", "code": r.u32(), "controller": r.u8(),
                "location": r.u8(), "sequence": r.u8(),
                "prev_pos": r.u8(), "cur_pos": r.u8()}
    if msg in (MSG_SET, MSG_SUMMONING, MSG_SPSUMMONING, MSG_FLIPSUMMONING):
        kind = {MSG_SET: "set", MSG_SUMMONING: "summoning",
                MSG_SPSUMMONING: "spsummoning",
                MSG_FLIPSUMMONING: "flipsummoning"}[msg]
        return {"msg": kind, "code": r.u32(), "loc": r.loc_info()}
    if msg == MSG_CHAINING:
        return {"msg": "chaining", "code": r.u32(), "loc": r.loc_info(),
                "tc": r.u8(), "tl": r.u8(), "ts": r.u32(),
                "desc": r.u64(), "chain_size": r.u32()}
    if msg == MSG_DRAW:
        player = r.u8()
        count = r.u32()
        cards = [(r.u32(), r.u32())[0] for _ in range(count)]
        return {"msg": "draw", "player": player, "cards": cards}
    if msg in (MSG_DAMAGE, MSG_RECOVER, MSG_LPUPDATE):
        kind = {MSG_DAMAGE: "damage", MSG_RECOVER: "recover",
                MSG_LPUPDATE: "lp_update"}[msg]
        return {"msg": kind, "player": r.u8(), "amount": r.u32()}
    if msg == MSG_ATTACK:
        return {"msg": "attack", "attacker": r.loc_info(),
                "target": r.loc_info()}
    return {"msg": msg, "raw": bytes(payload)}
