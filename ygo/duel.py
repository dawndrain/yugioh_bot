"""High-level duel loop: create a goat-rules duel, run agents against it."""
import random
import struct

from ctypes import byref, c_uint32, c_void_p, string_at

from . import messages
from .ocgcore import (
    CoreLib, DUEL_MODE_GOAT, DUEL_STATUS_AWAITING, DUEL_STATUS_CONTINUE,
    DUEL_STATUS_END, LOCATION_DECK, LOCATION_EXTRA, OCG_NewCardInfo,
    POS_FACEDOWN_DEFENSE, DUEL_CREATION_SUCCESS,
)

BASE_SCRIPTS = ["constant.lua", "utility.lua"]


class DuelError(RuntimeError):
    pass


class Duel:
    """One duel. decks are (main_ids, extra_ids) per player."""

    def __init__(self, core: CoreLib, deck0, deck1, seed=None,
                 flags=DUEL_MODE_GOAT, lp=8000, _seed4=None):
        self.core = core
        self.lib = core.lib
        self._flags = flags
        self._lp = lp
        if _seed4 is not None:
            # fork path: decks arrive already shuffled; replay must see the
            # exact same registration order
            self.seed = list(_seed4)
        else:
            rng = random.Random(seed)
            self.seed = [rng.getrandbits(64) or 1 for _ in range(4)]
            # ocgcore does NOT shuffle at startup: the host must randomize
            # deck order before OCG_DuelNewCard, or every duel plays out
            # the same draw script (found by Dawn watching replays)
            shuffled = []
            for main, extra in (deck0, deck1):
                main = list(main)
                rng.shuffle(main)
                shuffled.append((main, list(extra)))
            deck0, deck1 = shuffled
        self._decks = (deck0, deck1)
        opts = core.make_options(self.seed, flags, lp=lp)
        self._duel = c_void_p()
        status = self.lib.OCG_CreateDuel(byref(self._duel), byref(opts))
        if status != DUEL_CREATION_SUCCESS:
            raise DuelError(f"OCG_CreateDuel failed: {status}")
        self._opts = opts  # keep alive (callbacks referenced)
        for name in BASE_SCRIPTS:
            content = core.scripts.read(name)
            if not self.lib.OCG_LoadScript(self._duel, content,
                                           len(content), name.encode()):
                raise DuelError(f"failed to load {name}")
        for team, (main, extra) in enumerate([deck0, deck1]):
            for code in main:
                self._new_card(team, code, LOCATION_DECK)
            for code in extra:
                self._new_card(team, code, LOCATION_EXTRA)
        self.lib.OCG_StartDuel(self._duel)
        self.events = []
        self.responses = []  # full response log (replay/restore key)
        self.winner = None
        self.win_reason = None
        self.turn = 0
        self.finished = False

    def _new_card(self, team, code, loc):
        info = OCG_NewCardInfo(team=team, duelist=0, code=code, con=team,
                               loc=loc, seq=0, pos=POS_FACEDOWN_DEFENSE)
        self.lib.OCG_DuelNewCard(self._duel, byref(info))

    def _drain_messages(self):
        length = c_uint32()
        ptr = self.lib.OCG_DuelGetMessage(self._duel, byref(length))
        buf = string_at(ptr, length.value) if length.value else b""
        return messages.split_frames(buf)

    record_events = True  # forks disable this for cheap replay
    phase = 0
    turn_player = 0
    last_select_hint = 0  # HINT_SELECTMSG string id before a selection

    # player whose Normal/Flip/inherent Special Summon is pending (between
    # MSG_*SUMMONING and MSG_*SUMMONED): the window the core opens then is
    # the one for negating the summon (Solemn Judgment, Horn of Heaven)
    summoning = None
    _SUMMON_START = (messages.MSG_SUMMONING, messages.MSG_SPSUMMONING,
                     messages.MSG_FLIPSUMMONING)
    _SUMMON_DONE = (messages.MSG_SUMMONED, messages.MSG_SPSUMMONED,
                    messages.MSG_FLIPSUMMONED, messages.MSG_CHAIN_END,
                    messages.MSG_NEW_PHASE, messages.MSG_NEW_TURN)

    revealed = ()  # (player shown to, controller, location, sequence, code)
    targeted = frozenset()  # players whose field cards the chain targets

    def _handle_info(self, msg, payload):
        if msg == 31:  # MSG_CONFIRM_CARDS: these cards were shown to a player
            import struct
            to = payload[0]
            (n,) = struct.unpack_from("<I", payload, 1)
            got = []
            for k in range(n):
                code, c, l, sq = struct.unpack_from("<IBBI", payload, 5 + 10 * k)
                got.append((to, c, l, sq, code))
            self.revealed = tuple(got)
        elif msg == messages.MSG_NEW_PHASE:
            self.revealed = ()
        if msg == 83:  # MSG_BECOME_TARGET: controllers of the cards targeted
            import struct
            (n,) = struct.unpack_from("<I", payload, 0)
            self.targeted = self.targeted | {
                payload[4 + 10 * k] for k in range(n)
                if payload[5 + 10 * k] & 0x0C}  # on the field
        elif msg in (messages.MSG_CHAIN_END, messages.MSG_NEW_PHASE):
            self.targeted = frozenset()
        if msg in self._SUMMON_START:
            self.summoning = payload[4] if len(payload) > 4 else None
        elif msg in self._SUMMON_DONE:
            self.summoning = None
        if not self.record_events and msg not in (
                messages.MSG_NEW_TURN, messages.MSG_NEW_PHASE,
                messages.MSG_WIN, messages.MSG_RETRY):
            return
        info = messages.parse_info(msg, payload)
        if self.record_events:
            self.events.append(info)
        if msg == messages.MSG_NEW_TURN:
            self.turn += 1
            self.turn_player = info["player"]
        elif msg == messages.MSG_NEW_PHASE:
            self.phase = info["phase"]
        elif msg == messages.MSG_HINT and info.get("hint") == 3:
            self.last_select_hint = info["data"]
        elif msg == messages.MSG_WIN:
            self.winner = info["player"]  # 2 = draw
            self.win_reason = info["reason"]
        elif msg == messages.MSG_RETRY:
            raise DuelError(
                f"engine rejected our response (MSG_RETRY); last request "
                f"{self._last_request!r}, last response "
                f"{self.responses[-1].hex() if self.responses else None}")

    _last_request = None

    def next_request(self):
        """Advance the engine until it needs a decision or the duel ends.

        Returns a Request, or None when the duel is over.
        """
        while True:
            status = self.lib.OCG_DuelProcess(self._duel)
            frames = self._drain_messages()
            request = None
            for msg, payload in frames:
                if status == DUEL_STATUS_AWAITING and (msg, payload) == frames[-1] \
                        and msg in messages.REQUEST_MSGS:
                    request = messages.parse_request(msg, payload)
                else:
                    self._handle_info(msg, payload)
            # The core doesn't end the duel itself on MSG_WIN; the host
            # (us) is expected to stop once a win is reported.
            if status == DUEL_STATUS_END or self.winner is not None:
                self.finished = True
                return None
            if status == DUEL_STATUS_AWAITING:
                if request is None:
                    raise DuelError(
                        f"awaiting but last frame not a known request: "
                        f"{[f[0] for f in frames]}")
                # a card of the opponent's that was just revealed to this
                # player (Confiscation) may be named in the option labels
                request.revealed = {r[1:] for r in self.revealed
                                    if r[0] == request.player}
                self._last_request = request
                self._last_raw = bytes(frames[-1][1])
                return request
            # CONTINUE: keep processing

    def respond(self, response: bytes):
        self.responses.append(response)
        self.lib.OCG_DuelSetResponse(self._duel, response, len(response))

    def run(self, agents, max_turns=200, max_decisions=4000):
        """agents: pair of objects with act(duel, request) -> bytes.

        max_decisions guards against no-progress cycles within a turn
        (e.g. deterministic activate-then-cancel loops between two scripted
        agents), which max_turns alone cannot catch. A repeated identical
        request within one turn is the cheap early signature of such a
        cycle, so >25 repeats also ends the game as a draw."""
        from collections import Counter
        seen, seen_turn = Counter(), -1
        while True:
            request = self.next_request()
            if request is None:
                return self.winner
            if self.turn != seen_turn:
                seen.clear()
                seen_turn = self.turn
            seen[self._last_raw] += 1
            if (self.turn > max_turns
                    or len(self.responses) > max_decisions
                    or seen[self._last_raw] > 25):
                self.winner = 2  # call it a draw
                return self.winner
            self.respond(agents[request.player].act(self, request))

    _KEY_QUERY_FLAGS = (0x1 | 0x2 | 0x10 | 0x100 | 0x200 | 0x20000
                        | 0x80000)  # code|pos|level|atk|def|counters|status

    def state_key(self):
        """Fingerprint of the full (omniscient) game state, for merging
        transpositions in perfect-info search: 'Pot then Upstart' and
        'Upstart then Pot' land on the same key. Includes per-card status
        bits (summon-turn, effect-used flags) and counters so states that
        merely *look* alike don't collide; not guaranteed collision-free
        against engine-internal state the query API doesn't expose."""
        import hashlib
        from ctypes import byref, c_uint32, string_at
        from .ocgcore import OCG_QueryInfo
        h = hashlib.blake2b(digest_size=16)
        h.update(bytes([self.turn & 0xFF, (self.phase >> 8) & 0xFF,
                        self.phase & 0xFF, self.turn_player]))
        # the pending request is part of the state: identical boards can
        # await different prompts, and merging those desyncs responses
        h.update(getattr(self, "_last_raw", b"") or b"")
        length = c_uint32()
        ptr = self.lib.OCG_DuelQueryField(self._duel, byref(length))
        if ptr and length.value:
            h.update(string_at(ptr, length.value))
        for player in (0, 1):
            for loc in (0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40):
                info = OCG_QueryInfo(flags=self._KEY_QUERY_FLAGS,
                                     con=player, loc=loc, seq=0,
                                     overlay_seq=0)
                ptr = self.lib.OCG_DuelQueryLocation(
                    self._duel, byref(length), byref(info))
                if ptr and length.value:
                    h.update(string_at(ptr, length.value))
        return h.digest()

    def fork(self):
        """Clone this duel by deterministic replay (same seed + response
        log). The clone is advanced to the same pending decision point.
        This is the state-restore primitive for search: the engine has no
        snapshot API, but (seed, decks, responses) is a complete state key.
        """
        clone = Duel(self.core, *self._decks, flags=self._flags,
                     lp=self._lp, _seed4=self.seed)
        clone.record_events = False
        for response in self.responses:
            request = clone.next_request()
            if request is None:
                return clone
            clone.respond(response)
        # advance to the same pending decision point, so the last replayed
        # response is actually processed before the caller responds anew
        clone.next_request()
        return clone

    def close(self):
        if self._duel:
            self.lib.OCG_DestroyDuel(self._duel)
            self._duel = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class RandomAgent:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def act(self, duel, request):
        return request.sample_response(self.rng)


# Chain windows the search may consider chaining in: summons, attack
# declaration, end phase and end of a main phase (the timings goat traps
# and quick-plays actually fire at). Everything else is auto-passed unless
# the window is forced or a chain is already on the stack. Zone choice
# collapses to the first free zone. Both rules are mirrored in
# deps/duelserver.cpp; YGO_CHAIN_GATE=0 disables them for experiments.
import os as _os
CHAIN_GATE = _os.environ.get("YGO_CHAIN_GATE", "1") != "0"
CHAIN_TIMINGS = (0x40 | 0x80 | 0x100 | 0x1000 | 0x20 | 0x4)


def chain_gate_open(request, duel):
    if not CHAIN_GATE:
        return True
    if request.forced or not request.chains:
        return True
    timing = request.hint_timing[0] | request.hint_timing[1]
    if timing & CHAIN_TIMINGS:
        return True
    if duel is not None:
        from .state import current_chain
        try:
            if current_chain(duel):
                return True
        except Exception:
            return True
    return False


DEDUP = _os.environ.get("YGO_DEDUP", "1") != "0"
SET_SPELLS = _os.environ.get("YGO_SET_SPELLS", "0") != "0"


def _mzone_positions(duel):
    from .state import query_location
    out = {}
    for p in (0, 1):
        for seq, c in enumerate(query_location(duel, p, 0x4)):
            if c is not None and c.code:
                out[(p, seq)] = c.position
    return out


def candidate_signature(request, resp, duel=None, _pos=None):
    """What a response *does*, ignoring which of several interchangeable
    cards it does it with: zone index is dropped, so two Sheep Tokens, two
    copies of a card in hand or three Thousand-Eyes in the extra deck are
    one candidate. Repositioning keeps the card's current position (needs
    `duel`; without it repositions stay distinct)."""
    from . import messages as _M
    from .state import ALIAS
    canon = lambda code: ALIAS.get(code, code)
    if isinstance(request, _M.SelectIdleCmd):
        v = struct.unpack_from("<i", resp)[0]
        t, s = v & 0xFFFF, v >> 16
        if t >= 6:
            return ("idle", t)
        lists = [request.summonable, request.spsummonable,
                 request.repositionable, request.msetable,
                 request.ssetable, request.activatable]
        e = lists[t][s]
        if t == 2:
            pos = _pos.get((e.controller, e.sequence)) if _pos else None
            if pos is None:
                return ("idle", t, canon(e.code), e.controller, e.sequence)
            return ("idle", t, canon(e.code), pos)
        if t == 5:
            return ("idle", t, canon(e.code), e.location, e.description)
        return ("idle", t, canon(e.code), e.location)
    if isinstance(request, _M.SelectBattleCmd):
        v = struct.unpack_from("<i", resp)[0]
        t, s = v & 0xFFFF, v >> 16
        if t == 0:
            e = request.activatable[s]
            return ("bat", 0, canon(e.code), e.description)
        if t == 1:
            e = request.attackable[s]
            return ("bat", 1, canon(e.code), e.extra)
        return ("bat", t)
    if isinstance(request, _M.SelectChain):
        v = struct.unpack_from("<i", resp)[0]
        if v < 0:
            return ("chain", None)
        e = request.chains[v]
        return ("chain", canon(e.code), e.controller, e.location, e.description)
    if isinstance(request, (_M.SelectCard, _M.SelectTribute, _M.SelectSum)):
        if struct.unpack_from("<i", resp)[0] == -1:
            return ("cancel",)
        n = struct.unpack_from("<I", resp, 4)[0]
        idxs = [struct.unpack_from("<I", resp, 8 + 4 * k)[0] for k in range(n)]
        src = request.cards
        return ("sel",) + tuple(sorted(
            (canon(src[i].code), src[i].controller, src[i].location, src[i].position,
             src[i].extra) for i in idxs if i < len(src)))
    if isinstance(request, _M.SelectUnselectCard):
        if len(resp) == 4:
            return ("finish",)
        i = struct.unpack_from("<i", resp, 4)[0]
        allc = request.selectable + request.unselectable
        if i >= len(allc):
            return ("raw", resp)
        e = allc[i]
        return ("unsel", i >= len(request.selectable), canon(e.code), e.controller,
                e.location, e.position)
    return ("raw", resp)


def dedupe_candidates(request, candidates, duel=None):
    """Drop candidates whose signature repeats an earlier one, and 'set'
    for normal spells (a set normal spell is a wasted turn of tempo in
    almost every goat line; YGO_SET_SPELLS=1 keeps them)."""
    from . import messages as _M
    out = candidates
    if not SET_SPELLS and isinstance(request, _M.SelectIdleCmd) \
            and request.ssetable:
        from .state import NORMAL_SPELL_CODES
        keep = []
        for r in out:
            v = struct.unpack_from("<i", r)[0]
            t, s = v & 0xFFFF, v >> 16
            if t == 4 and request.ssetable[s].code in NORMAL_SPELL_CODES:
                continue
            keep.append(r)
        if keep:
            out = keep
    if not DEDUP:
        return out
    if getattr(request, "options", None) is None:
        # sampled prompts: canonical order, so both engine children keep
        # the same representative of each group of interchangeable cards
        out = sorted(out)
    pos = None
    if duel is not None and isinstance(request, _M.SelectIdleCmd) \
            and request.repositionable:
        pos = _mzone_positions(duel)
    seen, keep = set(), []
    for r in out:
        sig = candidate_signature(request, r, duel, pos)
        if sig in seen:
            continue
        seen.add(sig)
        keep.append(r)
    return keep


def candidate_responses(request, rng, cap=12, duel=None):
    """Enumerable options where the request supports it, otherwise up to
    `cap` distinct sampled responses. With `duel` given, the chain gate
    and zone collapse above apply (search agents pass it). Interchangeable
    candidates are merged (dedupe_candidates)."""
    from . import messages as _M
    if duel is not None and CHAIN_GATE:
        if isinstance(request, _M.SelectChain) \
                and not chain_gate_open(request, duel):
            return [request.encode(None)]
        if isinstance(request, _M.SelectPlace) and request.count == 1:
            places = request.free_places()
            if places:
                return [request.encode(places[:1])]
    opts = getattr(request, "options", None)
    if opts is not None:
        return dedupe_candidates(request, [request.encode(o) for o in opts()],
                                 duel)
    seen = []
    for _ in range(cap * 4):
        r = request.sample_response(rng)
        if r not in seen:
            seen.append(r)
        if len(seen) >= cap:
            break
    return dedupe_candidates(request, seen, duel)


class GreedyAgent:
    """1-ply lookahead: try each candidate response on a fork, run the
    engine to the next decision point, score with the heuristic eval."""

    def __init__(self, seed=None, cap=12):
        self.rng = random.Random(seed)
        self.cap = cap

    _seen_raw = None

    def act(self, duel, request):
        from .state import heuristic_eval, snapshot
        candidates = candidate_responses(request, self.rng, self.cap)
        if len(candidates) == 1:
            return candidates[0]
        # anti-cycle: on an exact repeat of the previous request, play
        # randomly rather than re-deriving the same looping choice
        raw = getattr(duel, "_last_raw", None)
        if raw is not None and raw == self._seen_raw:
            return self.rng.choice(candidates)
        self._seen_raw = raw
        me = request.player
        best, best_score = None, None
        for response in candidates:
            clone = duel.fork()
            try:
                clone.respond(response)
                clone.next_request()
                if clone.winner is not None:
                    score = (0.0 if clone.winner == 2
                             else (1e9 if clone.winner == me else -1e9))
                else:
                    score = heuristic_eval(snapshot(clone), me)
            except Exception:
                score = -1e12  # response the engine would reject
            finally:
                clone.close()
            if best_score is None or score > best_score:
                best, best_score = response, score
        return best
