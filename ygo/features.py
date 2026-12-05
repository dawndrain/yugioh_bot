"""State/action tensor encoding for the policy-value net.

Design follows ygo-agent's scheme adapted to goat's small pool:
- state = up to MAX_CARDS entity rows (one per observable card) of integer
  features + a small global float vector
- actions = one row per candidate response (pointer-style policy: the net
  scores the candidate list, softmax over it)
Perfect-information for now (matches the cheat-vision MCTS teacher).
"""
import numpy as np

from . import messages as M
from .state import snapshot

MAX_CARDS = 160
MAX_ACTIONS = 24
ACTION_CARDS = 3  # card ids referenced per action row

# integer feature columns per card row
# [vocab, zone, controller, position, level, atk_bucket, def_bucket]
CARD_INT_COLS = 7
ZONES = {"mzone": 1, "szone": 2, "hand": 3, "grave": 4, "removed": 5,
         "extra": 6}

# action kinds (superset of idle/battle command types)
ACT_SUMMON, ACT_SPSUMMON, ACT_REPOS, ACT_MSET, ACT_SSET, ACT_ACTIVATE, \
    ACT_TO_BP, ACT_TO_EP, ACT_ATTACK, ACT_CHAIN, ACT_DECLINE, ACT_YES, \
    ACT_NO, ACT_OPTION, ACT_SELECT, ACT_CANCEL, ACT_PLACE, ACT_POSITION, \
    ACT_MISC = range(19)


class Vocab:
    def __init__(self, pool):
        """pool: GoatPool. Vocabulary = whitelist ids + token cards."""
        ids = sorted(pool.limits)
        token_ids = sorted(cid for cid, row in pool.db.cards.items()
                           if row["type"] & 0x4000)  # TYPE_TOKEN
        self.ids = [0] + ids + token_ids  # 0 = pad/unknown
        self.index = {cid: i for i, cid in enumerate(self.ids)}
        self.db = pool.db
        self.pool = pool

    def __len__(self):
        return len(self.ids)

    def idx(self, code):
        i = self.index.get(code)
        if i is not None:
            return i
        goat_id = self.pool.to_goat_id(code)
        return self.index.get(goat_id, 0)


def mask_hidden(cards):
    """Hide what the acting player cannot see: opponent hand cards and
    opponent face-down cards. Their row stays (zone/controller/position are
    public knowledge) but identity and stats are zeroed. Works on stored
    shards too, so a cheat-teacher dataset trains an honest student.
    cards: int[..., CARD_INT_COLS] (modified copy returned)."""
    import numpy as _np
    out = _np.array(cards, copy=True)
    zone, ctrl, pos = out[..., 1], out[..., 2], out[..., 3]
    hidden = (ctrl == 1) & ((zone == ZONES["hand"])
                            | (pos & 0xA).astype(bool))  # facedown bits
    for col in (0, 4, 5, 6):  # vocab, level, atk, def
        out[..., col] = _np.where(hidden, 0, out[..., col])
    return out


def _stat_bucket(v):
    if v < 0:
        return 0
    return min(v // 100, 45) + 1


def encode_state(duel, vocab, player, players=None):
    """(cards int[MAX_CARDS, CARD_INT_COLS], global float[16]).

    Everything is encoded relative to `player` (their cards use
    controller=0). Pass an already-taken `players` snapshot to avoid
    parsing the board twice (the parse is ~0.25 ms of pure Python)."""
    if players is None:
        players = snapshot(duel)
    cards = np.zeros((MAX_CARDS, CARD_INT_COLS), dtype=np.int32)
    row = 0
    for pid in (player, 1 - player):
        rel = 0 if pid == player else 1
        p = players[pid]
        for zone_name, zone_id in ZONES.items():
            for card in getattr(p, zone_name):
                if card is None or row >= MAX_CARDS:
                    continue
                cards[row] = (
                    vocab.idx(card.code), zone_id, rel,
                    card.position & 0xF, min(card.level, 12),
                    _stat_bucket(card.attack), _stat_bucket(card.defense))
                row += 1
    me, opp = players[player], players[1 - player]
    g = np.array([
        me.lp / 8000.0, opp.lp / 8000.0,
        len(me.hand) / 10.0, len(opp.hand) / 10.0,
        len(me.deck) / 40.0, len(opp.deck) / 40.0,
        len(me.grave) / 40.0, len(opp.grave) / 40.0,
        sum(c is not None for c in me.mzone) / 5.0,
        sum(c is not None for c in opp.mzone) / 5.0,
        min(duel.turn, 30) / 30.0,
        1.0 if duel.turn_player == player else 0.0,
        float(bool(duel.phase & 0x4)),    # main1
        float(bool(duel.phase & 0x98)),   # battle-ish
        float(bool(duel.phase & 0x100)),  # main2
        float(bool(duel.phase & 0x200)),  # end
    ], dtype=np.float32)
    return cards, g


def _action_row(kind, msg, codes, extra, vocab):
    row = np.zeros(3 + ACTION_CARDS, dtype=np.int32)
    row[0] = kind
    row[1] = msg
    row[2] = extra
    for k, code in enumerate(codes[:ACTION_CARDS]):
        row[3 + k] = vocab.idx(code)
    return row


IDLE_KINDS = [ACT_SUMMON, ACT_SPSUMMON, ACT_REPOS, ACT_MSET, ACT_SSET,
              ACT_ACTIVATE, ACT_TO_BP, ACT_TO_EP, ACT_MISC]
BATTLE_KINDS = [ACT_ACTIVATE, ACT_ATTACK, ACT_MISC, ACT_TO_EP]


def encode_actions(request, responses, vocab):
    """int[len(responses), 3+ACTION_CARDS] rows describing each candidate."""
    rows = []
    for resp in responses:
        kind, codes, extra = ACT_MISC, [], 0
        if isinstance(request, M.SelectIdleCmd):
            t = int.from_bytes(resp, "little", signed=True)
            s = t >> 16
            t &= 0xFFFF
            kind = IDLE_KINDS[t] if t < 9 else ACT_MISC
            lists = [request.summonable, request.spsummonable,
                     request.repositionable, request.msetable,
                     request.ssetable, request.activatable]
            if t < 6 and s < len(lists[t]):
                codes = [lists[t][s].code]
        elif isinstance(request, M.SelectBattleCmd):
            t = int.from_bytes(resp, "little", signed=True)
            s = t >> 16
            t &= 0xFFFF
            kind = BATTLE_KINDS[t] if t < 4 else ACT_MISC
            lists = [request.activatable, request.attackable]
            if t < 2 and s < len(lists[t]):
                codes = [lists[t][s].code]
        elif isinstance(request, M.SelectChain):
            idx = int.from_bytes(resp, "little", signed=True)
            if idx < 0:
                kind = ACT_DECLINE
            else:
                kind = ACT_CHAIN
                if idx < len(request.chains):
                    codes = [request.chains[idx].code]
        elif isinstance(request, M.SelectYesNo):
            yes = int.from_bytes(resp, "little", signed=True)
            kind = ACT_YES if yes else ACT_NO
            if request.card:
                codes = [request.card.code]
        elif isinstance(request, M.SelectOption):
            kind = ACT_OPTION
            extra = int.from_bytes(resp, "little", signed=True)
        elif isinstance(request, (M.SelectCard, M.SelectTribute, M.SelectSum)):
            if len(resp) >= 4 and int.from_bytes(resp[:4], "little",
                                                 signed=True) == -1:
                kind = ACT_CANCEL
            else:
                kind = ACT_SELECT
                n = int.from_bytes(resp[4:8], "little")
                idxs = [int.from_bytes(resp[8 + 4 * k: 12 + 4 * k], "little")
                        for k in range(n)]
                pool_cards = (request.must_cards + request.cards
                              if isinstance(request, M.SelectSum)
                              else request.cards)
                src = request.cards
                codes = [src[i].code for i in idxs if i < len(src)]
                extra = n
        elif isinstance(request, M.SelectUnselectCard):
            if len(resp) == 4:
                kind = ACT_CANCEL
            else:
                kind = ACT_SELECT
                idx = int.from_bytes(resp[4:8], "little", signed=True)
                allc = request.selectable + request.unselectable
                if 0 <= idx < len(allc):
                    codes = [allc[idx].code]
        elif isinstance(request, M.SelectPosition):
            kind = ACT_POSITION
            extra = int.from_bytes(resp, "little", signed=True)
            codes = [request.code]
        elif isinstance(request, M.SelectPlace):
            kind = ACT_PLACE
            if len(resp) >= 3:
                extra = resp[0] * 100 + resp[1] * 10 + resp[2]
        rows.append(_action_row(kind, request.msg, codes, extra, vocab))
    return np.stack(rows) if rows else np.zeros((0, 3 + ACTION_CARDS),
                                                dtype=np.int32)
