"""Scripted goat-format agent: encodes the basic 'how to not embarrass
yourself in goat' fundamentals — discard Sinister Serpent/Thunder Dragon
to costs, set flip effects instead of summoning them, don't attack into
bigger monsters, Metamorphosis a goat token into Thousand-Eyes Restrict,
hold traps for good timing, target the opponent's best card with removal.

WindBot-executor tier by design: a strong *baseline* and rollout policy,
not a strong player. Unknown situations fall back to random-legal.
"""
import random

from . import messages as M
from .state import snapshot

# field.h timing bits (subset we use)
TIMING_END_PHASE = 0x20
TIMING_SUMMON = 0x40
TIMING_SPSUMMON = 0x80
TIMING_FLIPSUMMON = 0x100
TIMING_ATTACK = 0x1000
TIMING_BATTLE_PHASE = 0x1000000

POS_FACEUP = 0x5
POS_FACEDOWN = 0xA
POS_FACEUP_ATTACK = 0x1
POS_FACEUP_DEFENSE = 0x4
POS_FACEDOWN_DEFENSE = 0x8
TYPE_FLIP = 0x200000
TYPE_MONSTER = 0x1
TYPE_TRAP = 0x4

# names resolved to whitelist ids at init; missing names are skipped
NAMES = dict(
    sinister="Sinister Serpent", thunder="Thunder Dragon",
    scapegoat="Scapegoat", meta="Metamorphosis",
    ter="Thousand-Eyes Restrict", mof="Magician of Faith",
    spy="Gravekeeper's Spy", morphing="Morphing Jar", cyber="Cyber Jar",
    sangan="Sangan", tsuku="Tsukuyomi", noc="Nobleman of Crossout",
    book="Book of Moon", premature="Premature Burial",
    snatch="Snatch Steal", pot="Pot of Greed", graceful="Graceful Charity",
    duo="Delinquent Duo", ring="Ring of Destruction",
    torrential="Torrential Tribute", mirror="Mirror Force",
    heavy="Heavy Storm", mst="Mystical Space Typhoon",
    exiled="Exiled Force", ddwl="D.D. Warrior Lady",
    tribe="Tribe-Infecting Virus", breaker="Breaker the Magical Warrior",
    bls="Black Luster Soldier - Envoy of the Beginning",
    coth="Call of the Haunted", jinzo="Jinzo",
    airknight="Airknight Parshath",
    dustshoot="Trap Dustshoot", jar="Jar of Greed",
)

TYPE_SPIRIT = 0x200
TYPE_QUICKPLAY = 0x10000
# opposing chain links that threaten our cards: chain free/cheap cards
DESTRUCTIVE = {"heavy", "mst", "ring", "torrential", "mirror", "breaker"}
# order in which main-phase activations are considered (higher first)
ACT_PRIORITY = {"thunder": 100, "pot": 95, "graceful": 90, "duo": 85,
                "snatch": 80, "meta": 75, "premature": 70, "heavy": 65,
                "noc": 60, "exiled": 55, "breaker": 50, "mst": 45,
                "tribe": 40, "coth": 35}


class GoatHeuristicAgent:
    def __init__(self, pool, seed=None):
        self.pool = pool
        self.db = pool.db
        self.rng = random.Random(seed)
        self.ids = {}
        for key, name in NAMES.items():
            try:
                self.ids[key] = pool.resolve(name)
            except KeyError:
                pass
        self.rev = {v: k for k, v in self.ids.items()}
        # token codes (Sheep Token etc.) count as chaff
        self.token_codes = {cid for cid, row in self.db.cards.items()
                            if row["type"] & 0x4000}
        self._attacker_atk = None
        self._pref_target_seq = None

    # -- card knowledge ---------------------------------------------------

    def _key(self, code):
        return self.rev.get(code) or self.rev.get(
            self.pool.to_goat_id(code) or -1)

    def _row(self, code):
        row = self.db.cards.get(code)
        if row is None:
            gid = self.pool.to_goat_id(code)
            row = self.db.cards.get(gid) if gid else None
        return row

    def discard_value(self, code):
        """Higher = happier to discard/pay it."""
        key = self._key(code)
        if key == "sinister":
            return 100  # comes back every turn
        if key == "thunder":
            return 90   # wants to be in the grave
        row = self._row(code)
        if row is None:
            return 20
        if row["type"] & TYPE_MONSTER:
            level = row["level"] & 0xFF
            if key in ("bls", "jinzo", "airknight"):
                return 5
            if level >= 7:
                return 55
            if level >= 5:
                return 45
            atk = row["atk"]
            return 30 - min(atk, 2000) // 100  # weak monsters first
        if key in ("pot", "graceful", "duo", "meta", "snatch", "premature",
                   "ring", "mirror", "torrential", "book", "scapegoat"):
            return 8  # staples: keep
        return 22

    def card_power(self, card):
        """How much we want that card gone / stolen. card: CardState."""
        if card is None:
            return -1
        key = self._key(card.code)
        if key in ("ter", "bls", "jinzo", "airknight", "tsuku"):
            return 3000
        if not card.face_up:
            return 1400  # unknown facedown: moderately scary
        return max(card.attack, card.defense)

    def is_flip_or_wall(self, code):
        row = self._row(code)
        if row is None:
            return False
        if row["type"] & TYPE_FLIP:
            return True
        key = self._key(code)
        return key in ("spy", "mof", "morphing", "cyber", "sangan")

    # -- helpers ----------------------------------------------------------

    def _board(self, duel, me):
        players = snapshot(duel)
        mine, theirs = players[me], players[1 - me]
        opp_faceup = [c for c in theirs.mzone if c and c.face_up]
        opp_best_atk = max([c.attack for c in opp_faceup
                            if c.position & POS_FACEUP_ATTACK] + [0])
        opp_best_power = max([self.card_power(c) for c in theirs.mzone
                              if c] + [0])
        return players, mine, theirs, opp_faceup, opp_best_atk, \
            opp_best_power

    def _fallback(self, request):
        return request.sample_response(self.rng)

    # -- main dispatch ----------------------------------------------------

    def act(self, duel, request):
        try:
            handler = getattr(self, "_h_" + type(request).__name__, None)
            if handler is None:
                return self._fallback(request)
            resp = handler(duel, request)
            return resp if resp is not None else self._fallback(request)
        except Exception:
            return self._fallback(request)

    # -- idle (main phase) ------------------------------------------------

    def _want_activate(self, duel, request, entry, ctx):
        players, mine, theirs, opp_faceup, opp_best_atk, opp_best_power = ctx
        key = self._key(entry.code)
        me = request.player
        if key == "thunder":
            return True  # hand effect: thin deck, load the grave — always
                         # BEFORE Graceful (better discard fodder after)
        if key in ("pot", "graceful"):
            return True
        if key == "duo":
            return mine.lp > 2000 and len(theirs.hand) > 0
        if key == "snatch":
            return (opp_best_power >= 1500
                    and any(c and c.face_up for c in theirs.mzone)
                    and sum(c is not None for c in mine.mzone) < 5)
        if key == "premature":
            return (mine.lp > 1600 and sum(
                c is not None for c in mine.mzone) < 5 and any(
                c and self.card_power(c) >= 1700 for c in mine.grave))
        if key == "heavy":
            return (sum(c is not None for c in theirs.szone)
                    >= 2 + sum(c is not None for c in mine.szone))
        if key == "mst":
            return sum(c is not None for c in theirs.szone) >= 1
        if key == "noc":
            return any(c and not c.face_up for c in theirs.mzone)
        if key == "meta":
            has_lv1 = any(c and c.face_up and c.level == 1
                          for c in mine.mzone)
            has_ter = any(c and self._key(c.code) == "ter"
                          for c in mine.extra)
            return has_lv1 and has_ter
        if key == "exiled":
            return opp_best_power >= 1500
        if key == "breaker":
            return sum(c is not None for c in theirs.szone) >= 1
        if key == "tribe":
            return len(opp_faceup) >= 2
        if key == "coth":
            return any(c and self.card_power(c) >= 1800 for c in mine.grave)
        if key in ("scapegoat", "book", "ring", "mirror", "torrential",
                   "mst_set"):
            return False  # hold reactive cards in main phase
        return False

    def _h_SelectIdleCmd(self, duel, request):
        me = request.player
        ctx = self._board(duel, me)
        players, mine, theirs, opp_faceup, opp_best_atk, opp_best_power = ctx
        # 1. good activations, best-first (Thunder Dragon before Graceful)
        acts = [(ACT_PRIORITY.get(self._key(e.code), 10), i)
                for i, e in enumerate(request.activatable)
                if self._want_activate(duel, request, e, ctx)]
        if acts:
            return request.encode((5, max(acts)[1]))
        # 2. summon or set
        def atk_of(e):
            row = self._row(e.code)
            return row["atk"] if row else 0
        def level_of(e):
            row = self._row(e.code)
            return (row["level"] & 0xFF) if row else 0
        # Tsukuyomi: summon it to flip down a big face-up threat
        for i, e in enumerate(request.summonable):
            if self._key(e.code) == "tsuku" and any(
                    c and c.face_up and c.attack >= 1400
                    for c in theirs.mzone):
                return request.encode((0, i))
        # tribute summons (WindBot rule): allowed when we have enough
        # tribute fodder strictly weaker than the monster we'd make
        my_powers = [self._def_power(c) for c in mine.mzone if c]
        for i, e in enumerate(request.summonable):
            lv = level_of(e)
            if lv >= 5:
                need = 1 if lv <= 6 else 2
                weaker = sum(1 for p in my_powers if p < atk_of(e))
                if weaker >= need and atk_of(e) >= 2000:
                    return request.encode((0, i))
        # never tribute-set; never set spirits (Tsukuyomi is not a wall)
        setable = [i for i, e in enumerate(request.msetable)
                   if level_of(e) <= 4
                   and not (self._row(e.code) or {}).get("type", 0)
                   & TYPE_SPIRIT]
        flips = [i for i in setable
                 if self.is_flip_or_wall(request.msetable[i].code)]
        our_sets = sum(1 for c in mine.mzone if c and not c.face_up)
        low4 = [i for i in range(len(request.summonable))
                if level_of(request.summonable[i]) <= 4]
        best_summon = max(low4, key=lambda i: atk_of(request.summonable[i]),
                          default=None)
        # WindBot summon-vs-set: summon in attack unless outclassed by
        # every enemy attacker AND our board is empty (then wall up);
        # goat exception: flip-effect engines still prefer being set
        opp_atk_all_better = opp_faceup and all(
            c.attack > (atk_of(request.summonable[best_summon])
                        if best_summon is not None else 0)
            for c in opp_faceup if c.position & POS_FACEUP_ATTACK) \
            and any(c.position & POS_FACEUP_ATTACK for c in opp_faceup)
        board_empty = not any(c and c.face_up for c in mine.mzone)
        if best_summon is not None and \
                atk_of(request.summonable[best_summon]) >= 1400 and \
                not (board_empty and opp_atk_all_better):
            if flips and our_sets < 2 and \
                    atk_of(request.summonable[best_summon]) <= \
                    opp_best_power:
                return request.encode((3, flips[0]))
            return request.encode((0, best_summon))
        if flips and our_sets < 2:
            return request.encode((3, flips[0]))
        if setable and our_sets < 2 and board_empty:
            weak = min(setable, key=lambda i: atk_of(request.msetable[i]))
            return request.encode((3, weak))
        # 3. set backrow (traps and quick-plays only, up to 2)
        if sum(c is not None and not c.face_up for c in mine.szone) < 2:
            for i, e in enumerate(request.ssetable):
                row = self._row(e.code)
                if row and row["type"] & (TYPE_TRAP | TYPE_QUICKPLAY):
                    return request.encode((4, i))
        # 4. WindBot: enter battle phase whenever we have an attacker;
        # the battle handler decides whether any attack is worth making
        if request.to_bp and any(
                c and c.face_up and c.position & POS_FACEUP_ATTACK
                for c in mine.mzone):
            return request.encode((6, 0))
        if request.to_ep:
            return request.encode((7, 0))
        return None

    # -- battle -----------------------------------------------------------

    @staticmethod
    def _def_power(c):
        """WindBot's GetDefensePower: ATK in attack position, DEF in
        face-up defense, 0 for face-downs (unknown = attack it)."""
        if not c.face_up:
            return 0
        return c.attack if c.position & POS_FACEUP_ATTACK else c.defense

    def _cur_atk(self, mine, entry):
        card = None
        if entry.location == 4 and entry.sequence < len(mine.mzone):
            card = mine.mzone[entry.sequence]
        if card is not None:
            return card.attack
        row = self._row(entry.code)
        return row["atk"] if row else 0

    def _h_SelectBattleCmd(self, duel, request):
        me = request.player
        ctx = self._board(duel, me)
        players, mine, theirs, opp_faceup, opp_best_atk, opp_best_power = ctx
        defenders = sorted((c for c in theirs.mzone if c),
                           key=self._def_power, reverse=True)
        atk_of = {i: self._cur_atk(mine, e)
                  for i, e in enumerate(request.attackable)}
        order = sorted(atk_of, key=lambda i: -atk_of[i])
        # strongest attacker kills the strongest thing it beats; equal
        # trades only for the weakest remaining attacker into attack pos
        for rank, i in enumerate(order):
            atk = atk_of[i]
            last = rank == len(order) - 1
            for d in defenders:
                p = self._def_power(d)
                if atk > p or (atk == p and last
                               and d.position & POS_FACEUP_ATTACK):
                    self._attacker_atk = atk
                    self._pref_target_seq = theirs.mzone.index(d)
                    return request.encode((1, i))
        # empty field: direct attack weakest-first (bait battle traps)
        directs = [i for i, e in enumerate(request.attackable) if e.extra]
        if directs:
            i = min(directs, key=lambda i: atk_of[i])
            self._attacker_atk = atk_of[i]
            self._pref_target_seq = None
            return request.encode((1, i))
        if request.to_m2:
            return request.encode((2, 0))
        if request.to_ep:
            return request.encode((3, 0))
        return None

    # -- selections -------------------------------------------------------

    def _h_SelectCard(self, duel, request):
        me = request.player
        cards = request.cards
        if not cards:
            return None
        all_mine = all(c.controller == me for c in cards)
        all_theirs = all(c.controller != me for c in cards)
        k = max(request.min, 1)
        idxs = list(range(len(cards)))
        if all_mine:
            # cost/discard: throw the most expendable
            idxs.sort(key=lambda i: -self.discard_value(cards[i].code))
            # attack-target lists are opp's, so mine == cost. tokens first
            idxs.sort(key=lambda i: 0 if cards[i].code
                      in self.token_codes else 1)
            return request.encode(idxs[:k])
        if all_theirs:
            # removal target / attack target
            if self._attacker_atk is not None and \
                    request.min == 1 and request.max == 1:
                atk = self._attacker_atk
                pref = self._pref_target_seq
                self._attacker_atk = None
                self._pref_target_seq = None
                if pref is not None:
                    for i, c in enumerate(cards):
                        if c.location == 4 and c.sequence == pref:
                            return request.encode([i])

                def target_rank(i):
                    c = cards[i]
                    row = self._row(c.code)
                    catk = row["atk"] if row else 0
                    if c.position & POS_FACEUP:
                        beat = catk < atk if c.position & \
                            POS_FACEUP_ATTACK else \
                            (row["def_"] if row else 0) < atk
                        return (0 if beat else 2, -catk)
                    return (1, 0)  # facedowns second choice
                idxs.sort(key=target_rank)
                return request.encode(idxs[:1])
            # generic removal: hit their best
            def power(i):
                c = cards[i]
                row = self._row(c.code)
                if row and row["type"] & TYPE_MONSTER and \
                        c.position & POS_FACEDOWN:
                    return 1400
                return (row["atk"] if row else 0) + (
                    2000 if self._key(c.code) in
                    ("ter", "bls", "jinzo") else 0)
            idxs.sort(key=lambda i: -power(i))
            return request.encode(idxs[:k])
        # mixed list (e.g. MST can target either side): NEVER pick our own
        theirs_idx = [i for i in idxs if cards[i].controller != me]
        if theirs_idx:
            def opp_power(i):
                c = cards[i]
                row = self._row(c.code)
                if row and row["type"] & TYPE_MONSTER and \
                        c.position & POS_FACEDOWN:
                    return 1400
                return (row["atk"] if row else 0) + (
                    2000 if self._key(c.code) in ("ter", "bls", "jinzo")
                    else 0)
            theirs_idx.sort(key=lambda i: -opp_power(i))
            chosen = theirs_idx[:k]
            if len(chosen) < k:  # forced to include some of our own
                own = [i for i in idxs if cards[i].controller == me]
                own.sort(key=lambda i: -self.discard_value(cards[i].code))
                chosen += own[:k - len(chosen)]
            return request.encode(chosen)
        return None

    def _h_SelectTribute(self, duel, request):
        idxs = list(range(len(request.cards)))
        idxs.sort(key=lambda i: (0 if request.cards[i].code
                                 in self.token_codes else 1,
                                 -self.discard_value(
                                     request.cards[i].code)))
        chosen, total = [], 0
        for i in idxs:
            if total >= request.min:
                break
            chosen.append(i)
            total += request.cards[i].extra
        return request.encode(chosen)

    def _h_SelectChain(self, duel, request):
        me = request.player
        if request.forced:
            return request.encode(0)
        if not request.chains:
            return request.encode(None)
        ctx = self._board(duel, me)
        players, mine, theirs, opp_faceup, opp_best_atk, opp_best_power = ctx
        timing = request.hint_timing[0] | request.hint_timing[1]
        opp_turn = duel.turn_player != me
        # is an opposing removal effect on the chain right now? then our
        # about-to-be-blown-up free cards should chain (Jar under Heavy)
        from .state import current_chain
        under_fire = any(link["controller"] != me
                         and self._key(link["code"]) in DESTRUCTIVE
                         for link in current_chain(duel))
        for i, ch in enumerate(request.chains):
            key = self._key(ch.code)
            if key == "sinister":
                return request.encode(i)  # always take Sinister back
            if key == "jar":
                if under_fire or (opp_turn and timing & TIMING_END_PHASE):
                    return request.encode(i)
            if key == "dustshoot":
                if len(theirs.hand) >= 4:
                    return request.encode(i)
            if under_fire and key in ("mst", "book", "coth", "ring"):
                return request.encode(i)  # use it before losing it
            if key == "scapegoat":
                if (opp_turn and timing & TIMING_END_PHASE) or \
                        (timing & TIMING_ATTACK and not any(
                            c for c in mine.mzone if c)):
                    return request.encode(i)
            elif key == "ring":
                # both players take the destroyed monster's ATK: fire on a
                # big threat, never into our own death, always for lethal
                if opp_best_atk >= 1800 and opp_best_atk < mine.lp:
                    return request.encode(i)
                if 0 < opp_best_atk < mine.lp and \
                        theirs.lp <= opp_best_atk:
                    return request.encode(i)
            elif key == "torrential":
                if timing & (TIMING_SUMMON | TIMING_SPSUMMON
                             | TIMING_FLIPSUMMON):
                    ours = sum(self.card_power(c)
                               for c in mine.mzone if c)
                    theirs_v = sum(self.card_power(c)
                                   for c in theirs.mzone if c)
                    if theirs_v > ours + 1000:
                        return request.encode(i)
            elif key == "mirror":
                if timing & TIMING_ATTACK and len(
                        [c for c in theirs.mzone
                         if c and c.face_up
                         and c.position & POS_FACEUP_ATTACK]) >= 2:
                    return request.encode(i)
            elif key == "book":
                if opp_turn and timing & TIMING_ATTACK and \
                        opp_best_atk >= 1800:
                    return request.encode(i)
            elif key == "mst":
                if timing & TIMING_END_PHASE and sum(
                        c is not None for c in theirs.szone) >= 1:
                    return request.encode(i)
        return request.encode(None)

    def _h_SelectYesNo(self, duel, request):
        return request.encode(True)

    def _h_SelectPosition(self, duel, request):
        positions = request.positions
        if self.is_flip_or_wall(request.code) and \
                positions & POS_FACEDOWN_DEFENSE:
            return request.encode(POS_FACEDOWN_DEFENSE)
        row = self._row(request.code)
        if row and row["atk"] >= row["def_"] and \
                positions & POS_FACEUP_ATTACK:
            return request.encode(POS_FACEUP_ATTACK)
        if positions & POS_FACEUP_DEFENSE:
            return request.encode(POS_FACEUP_DEFENSE)
        return None

    def _h_SelectOption(self, duel, request):
        return request.encode(0)

    def _h_RockPaperScissors(self, duel, request):
        return request.encode(self.rng.randint(1, 3))
