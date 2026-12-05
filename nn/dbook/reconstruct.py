"""Rebuild DuelingBook goat replays inside ocgcore and emit training shards.

A DuelingBook replay is a list of manual UI actions (summon this, send
that to the graveyard, lose 1600 LP) with private logs that reveal every
draw and every set card for both players. The trainer wants engine-derived
tensors, so each game is replayed inside the engine:

  * every deck is registered in the order the log says it was drawn, and
    the duel runs under DUEL_PSEUDO_SHUFFLE so mid-game shuffles are no-ops
    and the engine keeps dealing the logged cards;
  * at every engine prompt the acting player's next logged command is
    matched to a candidate (summon X, attack Y with Z, chain W, enter the
    battle phase, discard V...); logged results (cards moving, LP changing)
    are consumed as they come and never block anyone;
  * the engine's life points and hand sizes are checked against the log at
    every main-phase and battle prompt, and a game that stops matching is
    truncated at its last verified prompt.

Samples use the same encoding and shard layout as clone_data.py /
selfplay.py: one-hot policy on the human's move over the search's own
candidate list, outcome labels from the logged result, and a replay key
per game (seed, decks, responses) so any position can be rebuilt with
inspect_position.py or shown in the theater.

Usage:
  .venv/bin/python dbook/reconstruct.py [--out data_dbook] [--verbose]
        [replay.json ...]            (default: every replay in dbook/replays)
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from selfplay import pack  # noqa: E402
from ygo import messages as M  # noqa: E402
from ygo.duel import (Duel, DuelError, _mzone_positions,  # noqa: E402
                      candidate_responses, candidate_signature)
from ygo.features import Vocab, encode_actions, encode_state  # noqa: E402
from ygo.goat import GoatPool  # noqa: E402
from ygo.mcts import terminal_value  # noqa: E402
from ygo.ocgcore import (CoreLib, DUEL_MODE_GOAT, DUEL_PSEUDO_SHUFFLE,  # noqa
                         LOCATION_DECK, LOCATION_EXTRA, LOCATION_GRAVE,
                         LOCATION_HAND, LOCATION_MZONE, LOCATION_REMOVED,
                         LOCATION_SZONE)
from ygo.state import heuristic_eval, snapshot  # noqa: E402

FILLER = "Polymerization"  # inert in hand (never activatable without
                           # materials; set-normal-spell candidates are
                           # dropped) and never drawn from the deck

# ---------------------------------------------------------------------------
# Parsing: DuelingBook plays -> typed events
# ---------------------------------------------------------------------------

# events that stand for a decision the engine will ask about; the other
# player's prompts pass until the owner has made it
COMMANDS = {"summon", "mset", "sset", "activate", "flip_summon", "attack",
            "attack_direct", "to_atk", "to_def", "bp", "m2", "ep",
            "end_turn", "ss_hand", "declare"}
# result events: consumed as they come, never block anyone
RESULTS = {"draw", "mill", "to_gy", "banish", "to_hand", "to_top",
           "to_bottom", "to_deck", "to_ed", "ss", "flip", "set_result",
           "lp", "target", "edit_stats", "counter", "coin", "die", "move",
           "shuffle_deck", "shuffle_hand", "reveal", "show_hand", "view",
           "chat", "noise", "sp", "m1", "start_turn",
           "siding", "done_siding", "defeat", "pick_first"}

NOISE = {"view", "noise", "chat", "shuffle_hand", "shuffle_deck",
         "show_hand", "edit_stats", "counter", "move", "siding",
         "done_siding", "pick_first"}

Q = r'"((?:[^"\\]|\\.)+)"'
ZONE = r"(M-\d|S-\d|M2-\d|hand \(\d+/\d+\)|opponent's hand \(\d+/\d+\)|GY|Deck|Extra Deck|Banished|top of deck|bottom of deck)"


@dataclass
class Ev:
    idx: int
    user: str
    kind: str
    play: str
    name: str = None
    src: str = None       # hand/mzone/szone/grave/deck/extra/removed/deck_top
    src_seq: int = None
    dst: str = None
    dst_seq: int = None
    hand_size: int = None  # hand size before the play, from "(n/m)"
    pos: str = None        # ATK/DEF
    opp: bool = False      # refers to the opponent's card (opponent's hand)
    facedown: bool = False
    target_name: str = None
    target_seq: int = None
    target_set: bool = False
    amount: int = None
    life: int = None
    consumed: bool = False

    @property
    def is_command(self):
        return self.kind in COMMANDS


def _zone(z):
    """DuelingBook zone text -> (location name, sequence)."""
    if z is None:
        return None, None
    if z.startswith("M2-"):
        return "mzone", int(z[3:]) - 1
    if z.startswith("M-"):
        return "mzone", int(z[2:]) - 1
    if z.startswith("S-"):
        return "szone", int(z[2:]) - 1
    if z.startswith("hand") or z.startswith("opponent's hand"):
        return "hand", None
    return {"GY": "grave", "Deck": "deck", "Extra Deck": "extra",
            "Banished": "removed", "top of deck": "deck_top",
            "bottom of deck": "deck_bottom"}.get(z, z), None


def _hand_size(text):
    m = re.search(r"hand \((\d+)/(\d+)\)", text)
    return int(m.group(2)) if m else None


def _name(play, text):
    card = play.get("card")
    if isinstance(card, dict) and card.get("name"):
        return card["name"]
    m = re.search(Q, text)
    return m.group(1).replace('\\"', '"') if m else None


def parse_play(i, p):
    play = p.get("play", "")
    user = p.get("username")
    lg = p.get("log")
    text = ""
    if isinstance(lg, dict):
        text = lg.get("private_log") or lg.get("public_log") or ""
    ev = Ev(i, user, "noise", play)
    ev.name = _name(p, text)
    ev.hand_size = _hand_size(text)
    ev.facedown = " Set " in (" " + text) or text.startswith("Set ")
    ev.opp = "opponent's" in text
    srcm = re.search(r"from " + ZONE, text)
    dstm = re.search(r"to " + ZONE, text)
    inm = re.search(r" in " + ZONE, text)
    if srcm:
        ev.src, ev.src_seq = _zone(srcm.group(1))
    if dstm:
        ev.dst, ev.dst_seq = _zone(dstm.group(1))
    if inm and ev.src is None:
        ev.src, ev.src_seq = _zone(inm.group(1))
    if "banished " in text and ev.src is None:
        ev.src = "removed"
    pm = re.search(r"\((ATK|DEF)\)", text)
    if pm:
        ev.pos = pm.group(1)

    k = {
        "Draw card": "draw", "Mill": "mill", "Normal Summon": "summon",
        "Set ST": "sset", "Activate ST": "activate", "Declare": "declare",
        "Flip Summon": "flip_summon", "Flip": "flip",
        "Attack directly": "attack_direct", "To ATK": "to_atk",
        "To DEF": "to_def", "Enter BP": "bp", "Enter M2": "m2",
        "Enter EP": "ep", "End turn": "end_turn", "Enter SP": "sp",
        "Enter M1": "m1", "Start turn": "start_turn", "To GY": "to_gy",
        "Banish": "banish", "Banish FD": "banish", "To hand": "to_hand",
        "To T Deck": "to_top", "To B Deck": "to_bottom", "To deck": "to_deck",
        "To ED": "to_ed", "Life points": "lp", "Target card": "target",
        "Edit stats": "edit_stats", "Add counter": "counter",
        "Remove counter": "counter", "Coin": "coin", "Die": "die",
        "Reveal": "reveal", "Show hand": "show_hand", "Move": "move",
        "Shuffle deck": "shuffle_deck", "Shuffle hand": "shuffle_hand",
        "Duel message": "chat", "Admit defeat": "defeat",
        "Siding": "siding", "Done siding": "done_siding",
        "Pick first": "pick_first",
    }.get(play)
    if k:
        ev.kind = k
    if play == "Set monster":
        ev.kind = "mset" if ev.src == "hand" else "set_result"
    elif play in ("SS ATK", "SS DEF"):
        ev.pos = "ATK" if play == "SS ATK" else "DEF"
        ev.kind = "ss_hand" if ev.src == "hand" else "ss"
    elif play == "Attack":
        ev.kind = "attack"
        m = re.search(r'Attacked (Set card|' + Q + r') in M-(\d) with ' + Q
                      + r' in M-(\d)', text)
        if m:
            ev.target_set = m.group(1) == "Set card"
            ev.target_name = None if ev.target_set else m.group(2)
            ev.target_seq = int(m.group(3)) - 1
            ev.name = m.group(4)
            ev.src, ev.src_seq = "mzone", int(m.group(5)) - 1
    elif play == "Activate ST":
        # "Activated Set X in S-n" (a set card) vs "Activated X from hand"
        if ev.src is None:
            ev.src = "szone"
    elif play == "Life points":
        ev.amount = p.get("amount")
        ev.life = p.get("life")
    if play.startswith("View") or play == "Stop viewing":
        ev.kind = "view"
    return ev


@dataclass
class GameScript:
    match_id: str
    number: int
    users: list                      # [first player, second player]
    events: list = field(default_factory=list)
    opening: dict = field(default_factory=dict)  # user -> [names]
    has_opening: bool = False
    loser: str = None
    tag: bool = False


def split_games(data, match_id):
    """One GameScript per game of the match (a match is best-of-3)."""
    plays = data["plays"]
    chunks, cur = [], []
    for p in plays:
        if p.get("play") == "Begin next duel":
            chunks.append(cur)
            cur = []
        cur.append(p)
    chunks.append(cur)
    games = []
    for gi, chunk in enumerate(chunks):
        g = GameScript(match_id, gi + 1, [])
        for i, p in enumerate(chunk):
            ev = parse_play(i, p)
            g.events.append(ev)
            if p.get("play") == "Pick first":
                g.users = list(p.get("order") or [])
                g.has_opening = True
                for l in p.get("log") or []:
                    t = l.get("private_log") or ""
                    if t.startswith("Drew "):
                        g.opening.setdefault(l["username"], []).append(
                            t[6:-1].replace('\\"', '"'))
            if p.get("play") == "Admit defeat":
                g.loser = p.get("username")
        if not g.users:
            # game 1 usually starts at the first turn's draw: the first
            # player is whoever acts first
            for ev in g.events:
                if ev.user and ev.kind in ("draw", "start_turn", "m1",
                                           "summon", "mset", "sset",
                                           "activate", "ep", "end_turn"):
                    g.users = [ev.user]
                    break
            others = [ev.user for ev in g.events
                      if ev.user and ev.user not in g.users]
            if g.users and others:
                g.users.append(others[0])
        fix_takebacks(g.events)
        if len(g.users) == 2 and any(
                ev.kind in ("summon", "mset", "sset", "activate", "attack")
                for ev in g.events):
            games.append(g)
    return games


def fix_takebacks(events):
    """A 'Normal Summon X' followed by 'Set X in M-n' with nothing else
    done in between is a summon taken back into a set."""
    for i, e in enumerate(events):
        if e.kind != "summon":
            continue
        for f in events[i + 1:i + 8]:
            if f.user != e.user:
                continue
            if f.is_command:
                break
            if f.kind == "set_result" and f.name == e.name:
                e.kind = "mset"
                f.consumed = True
                break
    last_attack = None
    for e in events:
        if e.kind in ("attack", "attack_direct"):
            key = (e.user, e.kind, e.name, e.target_name, e.target_seq)
            if key == last_attack:
                e.consumed = True  # the same declaration clicked again
            last_attack = key
        elif e.is_command:
            last_attack = None
    for i, e in enumerate(events):
        if e.consumed or e.kind not in ("summon", "mset", "sset", "ss_hand"):
            continue
        for f in events[i + 1:i + 8]:
            if f.user != e.user:
                continue
            if f.is_command:
                break
            if f.kind in ("to_hand", "to_top") and f.name == e.name \
                    and f.src in ("mzone", "szone"):
                e.consumed = True
                f.consumed = True
                break


# ---------------------------------------------------------------------------
# Deck construction
# ---------------------------------------------------------------------------

class Names:
    """Card name -> engine code, via the passcodes the replay carries."""

    def __init__(self, pool, data):
        self.pool = pool
        self.serial = {}
        for p in data["plays"]:
            cards = [p.get("card")] + list(p.get("cards") or [])
            for c in cards:
                if isinstance(c, dict) and c.get("name") and c.get(
                        "serial_number"):
                    self.serial.setdefault(c["name"], int(c["serial_number"]))
        self.cache = {}

    def code(self, name):
        if name is None:
            return None
        if name in self.cache:
            return self.cache[name]
        code = None
        sn = self.serial.get(name)
        if sn:
            code = self.pool.to_goat_id(sn)
        if code is None:
            try:
                code = self.pool.resolve(name)
            except KeyError:
                code = None
        self.cache[name] = code
        return code

    def canon(self, code):
        return self.pool.to_goat_id(code) or code


def build_decks(game, names, match_games):
    """(main bottom->top, extra) per user, plus diagnostics.

    Positional cards (opening hand, draws, mills) go on top in logged
    order; cards that left the deck by search sit underneath them; the rest
    is filler that is never reached."""
    out = {}
    notes = {}
    filler = names.code(FILLER)
    for user in game.users:
        evs = [e for e in game.events if e.user == user]
        opening = list(game.opening.get(user, []))
        entered_hand = set()
        if not game.has_opening:
            # game 1: the opening hand is only known as it gets played.
            # Walk the log keeping a count of cards known to be in hand;
            # a hand play with no known copy came from the opening hand.
            from collections import Counter
            known = Counter()
            drawn = []
            for e in game.events:
                if e.user == user and e.kind in ("draw", "to_hand") \
                        and e.name:
                    known[e.name] += 1
                elif e.user != user and e.kind == "target" and e.opp \
                        and e.name:
                    if known[e.name] == 0:
                        drawn.append(e.name)
                        known[e.name] += 1
                elif e.user == user and e.src == "hand" and e.name \
                        and e.kind in ("summon", "mset", "sset", "activate",
                                       "ss_hand", "to_gy", "to_top",
                                       "banish", "declare"):
                    if known[e.name] > 0:
                        known[e.name] -= 1
                    else:
                        drawn.append(e.name)
            # size it from the first '(n/m)' annotation: m = hand size
            # before that play = opening + draws so far - plays so far
            size = 5
            n_in = n_out = 0
            for e in evs:
                if e.kind in ("draw", "to_hand"):
                    n_in += 1
                elif e.src == "hand" and e.kind in (
                        "summon", "mset", "sset", "activate", "ss_hand",
                        "to_gy", "to_top", "banish"):
                    if e.hand_size is not None:
                        size = e.hand_size - n_in + n_out
                        break
                    n_out += 1
            size = max(0, min(size, 7))
            opening = drawn[:size]
            while len(opening) < size:
                opening.append(FILLER)
        # Trap Dustshoot shuffles the returned card into the deck; under
        # the (patched) pseudo-shuffle it sinks to the bottom, so a later
        # redraw is served by a second copy placed in the logged order
        draws = [e.name for e in evs if e.kind in ("draw", "mill")
                 or (e.kind == "banish" and e.src == "deck")]
        searched = [e.name for e in evs
                    if e.src == "deck" and e.kind in ("to_hand", "ss",
                                                      "to_gy")]
        extra = []
        for g in match_games:
            for e in g.events:
                if e.user == user and e.src == "extra" and e.name \
                        and e.name not in extra:
                    extra.append(e.name)
        known = opening + draws + searched
        codes = [names.code(n) for n in known]
        missing = [n for n, c in zip(known, codes) if c is None]
        codes = [c for c in codes if c is not None]
        # pad the opening hand to 5 with filler (game 1 only)
        hand_codes = [names.code(n) for n in opening]
        hand_codes = [c for c in hand_codes if c is not None]
        while len(hand_codes) < min(len(opening), 5) or len(hand_codes) < 5:
            hand_codes.append(filler)
        draw_codes = [names.code(n) for n in draws]
        draw_codes = [c for c in draw_codes if c is not None]
        search_codes = [names.code(n) for n in searched]
        search_codes = [c for c in search_codes if c is not None]
        total = 40
        n_fill = max(0, total - len(hand_codes) - len(draw_codes)
                     - len(search_codes))
        main = [filler] * n_fill + search_codes + list(reversed(draw_codes)) \
            + list(reversed(hand_codes))
        extra_codes = [names.code(n) for n in extra]
        extra_codes = [c for c in extra_codes if c is not None]
        out[user] = (main, extra_codes)
        notes[user] = dict(opening=len(opening), draws=len(draws),
                           searched=len(searched), extra=len(extra_codes),
                           missing=missing)
    return out, notes


# ---------------------------------------------------------------------------
# Engine driver
# ---------------------------------------------------------------------------

LOC = {"hand": LOCATION_HAND, "mzone": LOCATION_MZONE, "szone": LOCATION_SZONE,
       "grave": LOCATION_GRAVE, "deck": LOCATION_DECK, "extra": LOCATION_EXTRA,
       "removed": LOCATION_REMOVED}


class Diverged(Exception):
    pass


class Reconstructor:
    def __init__(self, core, pool, vocab, verbose=False):
        self.core, self.pool, self.vocab = core, pool, vocab
        self.verbose = verbose
        self.stats = {}

    def log(self, *a):
        if self.verbose:
            print("   ", *a, flush=True)

    # -- event stream helpers ---------------------------------------------

    def _advance(self):
        ev = self.events
        while self.cursor < len(ev) and (ev[self.cursor].consumed
                                         or not ev[self.cursor].is_command):
            self.cursor += 1

    def next_command(self, player):
        """The player's next unconsumed command if no other player's
        command precedes it, else None. Phase commands the engine has
        already carried out (a logged 'End turn' after the turn changed,
        'Enter BP' when the battle phase is on) are dropped on the way."""
        while True:
            self._advance()
            if self.cursor >= len(self.events):
                return None
            e = self.events[self.cursor]
            if self.stale(e):
                self.consume(e)
                continue
            return e if e.user == self.users[player] else None

    def stale(self, e):
        duel = self.duel
        if e.kind in ("to_atk", "to_def") and e.user in self.users \
                and self.users.index(e.user) != duel.turn_player:
            return True
        if e.kind not in ("ep", "end_turn", "bp", "m2"):
            return False
        if e.idx < self.turn_start_idx:
            return True  # a phase move from a turn the engine has finished
        owner = self.users.index(e.user) if e.user in self.users else -1
        if owner != duel.turn_player:
            return False
        phase = duel.phase
        if e.kind == "ep" and phase & 0x200:
            return True
        if e.kind == "bp" and phase & 0x198:
            return True
        if e.kind == "m2" and phase & 0x300:
            return True
        return False

    def redo_phase(self, req, player):
        """A chain activated in the 'leaving this phase' window puts the
        engine back into the phase; the log moved on. Repeat the move."""
        last = self.last_cmd_ev.get(self.users[player])
        if last is None or self.last_cmd_turn.get(self.users[player]) \
                != self.duel.turn:
            return None
        idle = isinstance(req, M.SelectIdleCmd)
        if last.kind in ("ep", "end_turn"):
            if idle and req.to_ep:
                return req.encode((7, 0))
            if not idle and req.to_ep:
                return req.encode((3, 0))
        if last.kind == "bp" and idle and req.to_bp:
            return req.encode((6, 0))
        if last.kind == "m2" and not idle and req.to_m2:
            return req.encode((2, 0))
        return None

    def skip_blocked(self, player):
        """When the opponent's activation/declare sits ahead of the acting
        player's next command, return that command anyway (the engine
        offers the opponent their window right after it)."""
        user = self.users[player]
        for e in self.events[self.cursor:]:
            if e.consumed or not e.is_command or self.stale(e):
                continue
            if e.user == user:
                self.stats["reordered"] = self.stats.get("reordered", 0) + 1
                return e
            if e.kind not in ("activate", "declare"):
                return None
        return None

    def consume(self, e):
        e.consumed = True
        self.last_consumed = e
        if e.kind == "activate":
            for f in self.events[e.idx + 1:e.idx + 5]:
                if f.consumed or f.user != e.user:
                    continue
                if f.kind == "declare" and f.name == e.name:
                    f.consumed = True
                break
        if e.is_command:
            self.last_cmd[e.user] = e.idx
            self.last_cmd_ev[e.user] = e
            self.last_cmd_turn[e.user] = self.duel.turn
        self._advance()

    def window(self, player, include_own_commands=False):
        """Result events the player's pending selection may refer to:
        this player's unconsumed results since their last command, up to
        the next unconsumed command of either player."""
        user = self.users[player]
        start = self.last_cmd.get(user, -1) + 1
        out = []
        for e in self.events[start:]:
            if e.consumed:
                continue
            if e.is_command:
                if include_own_commands and e.user == user \
                        and e.kind == "declare":
                    out.append(e)
                    continue
                if e.idx >= self.cursor:
                    break
                continue
            if e.user == user:
                out.append(e)
        return out

    def near(self, player, n=12):
        """Upcoming events (any user) until the next command not owned by
        the player, capped."""
        user = self.users[player]
        out = []
        start = min(self.cursor, max(self.last_cmd.get(user, -1) + 1,
                                     self.turn_start_idx))
        for e in self.events[start:]:
            if e.consumed:
                continue
            if e.is_command and e.user != user and e.idx >= self.cursor \
                    and not self.stale(e):
                break
            if e.user != user or e.kind in NOISE:
                continue
            out.append(e)
            if len(out) >= n:
                break
        return out

    # -- card matching ----------------------------------------------------

    def same(self, code, name):
        c = self.names.code(name)
        return c is not None and self.names.canon(code) == self.names.canon(c)

    def owner_of(self, e):
        """Whose card a 'Pointed at X' refers to: the user of the next
        result that moves or flips that card, else the pointer's opponent
        for 'opponent's hand'."""
        if e.opp:
            return 1 - self.users.index(e.user)
        for f in self.events[e.idx + 1:e.idx + 6]:
            if f.name == e.name and f.kind in (
                    "set_result", "to_gy", "banish", "flip", "move",
                    "to_hand", "to_top", "to_deck", "to_ed", "ss") \
                    and f.user in self.users:
                return self.users.index(f.user)
        return None

    def match_entry(self, entries, e, player=None, loc=None, strict=False):
        """Index of the entry naming e's card (and location if known;
        with strict the location must match)."""
        want_loc = LOC.get(loc if loc is not None else e.src)
        owner = self.owner_of(e) if e.kind == "target" else None
        if owner is not None:
            owned = [(i, ent) for i, ent in enumerate(entries)
                     if ent.controller == owner
                     and self.same(ent.code, e.name)]
            if owned:
                for i, ent in owned:
                    if want_loc is None or ent.location == want_loc:
                        return i
                return owned[0][0]
        best = None
        for i, ent in enumerate(entries):
            if not self.same(ent.code, e.name):
                continue
            if want_loc and ent.location != want_loc:
                if best is None and not strict:
                    best = i
                continue
            if e.src_seq is not None and ent.location == want_loc \
                    and ent.sequence == e.src_seq:
                return i
            if best is None or entries[best].location != want_loc:
                best = i
        return best

    # -- prompt handlers ----------------------------------------------------

    def handle(self, duel, req):
        h = getattr(self, "h_" + type(req).__name__, None)
        if h is None:
            return self.fallback(req, "unhandled")
        return h(duel, req)

    def fallback(self, req, why):
        self.stats[why] = self.stats.get(why, 0) + 1
        self.unsure += 1
        self.log("fallback", why, type(req).__name__)
        try:
            return req.sample_response(self.rng)
        except Exception:
            return None

    def idle_or_battle(self, duel, req):
        p = req.player
        self.pending_attack = None
        # an effect whose only visible trace is its cost: a card discarded
        # from hand (Thunder Dragon) or banished from the graveyard with
        # no summon behind it, when the engine offers that card's effect
        if isinstance(req, M.SelectIdleCmd):
            for e in self.window(p):
                if e.idx < self.turn_start_idx:
                    continue  # a discard from an earlier turn
                if e.kind == "to_gy" and e.src == "hand" and e.name:
                    i = self.match_entry(req.activatable, e, loc="hand")
                    if i is not None:
                        e.consumed = True
                        self.log("hand-cost activation", e.name)
                        return req.encode((5, i))
        while True:
            e = self.next_command(p)
            if e is None:
                # the other player's command is pending in a phase where
                # only we can act: a trap they clicked in our main phase
                # gets its chance at the next window, after our next move
                e = self.skip_blocked(p)
                if e is None:
                    r = self.redo_phase(req, p)
                    if r is not None:
                        return r
                    raise Diverged("no command for the acting player")
            r = self.match_idle(duel, req, e)
            if r == "skip":
                self.consume(e)
                continue
            if r is not None:
                self.check_hand(req, e)
                self.consume(e)
                return r
            r = self.redo_phase(req, p)
            if r is not None:
                return r
            if e.kind in ("declare", "ss_hand", "to_atk", "to_def",
                          "flip_summon"):
                # a trigger the engine resolved on its own, a summon that
                # was an effect's result, or a position change the engine
                # did not offer: skip it
                self.stats["skipped_" + e.kind] = \
                    self.stats.get("skipped_" + e.kind, 0) + 1
                self.log("skip", e.kind, e.name)
                self.consume(e)
                continue
            raise Diverged(f"{e.kind} {e.name!r} not offered")

    def h_SelectIdleCmd(self, duel, req):
        return self.idle_or_battle(duel, req)

    def h_SelectBattleCmd(self, duel, req):
        return self.idle_or_battle(duel, req)

    def match_idle(self, duel, req, e):
        idle = isinstance(req, M.SelectIdleCmd)
        if idle:
            if e.kind == "summon":
                i = self.match_entry(req.summonable, e, loc="hand")
                return None if i is None else req.encode((0, i))
            if e.kind == "ss_hand":
                i = self.match_entry(req.spsummonable, e, loc="hand")
                return None if i is None else req.encode((1, i))
            if e.kind in ("flip_summon", "to_atk", "to_def"):
                i = self.match_entry(req.repositionable, e, loc="mzone")
                if i is not None and e.kind != "flip_summon":
                    ent = req.repositionable[i]
                    cur = _mzone_positions(duel).get((ent.controller,
                                                      ent.sequence), 0)
                    want = 0x1 if e.kind == "to_atk" else 0x4
                    if cur & want:
                        return "skip"
                return None if i is None else req.encode((2, i))
            if e.kind == "mset":
                i = self.match_entry(req.msetable, e, loc="hand")
                return None if i is None else req.encode((3, i))
            if e.kind == "sset":
                i = self.match_entry(req.ssetable, e, loc="hand")
                return None if i is None else req.encode((4, i))
            if e.kind in ("activate", "declare"):
                i = self.match_entry(req.activatable, e)
                return None if i is None else req.encode((5, i))
            if e.kind == "bp":
                return req.encode((6, 0)) if req.to_bp else None
            if e.kind in ("ep", "end_turn"):
                return req.encode((7, 0)) if req.to_ep else None
            if e.kind == "m2":
                return None
        else:
            if e.kind in ("activate", "declare"):
                i = self.match_entry(req.activatable, e)
                return None if i is None else req.encode((0, i))
            if e.kind in ("attack", "attack_direct"):
                i = self.match_entry(req.attackable, e, loc="mzone")
                if i is None:
                    return None
                self.pending_attack = e
                return req.encode((1, i))
            if e.kind == "m2":
                return req.encode((2, 0)) if req.to_m2 else None
            if e.kind in ("ep", "end_turn"):
                return req.encode((3, 0)) if req.to_ep else None
            if e.kind == "bp":
                return None
        return None

    def h_SelectChain(self, duel, req):
        p = req.player
        e = self.next_command(p)
        if e is not None and e.kind in ("activate", "declare") and req.chains:
            i = self.match_entry(req.chains, e)
            if i is not None:
                self.consume(e)
                return req.encode(i)
        if req.chains and not req.forced:
            # Sinister Serpent coming back, a trigger with no 'declare':
            # the result names the card before anyone's next command
            for e in self.near(p):
                if e.user != self.users[p] or e.name is None:
                    continue
                if e.kind in ("to_hand", "ss") and e.src in ("grave",
                                                             "removed"):
                    i = self.match_entry(req.chains, e, strict=True)
                    if i is not None:
                        return req.encode(i)
        if req.forced:
            return req.encode(0)
        return req.encode(None)

    def h_SelectYesNo(self, duel, req):
        p = req.player
        near = self.near(p)
        if req.card is not None:
            for e in near:
                if e.user == self.users[p] and e.kind == "declare" \
                        and self.same(req.card.code, e.name):
                    self.consume(e)
                    return req.encode(True)
            # self-returning / self-drawing optional effects without a
            # declare: a result naming the card in the same breath
            for e in near[:4]:
                if e.user == self.users[p] and e.name \
                        and e.kind in ("to_hand", "ss", "draw") \
                        and self.same(req.card.code, e.name):
                    return req.encode(True)
            for e in near[:4]:
                if e.is_command:
                    break
                if e.kind in ("ss", "to_hand", "draw", "mill", "target") \
                        and e.src in ("deck", "grave", "extra", "removed",
                                      "hand", None):
                    return req.encode(True)
            return req.encode(False)
        # plain yes/no (no card): yes when the next thing that happens is
        # a result for this player, no when they simply move on
        for e in near:
            if e.user == self.users[p]:
                return req.encode(not e.is_command)
        return req.encode(False)

    def h_SelectOption(self, duel, req):
        self.stats["option_default"] = self.stats.get("option_default", 0) + 1
        return req.encode(0)

    def h_SelectPosition(self, duel, req):
        pos = None
        last = self.last_consumed
        if last is not None and last.pos and last.name \
                and self.same(req.code, last.name):
            pos = last.pos
        for e in ([] if pos else self.near(req.player)):
            if e.kind in ("ss", "ss_hand", "summon") and e.pos \
                    and self.same(req.code, e.name):
                pos = e.pos
                break
        want = 0x1 if pos != "DEF" else 0x4
        if req.positions & want:
            return req.encode(want)
        for c in (0x1, 0x4, 0x2, 0x8):
            if req.positions & c:
                return req.encode(c)
        return req.encode(0x1)

    def h_SelectPlace(self, duel, req):
        places = req.free_places()
        if not places:
            return self.fallback(req, "no_place")
        return req.encode(places[:req.count])

    def _select(self, duel, req, cards, lo, hi):
        """Pick up to hi entries named by this player's pending results."""
        p = req.player
        chosen = []
        used = set()
        pending = self.pending_attack
        if pending is not None and isinstance(req, M.SelectCard):
            # attack target
            self.pending_attack = None
            if pending.kind == "attack":
                for i, c in enumerate(cards):
                    if c.location == LOCATION_MZONE and (
                            (pending.target_set and c.sequence
                             == pending.target_seq)
                            or (pending.target_name
                                and self.same(c.code, pending.target_name))):
                        return [i]
                for i, c in enumerate(cards):
                    if pending.target_set and c.position & 0xA:
                        return [i]
                if pending.target_name:
                    raise Diverged("attack target not offered")
        win = self.window(p, include_own_commands=True)
        for e in win:
            if e.kind == "declare":
                continue
            if e.name is None or e.kind not in (
                    "to_gy", "banish", "target", "to_hand", "ss", "to_top",
                    "to_bottom", "to_deck", "to_ed", "flip", "set_result",
                    "reveal", "mill"):
                continue
            i = self.match_entry([c if k not in used else M.CardEntry(0, 0, 0, 0)
                                  for k, c in enumerate(cards)], e)
            if i is None:
                continue
            chosen.append(i)
            used.add(i)
            e.consumed = True
            if len(chosen) >= hi:
                break
        return chosen

    def h_SelectCard(self, duel, req):
        chosen = self._select(duel, req, req.cards, req.min, req.max)
        if len(chosen) >= max(req.min, 1) or (len(chosen) and req.min == 0):
            return req.encode(chosen[:max(req.max, 1)])
        if not chosen and req.cancelable and req.min == 0:
            return req.encode_cancel()
        if len(req.cards) == 1 and req.min <= 1:
            return req.encode([0])
        self.stats["select_guess"] = self.stats.get("select_guess", 0) + 1
        self.unsure += 1
        need = max(req.min, 1)
        rest = [i for i in range(len(req.cards)) if i not in chosen]
        return req.encode((chosen + rest)[:need])

    def h_SelectTribute(self, duel, req):
        chosen = self._select(duel, req, req.cards, req.min, req.max)
        if chosen:
            return req.encode(chosen[:req.max])
        return self.fallback(req, "tribute_guess")

    def h_SelectUnselectCard(self, duel, req):
        p = req.player
        win = self.window(p, include_own_commands=True)
        for e in win:
            if e.kind == "declare" or e.name is None:
                continue
            if e.kind not in ("to_gy", "banish", "target", "to_hand",
                              "to_top", "to_deck", "reveal"):
                continue
            i = self.match_entry(req.selectable, e)
            if i is not None:
                e.consumed = True
                return req.encode(i)
        if req.finishable:
            return req.encode(None)
        if req.selectable:
            self.stats["unselect_guess"] = self.stats.get(
                "unselect_guess", 0) + 1
            return req.encode(0)
        return req.encode(None)

    def h_SelectSum(self, duel, req):
        chosen = self._select(duel, req, req.cards, req.min, req.max)
        sols = req.solutions(limit=64)
        for s in sols:
            if set(chosen) <= set(s):
                return req.encode(s)
        return self.fallback(req, "sum_guess")

    def h_AnnounceBits(self, duel, req):
        """Tribe-Infecting Virus, DNA Surgery...: pick the type (or
        attribute) of the monsters that leave the field next."""
        key = "race" if req.wide else "attribute"
        votes = {}
        start = self.last_cmd.get(self.users[req.player], -1) + 1
        for e in self.events[start:start + 24]:
            if e.consumed or e.kind not in ("to_gy", "banish"):
                if e.is_command and e.user != self.users[req.player] \
                        and e.idx >= self.cursor:
                    break
                continue
            if e.src != "mzone" or e.name is None:
                continue
            code = self.names.code(e.name)
            row = self.core.db.cards.get(code) if code else None
            if row:
                votes[row[key]] = votes.get(row[key], 0) + 1
        for bits in sorted(votes, key=votes.get, reverse=True):
            if bits & req.available == bits and bits:
                return req.encode(bits)
        return self.fallback(req, "announce_bits_guess")

    def h_SortCard(self, duel, req):
        return req.encode(None)

    def h_AnnounceCard(self, duel, req):
        # Mind Crush: the declared name is what the opponent then discards
        p = req.player
        start = self.last_cmd.get(self.users[p], -1) + 1
        for e in self.events[start:start + 16]:
            if e.user != self.users[p] and e.kind == "to_gy" \
                    and e.src == "hand" and e.name:
                c = self.names.code(e.name)
                if c:
                    return req.encode(c)
        for e in self.events[start:start + 16]:
            if e.kind == "chat" and e.name:
                c = self.names.code(e.name)
                if c:
                    return req.encode(c)
        return self.fallback(req, "announce_guess")

    # -- consistency checks -----------------------------------------------

    def check(self, duel, req, players):
        """LP and hand size against the log at a main/battle prompt. LP is
        only compared in main phases: players log battle damage before or
        after the attack clicks as they please."""
        for pid, user in enumerate(self.users):
            if not isinstance(req, M.SelectIdleCmd):
                break
            last = None
            for e in self.events[:self.cursor]:
                if e.kind == "lp" and e.user == user and e.life is not None:
                    last = e.life
            if last is not None and players[pid].lp != last:
                if abs(players[pid].lp - last) > 2500:
                    raise Diverged(f"LP {user}: engine {players[pid].lp} "
                                   f"log {last}")
                self.stats["lp_mismatch"] = self.stats.get("lp_mismatch", 0) + 1

    def check_hand(self, req, e):
        """The '(n/m)' of a hand play is the hand size before it."""
        if e.hand_size is None or e.src != "hand":
            return
        n = len(self.players[req.player].hand)
        if n != e.hand_size:
            raise Diverged(f"hand size {self.users[req.player]}: engine"
                           f" {n} log {e.hand_size} at {e.kind} {e.name}")

    def anchor_turn(self, duel):
        """On a new engine turn, find the log's marker for it (the turn
        player's 'Start turn', or their first draw) so phase commands
        logged before it count as done."""
        if duel.turn == self.engine_turn:
            return
        self.engine_turn = duel.turn
        user = self.users[duel.turn_player]
        lo = self.turn_start_idx
        for e in self.events[lo:]:
            if e.user != user or e.consumed:
                continue
            if e.kind in ("start_turn", "draw", "sp", "m1"):
                if e.idx > self.turn_start_idx or self.turn_start_idx == 0:
                    self.turn_start_idx = e.idx
                    if e.kind == "start_turn":
                        e.consumed = True
                break

    def consume_engine_events(self, duel, start):
        """Triggers the engine resolved without asking (a mandatory
        Sangan, a forced chain) consume the matching logged declare."""
        self.anchor_turn(duel)
        for info in duel.events[start:]:
            if info.get("msg") == "draw":
                user = self.users[info["player"]]
                n = len(info["cards"])
                lo = min(self.cursor, self.turn_start_idx)
                for e in self.events[lo:]:
                    if n == 0:
                        break
                    if e.user == user and not e.consumed \
                            and e.kind == "draw":
                        e.consumed = True
                        n -= 1
                continue
            if info.get("msg") != "chaining":
                continue
            code = info["code"]
            owner = info["loc"][0]
            user = self.users[owner]
            last = self.last_consumed
            if last is not None and last.user == user and last.name \
                    and self.same(code, last.name):
                continue  # this activation was the prompt's own answer
            for e in self.events[self.cursor:self.cursor + 30]:
                if e.consumed:
                    continue
                if e.is_command and e.user != user:
                    break
                if e.user == user and e.kind == "declare" \
                        and self.same(code, e.name):
                    self.consume(e)
                    break

    def trace(self, duel, req):
        print(f"    -- divergence at turn {duel.turn} phase {duel.phase:#x} "
              f"turn_player {duel.turn_player} prompt "
              f"{type(req).__name__ if req else None} for "
              f"p{getattr(req, 'player', '?')}; cursor {self.cursor}")
        if req is not None:
            for attr in ("summonable", "spsummonable", "repositionable",
                         "msetable", "ssetable", "activatable",
                         "attackable", "chains", "cards"):
                lst = getattr(req, attr, None)
                if lst:
                    print(f"       {attr}: "
                          + ", ".join(f"{self.core.db.name(c.code)}@{c.location}"
                                      for c in lst))
        players = snapshot(duel)
        for pid, pl in enumerate(players):
            nm = self.core.db.name
            print(f"       p{pid} {self.users[pid]} lp {pl.lp} hand "
                  f"{[nm(c.code) for c in pl.hand]} m "
                  f"{[f'{nm(c.code)}/{c.position:#x}' if c else '-' for c in pl.mzone[:5]]} s "
                  f"{[nm(c.code) if c else '-' for c in pl.szone[:5]]} gy "
                  f"{[nm(c.code) for c in pl.grave]}")
        lo = max(0, self.cursor - 14)
        for e in self.events[lo:self.cursor + 6]:
            if e.kind in ("view", "noise", "chat", "shuffle_hand"):
                continue
            print(f"       {'x' if e.consumed else ' '} {e.idx} {e.user} "
                  f"{e.kind} {e.name!r} src={e.src} hs={e.hand_size} "
                  f"{'CMD' if e.is_command else ''}")

    # -- one game -------------------------------------------------------------

    def run_game(self, game, names, decks):
        self.names = names
        self.events = game.events
        self.users = game.users
        self.cursor = 0
        self.last_cmd = {}
        self.last_cmd_ev = {}
        self.last_cmd_turn = {}
        self.turn_start_idx = 0
        self.engine_turn = 0
        self.pending_attack = None
        self.last_consumed = None
        self.unsure = 0
        self.stats = {}
        seed_bytes = hashlib.blake2b(
            f"{game.match_id}:{game.number}".encode(), digest_size=32).digest()
        seed4 = [int.from_bytes(seed_bytes[i * 8:(i + 1) * 8], "little") or 1
                 for i in range(4)]
        self.rng = random.Random(seed4[0])
        flags = DUEL_MODE_GOAT | DUEL_PSEUDO_SHUFFLE
        d0, d1 = decks[self.users[0]], decks[self.users[1]]
        duel = Duel(self.core, d0, d1, flags=flags, _seed4=seed4)
        self.duel = duel
        samples = []
        verified = 0          # samples up to the last passed check
        prompts = 0
        seen_raw = {}
        reason = "end"
        last_events = 0
        try:
            while True:
                req = duel.next_request()
                self.consume_engine_events(duel, last_events)
                last_events = len(duel.events)
                if req is None:
                    break
                prompts += 1
                if prompts > 4000:
                    raise Diverged("prompt cap")
                raw = duel._last_raw
                seen_raw[raw] = seen_raw.get(raw, 0) + 1
                if seen_raw[raw] > 20:
                    raise Diverged("repeated prompt")
                loser_ev = next((e for e in self.events
                                 if e.kind == "defeat"), None)
                if loser_ev is not None and all(
                        e.consumed or not e.is_command
                        for e in self.events[self.cursor:loser_ev.idx]):
                    reason = "defeat"
                    break
                players = snapshot(duel)
                self.players = players
                if isinstance(req, (M.SelectIdleCmd, M.SelectBattleCmd)):
                    self.check(duel, req, players)
                    verified = len(samples)
                response = self.handle(duel, req)
                if response is None:
                    raise Diverged("no response")
                try:
                    cands = candidate_responses(req, self.rng, cap=11,
                                                duel=duel)
                except NotImplementedError:
                    cands = [response]
                pos = _mzone_positions(duel) if isinstance(
                    req, M.SelectIdleCmd) and req.repositionable else None
                sig = candidate_signature(req, response, duel, pos)
                for c in cands:
                    if candidate_signature(req, c, duel, pos) == sig:
                        response = c
                        break
                else:
                    cands.append(response)
                if len(cands) > 1:
                    cards, glob = encode_state(duel, self.vocab, req.player,
                                               players)
                    acts = encode_actions(req, cands, self.vocab)
                    policy = np.zeros(len(cands), dtype=np.float32)
                    policy[cands.index(response)] = 1.0
                    heur = math.tanh(heuristic_eval(players, req.player))
                    samples.append(dict(
                        game_seed=seed4[0] & 0x7FFFFFFFFFFFFFFF,
                        nresp=len(duel.responses), cards=cards, glob=glob,
                        actions=acts, policy=policy, has_policy=True,
                        player=req.player, heuristic=heur, turn=duel.turn,
                        kind=type(req).__name__))
                if self.verbose:
                    extra = ""
                    nm = self.core.db.name
                    if isinstance(req, M.SelectChain) and req.chains:
                        extra = " chains=" + ",".join(
                            f"{nm(c.code)}@{c.location}" for c in req.chains)
                    elif isinstance(req, M.SelectIdleCmd):
                        extra = " act=" + ",".join(
                            f"{nm(c.code)}@{c.location}" for c in req.activatable) \
                            + " sp=" + ",".join(nm(c.code) for c in req.spsummonable)
                    elif isinstance(req, M.SelectYesNo) and req.card:
                        extra = f" card={nm(req.card.code)} near=" + ",".join(
                            f"{e.idx}:{e.kind}:{e.name}" for e in self.near(req.player)[:4])
                    elif isinstance(req, (M.SelectCard, M.SelectTribute,
                                          M.SelectUnselectCard)):
                        lst = getattr(req, "cards", None) or req.selectable
                        extra = f" hint={duel.last_select_hint} cards=" + ",".join(
                            f"{nm(c.code)}@{c.location}" for c in lst[:8])
                    self.log(f"t{duel.turn} p{req.player} "
                             f"{type(req).__name__} -> {response.hex()} "
                             f"({len(cands)} cands) cur={self.cursor}{extra}")
                duel.respond(response)
        except (Diverged, DuelError) as ex:
            reason = f"diverged: {ex}"
            samples = samples[:verified]
            if self.verbose:
                self.trace(duel, req if 'req' in dir() else None)
        # outcome
        players = snapshot(duel)
        lp = (players[0].lp, players[1].lp)
        if duel.winner is not None:
            winner = duel.winner
        elif game.loser in self.users:
            winner = 1 - self.users.index(game.loser)
        else:
            winner = 2
        turns = duel.turn
        responses = [r.hex() for r in duel.responses]
        duel.close()
        z0 = terminal_value(winner)
        margin0 = max(-1.0, min(1.0, (lp[0] - lp[1]) / 8000.0))
        for s in samples:
            sign = 1.0 if s["player"] == 0 else -1.0
            z = z0 * sign
            s["z"] = np.float32(z)
            s["residual"] = np.float32(z - s["heuristic"])
            s["root_q"] = np.float32(z)
            s["wdl"] = np.int8(2 if z > 0 else (1 if z == 0 else 0))
            s["margin"] = np.float32(margin0 * sign)
        n_cmd = sum(1 for e in self.events if e.is_command)
        n_done = sum(1 for e in self.events if e.is_command and e.consumed)
        info = dict(match=game.match_id, game=game.number, users=self.users,
                    winner=winner, turns=turns, lp=lp, prompts=prompts,
                    samples=len(samples), reason=reason,
                    commands=n_cmd, commands_done=n_done,
                    unsure=self.unsure, stats=self.stats,
                    game1=not game.has_opening,
                    seed4=seed4, decks_shuffled=[[list(m), list(e)]
                                                 for m, e in (d0, d1)],
                    flags=int(flags), lp0=8000, responses=responses)
        return samples, info


# ---------------------------------------------------------------------------

def load_replay(path):
    data = json.load(open(path))
    match_id = str(data.get("id") or data.get("duelId")
                   or os.path.basename(path).split(".")[0])
    return data, match_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out", default=os.path.join(ROOT, "data_dbook"))
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--only", type=int, default=0,
                    help="only this game number of each match")
    args = ap.parse_args()
    files = args.files or sorted(glob.glob(os.path.join(HERE, "replays",
                                                        "*.json")))
    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    vocab = Vocab(pool)
    rec = Reconstructor(core, pool, vocab, verbose=args.verbose)
    os.makedirs(args.out, exist_ok=True)
    total = dict(games=0, ok=0, samples=0, commands=0, done=0)
    for path in files:
        data, match_id = load_replay(path)
        if data.get("tag_duel"):
            print(f"{match_id}: tag duel, skipped")
            continue
        names = Names(pool, data)
        games = split_games(data, match_id)
        all_samples = []
        for game in games:
            if args.only and game.number != args.only:
                continue
            decks, notes = build_decks(game, names, games)
            samples, info = rec.run_game(game, names, decks)
            info["deck_notes"] = notes
            all_samples.extend(samples)
            total["games"] += 1
            total["ok"] += info["reason"] in ("end", "defeat")
            total["samples"] += len(samples)
            total["commands"] += info["commands"]
            total["done"] += info["commands_done"]
            print(f"{match_id} g{game.number} {info['users'][0]} vs "
                  f"{info['users'][1]}: {info['reason']}; commands "
                  f"{info['commands_done']}/{info['commands']}, turns "
                  f"{info['turns']}, samples {len(samples)}, unsure "
                  f"{info['unsure']}, winner {info['winner']}"
                  + (f", missing {[n for v in notes.values() for n in v['missing']]}"
                     if any(v["missing"] for v in notes.values()) else ""),
                  flush=True)
            with open(os.path.join(args.out, "games.jsonl"), "a") as f:
                f.write(json.dumps(info) + "\n")
        if all_samples:
            for s in all_samples:
                s.pop("kind", None)
            np.savez_compressed(os.path.join(args.out, f"{match_id}.npz"),
                                **pack(all_samples))
    print(f"games {total['games']}, complete {total['ok']}, commands "
          f"{total['done']}/{total['commands']}, samples {total['samples']}")


if __name__ == "__main__":
    main()
