"""A fuller play-by-play than render.Narrator, for players that read it.

Narrator leaves out what a duelist at the table sees plainly: which
monster attacked which, how the battle came out, what position a monster
moved to, whether a set card went to the monster row or the back row,
what a negation hit, which cards an effect revealed. GameLog adds those.
It follows card movement through the event stream so it can name the
cards in an attack, and it withholds what a seat may not know (the other
side's draws, face-down cards, cards moving between hidden places).

The lines Narrator already produced keep their wording: the replay
page's animations match on them.
"""
import struct

from .render import Narrator

POS_WORDS = {1: "face-up Attack Position", 2: "face-down Attack Position",
             4: "face-up Defense Position", 8: "face-down Defense Position"}
LOC_WORDS = {0x01: "Deck", 0x02: "hand", 0x04: "Monster Zone",
             0x08: "Spell/Trap Zone", 0x10: "Graveyard", 0x20: "banished pile",
             0x40: "Extra Deck"}


def _loc(buf, pos):
    """loc_info at pos: (controller, location, sequence, position)."""
    c, l, s, p = struct.unpack_from("<BBII", buf, pos)
    return (c, l, s, p), pos + 10


class GameLog:
    def __init__(self, db, p_names=("Player 0", "Player 1"), viewer=None):
        self.db = db
        self.p = p_names
        self.viewer = viewer
        self.base = Narrator(db, p_names=p_names)
        self.base.name = self.name
        self.where = {}  # (controller, location, sequence) -> code
        # graveyards and banished piles in order, to name a targeted card
        self.piles = {(p, l): [] for p in (0, 1) for l in (0x10, 0x20)}
        self.lines = []
        self._n = 0      # events consumed

    def name(self, code):
        return self.db.name(code) if code else "a card"

    def poss(self, player):
        return self.base.poss(player)

    def _card(self, loc, hide_facedown=True):
        """'Your Sangan' / "Opponent's face-down monster" for a field spot."""
        code = self.where.get(loc[:3])
        hidden = (hide_facedown and loc[3] & 0xA and self.viewer is not None
                  and loc[0] != self.viewer)
        if hidden or not code:
            what = "face-down monster" if loc[1] == 0x04 else "set card"
            return f"{self.poss(loc[0])} {what}"
        return f"{self.poss(loc[0])} {self.name(code)}"

    def feed(self, events):
        """Consume events[self._n:]; returns the new lines."""
        new = []
        for e in events[self._n:]:
            try:
                s = self._line(e)
            except Exception:
                s = None
            if s:
                new.extend(s if isinstance(s, list) else [s])
        self._n = len(events)
        self.lines.extend(new)
        return new

    def _line(self, e):
        if not isinstance(e, dict):
            return None
        m = e.get("msg")
        v = self.viewer
        if m == "move":
            frm, to = e["from"], e["to"]
            # two monsters trading places (Creature Swap) arrive as two
            # moves: the second must not erase what the first put there
            if self.where.get(frm[:3]) in (e["code"], None) or not frm[1] & 0x0C:
                self.where.pop(frm[:3], None)
            if to[1] & 0x0C:
                self.where[to[:3]] = e["code"]
            src = self.piles.get((frm[0], frm[1]))
            if src is not None and frm[1] != to[1] or (src is not None and frm[0] != to[0]):
                if frm[2] < len(src):
                    src.pop(frm[2])
            dst = self.piles.get((to[0], to[1]))
            if dst is not None and (frm[1] != to[1] or frm[0] != to[0]):
                dst.insert(min(to[2], len(dst)), e["code"])
            if v is not None and frm[0] != v and to[0] != v \
                    and to[1] in (0x01, 0x02) and frm[1] != to[1] \
                    and (frm[1] == 0x02 or (frm[1] & 0x0C and frm[3] & 0x0A)):
                src = LOC_WORDS.get(frm[1], "?")
                return (f"{self.poss(frm[0])} face-down card returns from the "
                        f"{src} to the {LOC_WORDS[to[1]]}" if frm[1] != 0x02 else
                        f"{self.p[frm[0]]} puts a card from hand into the Deck")
            if frm[1] == 0x02 and to[1] & 0x0C and to[3] & 0x0A \
                    and v is not None and to[0] != v:
                return None  # a set: the "set" event covers it without a name
            if frm[1] & 0x0C and to[1] & 0x0C and frm[0] != to[0]:
                return (f"{self.name(e['code'])} moves to {self.poss(to[0])} "
                        f"side of the field")
            return self.base.line(e, viewer=v)
        if m == "set":
            loc = e["loc"]
            kind = "a monster face-down" if loc[1] == 0x04 else \
                "a card in the Spell/Trap Zone"
            if v is None or loc[0] == v:
                return f"{self.p[loc[0]]} sets {self.name(e['code'])} ({kind.split(' ', 1)[1] if loc[1] == 0x04 else 'Spell/Trap Zone'})"
            return f"{self.p[loc[0]]} sets {kind}"
        if m == "pos_change":
            cur, prev = e["cur_pos"], e["prev_pos"]
            who = self.poss(e["controller"])
            if cur & 0xA and v is not None and e["controller"] != v and prev & 0xA:
                return None
            if e["location"] != 0x04:
                return None  # a set spell/trap turning up: its activation says so
            if prev & 0xA and not cur & 0xA:
                return (f"{who} {self.name(e['code'])} is flipped face-up "
                        f"({'Attack' if cur == 1 else 'Defense'} Position)")
            if cur & 0xA:
                return f"{who} {self.name(e['code'])} is turned face-down"
            return f"{who} {self.name(e['code'])} changes to {POS_WORDS.get(cur, '?')}"
        if m == "attack":
            atk, tgt = e["attacker"], e["target"]
            a = self._card(atk, hide_facedown=False)
            if tgt[1] == 0:
                return f"{a} attacks directly"
            return f"{a} attacks {self._card(tgt)}"
        if m == 111:  # MSG_BATTLE
            raw = e["raw"]
            atk, pos = _loc(raw, 0)
            aa, ad, abd = struct.unpack_from("<IIB", raw, pos)
            tgt, pos = _loc(raw, pos + 9)
            da, dd, dbd = struct.unpack_from("<IIB", raw, pos)
            a = self._card(atk, hide_facedown=False)
            if tgt[1] == 0:
                return f"Battle: {a} ({aa} ATK) hits directly"
            d = self._card(tgt, hide_facedown=False)
            dstat = f"{dd} DEF" if tgt[3] & 0xC else f"{da} ATK"
            out = [w for w, b in ((a, abd), (d, dbd)) if b]
            res = (" and ".join(out) + (" is" if len(out) == 1 else " are")
                   + " destroyed") if out else "neither monster is destroyed"
            return f"Battle: {a} ({aa} ATK) vs {d} ({dstat}): {res}"
        if m == 112:
            return "The attack is negated"
        if m in (75, 76):
            n = e["raw"][0]
            return (f"Chain link {n}'s activation is negated" if m == 75
                    else f"Chain link {n}'s effect is negated")
        if m == 83:  # MSG_BECOME_TARGET: what the last activation targets
            raw = e["raw"]
            (n,) = struct.unpack_from("<I", raw, 0)
            pos, out = 4, []
            for _ in range(n):
                loc, pos = _loc(raw, pos)
                if loc[1] & 0x0C:
                    zone = ("Monster Zone" if loc[1] == 0x04 else
                            "Spell/Trap Zone") + f" {loc[2] + 1}"
                    out.append(f"{self._card(loc)} ({zone})")
                else:
                    pile = self.piles.get((loc[0], loc[1]))
                    what = (self.name(pile[loc[2]]) if pile is not None
                            and loc[2] < len(pile) else "a card")
                    out.append(f"{what} in {self.poss(loc[0])} "
                               f"{LOC_WORDS.get(loc[1], '?')}")
            return "  targeting " + ", ".join(out) if out else None
        if m == 31:  # MSG_CONFIRM_CARDS: cards shown to one player
            raw = e["raw"]
            to = raw[0]
            (n,) = struct.unpack_from("<I", raw, 1)
            if v is not None and to != v:
                return None
            pos, groups = 5, {}
            for _ in range(n):
                code, c, l, _s = struct.unpack_from("<IBBI", raw, pos)
                pos += 10
                groups.setdefault((c, l), []).append(self.name(code))
            out = []
            for (c, l), names in groups.items():
                if v is not None and c == v:
                    continue  # the viewer's own cards: nothing learned
                out.append(f"Revealed to {self.p[to]} from {self.poss(c)} "
                           f"{LOC_WORDS.get(l, '?')}: {', '.join(names)}")
            return out or None
        return self.base.line(e, viewer=v)
