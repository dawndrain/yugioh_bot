"""Narration and structured recording of games, for spectating and the
replay viewer."""
from .state import snapshot

LOC_NAMES = {0x01: "deck", 0x02: "hand", 0x04: "field", 0x08: "backrow",
             0x10: "graveyard", 0x20: "banished", 0x40: "Extra Deck"}
PHASE_NAMES = {0x01: "Draw Phase", 0x02: "Standby Phase", 0x04: "Main Phase 1",
               0x08: "Battle Phase", 0x10: "Battle Step", 0x20: "Damage",
               0x40: "Damage Calc", 0x80: "Battle Phase", 0x100: "Main Phase 2",
               0x200: "End Phase"}


class Narrator:
    """Turns parsed info events into human sentences (omniscient view)."""

    def __init__(self, db, p_names=("Player 0", "Player 1")):
        self.db = db
        self.p = p_names

    def name(self, code):
        return self.db.name(code) if code else "a card"

    def poss(self, player):
        """Possessive: "Your" for a seat named You, else "Name's"."""
        n = self.p[player]
        return "Your" if n == "You" else f"{n}'s"

    def line(self, e, viewer=None):
        """viewer: a seat index for an honest view (the other seat's draws
        are not named); None narrates omnisciently."""
        if not isinstance(e, dict):
            return None
        m = e.get("msg")
        if m == "new_turn":
            return f"—— Turn: {self.p[e['player']]} ——"
        if m == "new_phase":
            return f"[{PHASE_NAMES.get(e['phase'], hex(e['phase']))}]"
        if m == "draw":
            if viewer is not None and e["player"] != viewer:
                n = len(e["cards"])
                return f"{self.p[e['player']]} draws {n} card{'s' if n != 1 else ''}"
            names = ", ".join(self.name(c) for c in e["cards"])
            return f"{self.p[e['player']]} draws {names}"
        if m == "summoning":
            return f"{self.p[e['loc'][0]]} summons {self.name(e['code'])}"
        if m == "spsummoning":
            return (f"{self.p[e['loc'][0]]} special summons "
                    f"{self.name(e['code'])}")
        if m == "flipsummoning":
            return (f"{self.p[e['loc'][0]]} flip summons "
                    f"{self.name(e['code'])}")
        if m == "set":
            return f"{self.p[e['loc'][0]]} sets a card"
        if m == "chaining":
            return (f"{self.p[e['loc'][0]]} activates {self.name(e['code'])}"
                    f" (chain link {e['chain_size']})")
        if m == "move":
            frm, to = e["from"], e["to"]
            if frm[1] == to[1] or frm[1] == 0:
                return None  # same zone, or a token appearing (summon msg covers it)
            frm_n = LOC_NAMES.get(frm[1], "?")
            to_n = LOC_NAMES.get(to[1], "?")
            if to[1] == 0x10:
                return (f"{self.name(e['code'])} goes to "
                        f"{self.poss(to[0])} graveyard")
            if frm[1] == 0x02 and to[1] & 0x0C:
                return None  # covered by summon/set messages
            return (f"{self.name(e['code'])}: {self.poss(frm[0])} {frm_n} → "
                    f"{self.poss(to[0])} {to_n}")
        if m == "attack":
            atk, tgt = e["attacker"], e["target"]
            if tgt[1] == 0:
                return f"{self.p[atk[0]]} attacks directly!"
            return f"{self.poss(atk[0])} monster attacks"
        if m == "pos_change":
            return f"{self.name(e['code'])} changes battle position"
        if m == "damage":
            return f"{self.p[e['player']]} takes {e['amount']} damage"
        if m == "recover":
            return f"{self.p[e['player']]} gains {e['amount']} LP"
        if m == "lp_update":
            return f"{self.poss(e['player'])} LP set to {e['amount']}"
        if m == "win":
            w = e["player"]
            why = {1: "by LP", 2: "by deck out"}.get(e["reason"], "")
            if w == 2:
                return "The duel ends in a DRAW"
            return f"★ {self.p[w]} WINS {why} ★"
        return None


def board_json(duel, db):
    """Compact full-information board state for the replay viewer."""
    players = snapshot(duel)
    out = []
    for p in players:
        out.append({
            "lp": p.lp,
            "hand": [c.code for c in p.hand if c],
            "mzone": [None if c is None else
                      {"c": c.code, "p": c.position, "a": c.attack,
                       "d": c.defense} for c in p.mzone[:7]],  # 5, 6: EMZ
            "szone": [None if c is None else
                      {"c": c.code, "p": c.position} for c in p.szone[:5]],
            "grave": [c.code for c in p.grave if c],
            "removed": [c.code for c in p.removed if c],
            "deck": len(p.deck),
            "extra": len(p.extra),
            "xd": [c.code for c in p.extra if c],
            "field": (None if len(p.szone) < 6 or p.szone[5] is None else
                      {"c": p.szone[5].code, "p": p.szone[5].position}),
        })
    return out
