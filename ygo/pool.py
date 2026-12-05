"""Format-agnostic deck loading for cross-format games.

GoatPool restricts decks to the goat whitelist. CardPool accepts any card
the database knows, so a 2005 deck can sit across from a 2009 one. Both
decks play under one rule set (the goat duel mode: first-turn draw,
ignition priority, old battle steps), which is the rule set every format
up to 2011 actually used.

Card text follows the era: with pre_errata=True (the default) a passcode
whose card has a "(Pre-Errata)" entry in the database is swapped for it,
so Crush Card Virus, Brain Control, Sangan, Goyo Guardian and the like
play as they were printed at the time. Alt-art passcodes missing from the
database resolve to a neighbouring id with a name.
"""
import os
import re

from .ocgcore import CardDatabase

_SUFFIX = re.compile(r"\s*\((pre-errata|goat)\)\s*$", re.I)


def base_name(name):
    return _SUFFIX.sub("", name.strip())


class CardPool:
    def __init__(self, db: CardDatabase = None, pre_errata=True):
        self.db = db or CardDatabase()
        self.pre_errata = pre_errata
        self.old = {}  # lowercase base name -> pre-errata id
        for cid, name in self.db.names.items():
            if name.endswith("(Pre-Errata)"):
                key = base_name(name).lower()
                # several printings share a text; keep the lowest id
                if key not in self.old or cid < self.old[key]:
                    self.old[key] = cid

    def resolve_id(self, cid):
        name = self.db.names.get(cid)
        if name is None:
            for delta in (-1, 1, -2, 2, -3, 3):
                if self.db.names.get(cid + delta):
                    cid, name = cid + delta, self.db.names[cid + delta]
                    break
            else:
                raise KeyError(f"unknown passcode {cid}")
        if self.pre_errata:
            return self.old.get(base_name(name).lower(), cid)
        return cid

    def load_decklist(self, path):
        """A .ydk file -> (main, extra); the side deck is dropped."""
        main, extra = [], []
        target = main
        with open(path) as f:
            for line in f:
                line = line.strip()
                low = line.lower()
                if low.startswith("#main"):
                    target = main
                elif low.startswith(("#extra", "!extra")):
                    target = extra
                elif low.startswith(("#side", "!side")):
                    target = None
                elif target is not None and re.fullmatch(r"\d+", line):
                    target.append(self.resolve_id(int(line)))
        return main, extra

    def describe(self, deck):
        from collections import Counter
        main, extra = deck
        out = []
        for part, label in ((main, "main"), (extra, "extra")):
            c = Counter(self.db.name(x) for x in part)
            out.append(f"{label} ({len(part)}): " + ", ".join(
                f"{n} x{k}" if k > 1 else n for n, k in sorted(c.items())))
        return "\n".join(out)


# name -> (ydk path, label shown to players and spectators, format)
DECKS = {
    "chaos_turbo": ("decks/chaos_turbo_flc41_3rd.ydk",
                    "Chaos Turbo (Goat format, 2005)", "goat"),
    "goat_control": ("decks/goat_control_pwcq87_1st.ydk",
                     "Goat Control (Goat format, 2005)", "goat"),
    "warrior": ("decks/warrior_flc41_1st.ydk",
                "Warrior Toolbox (Goat format, 2005)", "goat"),
    "panda_burn": ("decks/panda_burn_pwcq89_3rd.ydk",
                   "Panda Burn (Goat format, 2005)", "goat"),
    "teledad": ("decks/teledad_sjchou09_1st.ydk",
                "TeleDAD (TeleDAD format, January 2009)", "teledad"),
}


def load_deck(name, db):
    """(main, extra) for a registered deck. Goat lists resolve to the goat
    card pool's ids (2005 texts); later formats take pre-errata texts where
    the database has them."""
    from .ocgcore import REPO
    path, _label, fmt = DECKS[name]
    path = os.path.join(REPO, path)
    if fmt == "goat":
        from .goat import GoatPool
        return GoatPool(db).load_decklist(path)
    return CardPool(db).load_decklist(path)
