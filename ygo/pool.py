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
    def __init__(self, db: CardDatabase = None, pre_errata=True, goat_era=False):
        """goat_era: for lists from 2006 and earlier, prefer the database's
        "(GOAT)" entry for a card (2005 rulings) over its "(Pre-Errata)" one."""
        self.db = db or CardDatabase()
        self.pre_errata = pre_errata
        self.old = {}  # lowercase base name -> era id
        for tag in (("(Pre-Errata)", "(GOAT)") if goat_era else ("(Pre-Errata)",)):
            found = {}
            for cid, name in self.db.names.items():
                if name.endswith(tag):
                    key = base_name(name).lower()
                    # several printings share a text; keep the lowest id
                    if key not in found or cid < found[key]:
                        found[key] = cid
            self.old.update(found)  # the later tag wins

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


# name -> (ydk path, label shown to players and spectators, format).
# Lists come from Format Library (fetch_decks.py has the deck ids).
DECKS = {
    "goat_control": ("decks/goat_control_pwcq87_1st.ydk",
                     "Goat Control (Goat format, 2005)", "goat"),
    "chaos_turbo": ("decks/chaos_turbo_flc41_3rd.ydk",
                    "Chaos Turbo (Goat format, 2005)", "goat"),
    "warrior": ("decks/warrior_flc41_1st.ydk",
                "Warrior Toolbox (Goat format, 2005)", "goat"),
    "panda_burn": ("decks/panda_burn_pwcq89_3rd.ydk",
                   "Panda Burn (Goat format, 2005)", "goat"),
    "yata_chaos": ("decks/yata_chaos_usnc04_1st.ydk",
                   "Yata-Lock Chaos Control (Chaos format, 2004)", "old"),
    "chaos_return": ("decks/chaos_return_sjcind06_1st.ydk",
                     "Chaos Return (Chaos Return format, 2006)", "old"),
    "perfect_circle": ("decks/perfect_circle_kgp05_1st.ydk",
                       "Perfect Circle Monarch (Perfect Circle format, 2008)", "mid"),
    "gladiator_beast": ("decks/gladiator_beast_usnc08_1st.ydk",
                        "Gladiator Beast (Gladiator format, 2008)", "mid"),
    "teledad": ("decks/teledad_sjchou09_1st.ydk",
                "TeleDAD (TeleDAD format, January 2009)", "mid"),
    "lightsworn": ("decks/lightsworn_sjcla10_1st.ydk",
                   "Lightsworn (Lightsworn format, 2010)", "mid"),
    "blackwing": ("decks/blackwing_ewcq06_1st.ydk",
                  "Blackwing (Edison format, 2010)", "mid"),
    "quickdraw": ("decks/quickdraw_plant_sjced10_1st.ydk",
                  "Quickdraw Plant Synchro (Edison format, 2010)", "mid"),
    "frog_otk": ("decks/frog_otk_ewcq09_1st.ydk",
                 "Frog OTK (Edison format, 2010)", "mid"),
    "infernity": ("decks/infernity_ycschi10_1st.ydk",
                  "Infernity (Frog format, mid-2010)", "mid"),
    "tengu_plant": ("decks/tengu_plant_twcq09_1st.ydk",
                    "Tengu Plant Synchro (Tengu Plant format, late 2011)", "mid"),
    # more Goat format lists (Format Library, mostly 2025-26 events)
    "chaos_control": ("decks/chaos_control_gfwc26_1st.ydk",
        "Chaos Control (Goat format, 2005)", "goat"),
    "chaos_recruiter": ("decks/chaos_recruiter_pwcq93_3rd.ydk",
        "Chaos Recruiter (Goat format, 2005)", "goat"),
    "earth_last_will": ("decks/earth_last_will_pwcq59_1st.ydk",
        "Earth Beat with Last Will (Goat format, 2005)", "goat"),
    "goat_exodia": ("decks/goat_exodia_glcq25b_3rd.ydk",
        "Last Will Exodia (Goat format, 2005)", "goat"),
    "reasoning_gate": ("decks/reasoning_gate_sesb13_1st.ydk",
        "Reasoning Gate Turbo (Goat format, 2005)", "goat"),
    "stein_gate": ("decks/stein_gate_pwcq91_1st.ydk",
        "Stein Gate Turbo (Goat format, 2005)", "goat"),
    "cat_otk": ("decks/cat_otk_pwcq81_1st.ydk",
        "Cat OTK (Goat format, 2005)", "goat"),
    "relinquished": ("decks/relinquished_ggn26_3rd.ydk",
        "Relinquished (Goat format, 2005)", "goat"),
    "goat_zombie": ("decks/goat_zombie_pwcq83_5th.ydk",
        "Zombie (Goat format, 2005)", "goat"),
    "flip_warrior": ("decks/flip_warrior_tgfc07_1st.ydk",
        "Flip Warrior (Goat format, 2005)", "goat"),
    "drain_burn": ("decks/drain_burn_tgfc07_2nd.ydk",
        "Drain Burn (Goat format, 2005)", "goat"),
    "gravekeeper": ("decks/gravekeeper_pwcq76_5th.ydk",
        "Gravekeeper (Goat format, 2005)", "goat"),
    "goat_monarch": ("decks/goat_monarch_pwcq94_5th.ydk",
        "Monarch (Goat format, 2005)", "goat"),
    "stein_otk": ("decks/stein_otk_glcq24c_1st.ydk",
        "Stein OTK (Goat format, 2005)", "goat"),
    "empty_jar": ("decks/empty_jar_gboat02_5th.ydk",
        "Empty Jar (Goat format, 2005)", "goat"),
    # Kuhb Games lists (YouTube, from the Duelingbook links in the descriptions)
    "kuhb_dark_scorpion": ("decks/kuhb_dark_scorpion.ydk",
        "Dark Scorpions (Goat format, Kuhb Games)", "goat"),
    "kuhb_lord_of_d": ("decks/kuhb_lord_of_d.ydk",
        "Lord of D. Normal Dragons (Goat format, Kuhb Games)", "goat"),
    "kuhb_pacman_burn": ("decks/kuhb_pacman_burn.ydk",
        "PACMAN Burn (Goat format, Kuhb Games)", "goat"),
    "kuhb_dark_magician": ("decks/kuhb_dark_magician.ydk",
        "Dark Magician Last Will (Goat format, Kuhb Games)", "goat"),
    "kuhb_fusion_gate": ("decks/kuhb_fusion_gate.ydk",
        "Normal Fusion Gate (Goat format, Kuhb Games)", "goat"),
    # later formats, added to look for decks that beat Chaos Turbo
    "cat_control": ("decks/cat_control_euc09_1st.ydk",
        "Cat Synchro (Cat format, mid-2009)", "mid"),
    "x_saber": ("decks/x_saber_ycstor10_1st.ydk",
        "X-Saber (X-Saber format, late 2010)", "mid"),
    "six_samurai": ("decks/six_samurai_ycscha11_1st.ydk",
        "Six Samurai (Trishula format, 2011)", "mid"),
    "agent": ("decks/agent_twc24_1st.ydk",
        "Agents (Tengu Plant format, late 2011)", "mid"),
    "dino_rabbit": ("decks/dino_rabbit_ycschi12_1st.ydk",
        "Dino Rabbit (Dino Rabbit format, 2012)", "mid"),
    "wind_up": ("decks/wind_up_nawcq12_1st.ydk",
        "Wind-Up (Dino Rabbit format, 2012)", "mid"),
    "inzektor": ("decks/inzektor_yrs47_1st.ydk",
        "Inzektor (Dino Rabbit format, 2012)", "mid"),
    "chaos_dragon": ("decks/chaos_dragon_ycsphi12_1st.ydk",
        "Chaos Dragon (Dino Rabbit format, 2012)", "mid"),
    "dragon_ruler": ("decks/dragon_ruler_nawcq13_1st.ydk",
        "Dragon Ruler (Baby Ruler format, 2013)", "mid"),
    # Yugi-Kaiba format (2002, the first two starter decks plus LOB/MRD)
    "yk_soul_control": ("decks/yk_soul_control_food01_1st.ydk",
                        "Soul Control (Yugi-Kaiba format, 2002)", "old"),
    "yk_stall_mill": ("decks/yk_stall_mill_etc05_1st.ydk",
                      "Stall Mill (Yugi-Kaiba format, 2002)", "old"),
    "yk_vanilla_beat": ("decks/yk_vanilla_beat_yrs23_1st.ydk",
                        "Vanilla Beatdown (Yugi-Kaiba format, 2002)", "old"),
    "yk_stall_burn": ("decks/yk_stall_burn_etc05_5th.ydk",
                      "Stall Burn (Yugi-Kaiba format, 2002)", "old"),
    "yk_umi_beat": ("decks/yk_umi_beat_etc05_2nd.ydk",
                    "Umi Beatdown (Yugi-Kaiba format, 2002)", "old"),
    "yk_exodia": ("decks/yk_exodia_mbm07_3rd.ydk",
                  "Exodia (Yugi-Kaiba format, 2002)", "old"),
    "yk_dragon_turbo": ("decks/yk_dragon_turbo_yrs46_2nd.ydk",
                        "Dragon Turbo (Yugi-Kaiba format, 2002)", "old"),
    "yk_last_will": ("decks/yk_last_will_turbo_yklm01_3rd.ydk",
                     "Last Will Turbo (Yugi-Kaiba format, 2002)", "old"),
}

# the cross-format field
TOURNAMENT = ["goat_control", "chaos_turbo", "yata_chaos", "chaos_return",
              "perfect_circle", "gladiator_beast", "teledad", "lightsworn",
              "blackwing", "quickdraw", "frog_otk", "infernity",
              "tengu_plant"]  # append only: seeds and seats key on position

# Goat format on its own (append only, as above)
GOAT_FIELD = ["goat_control", "chaos_turbo", "warrior", "panda_burn",
              "chaos_control", "chaos_recruiter", "earth_last_will",
              "goat_exodia", "reasoning_gate", "stein_gate", "cat_otk",
              "relinquished", "goat_zombie", "flip_warrior", "drain_burn",
              "gravekeeper", "goat_monarch", "stein_otk", "empty_jar",
              "kuhb_dark_scorpion", "kuhb_lord_of_d", "kuhb_pacman_burn",
              "kuhb_dark_magician", "kuhb_fusion_gate"]

# later-format decks tried against Chaos Turbo
CHALLENGERS = ["cat_control", "x_saber", "six_samurai", "agent",
               "dino_rabbit", "wind_up", "inzektor", "chaos_dragon",
               "dragon_ruler"]


def load_deck(name, db):
    """(main, extra) for a registered deck. Goat lists resolve to the goat
    card pool's ids (2005 texts); lists from 2006 and earlier prefer goat
    then pre-errata entries; later ones take pre-errata texts where the
    database has them."""
    from .ocgcore import REPO
    path, _label, fmt = DECKS[name]
    path = os.path.join(REPO, path)
    if fmt == "goat":
        from .goat import GoatPool
        return GoatPool(db).load_decklist(path)
    return CardPool(db, goat_era=(fmt == "old")).load_decklist(path)


def deck_notes(name):
    """Pilot notes for a deck whose plan is not readable off its cards
    (decks/notes/<name>.txt), or None. Shown to the model piloting it."""
    from .ocgcore import REPO
    path = os.path.join(REPO, "decks", "notes", f"{name}.txt")
    if os.path.exists(path):
        with open(path) as f:
            return f.read().strip()
    return None


def rulings():
    """Rulings that surprised a pilot in a recorded game (decks/notes/
    _rulings.txt), shown to every pilot. One entry per interaction the
    engine resolved differently from what the model said it expected."""
    from .ocgcore import REPO
    path = os.path.join(REPO, "decks", "notes", "_rulings.txt")
    if os.path.exists(path):
        with open(path) as f:
            return f.read().strip()
    return None
