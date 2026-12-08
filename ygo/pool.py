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

_SUFFIX = re.compile(r"\s*\((pre-errata|goat|vol\. 6)\)\s*$", re.I)


def base_name(name):
    return _SUFFIX.sub("", name.strip())


class CardPool:
    def __init__(self, db: CardDatabase = None, pre_errata=True, goat_era=False,
                 vol6=False):
        """goat_era: for lists from 2006 and earlier, prefer the database's
        "(GOAT)" entry for a card (2005 rulings) over its "(Pre-Errata)" one.
        vol6: for 1999-2001 OCG lists, prefer the "(Vol. 6)" local cards
        (first Japanese printings) over both."""
        self.db = db or CardDatabase()
        self.pre_errata = pre_errata
        self.old = {}  # lowercase base name -> era id
        tags = ("(Pre-Errata)", "(GOAT)") if goat_era or vol6 else ("(Pre-Errata)",)
        for tag in tags + (("(Vol. 6)",) if vol6 else ()):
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
    "md_chaos_shaddoll": ("decks/modern/chaos_shaddoll_ycstor14_1st.ydk",
        "Chaos Shaddoll (Shaddoll format, 2014)", "modern"),
    "md_nekroz": ("decks/modern/nekroz_ycstac15_1st.ydk",
        "Nekroz (Nekroz format, 2015)", "modern"),
    "md_pepe": ("decks/modern/dracoslayer_performapal_ycspra16_1st.ydk",
        "Dracoslayer Performapal (Dracoslayer format, 2016)", "modern"),
    "md_zoodiac": ("decks/modern/zoodiac_euwcq17_1st.ydk",
        "Zoodiac (Draco Zoo format, 2017)", "modern"),
    "md_sky_striker": ("decks/modern/sky_striker_ycspor19_1st.ydk",
        "Sky Striker (Lunalight format, 2019)", "modern"),
    "md_tearlaments": ("decks/modern/ishizu_tearlaments_ycsdtm22_1st.ydk",
        "Ishizu Tearlaments (Tearlaments format, 2022)", "modern"),
    "md_kashtira": ("decks/modern/kashtira_nawcq23_1st.ydk",
        "Kashtira (Kashtira format, 2023)", "modern"),
    "md_snake_eye": ("decks/modern/snake_eye_tycscri24_1st.ydk",
        "Snake-Eye (Fire King format, 2024)", "modern"),
    "ocg_exodia": ("decks/early/ocg_exodia_oms05_1st.ydk",
        "Exodia (OCG Exodia format, 2000)", "ocg2000"),
    "wcs03_hand_control": ("decks/early/hand_control_wcs03_1st.ydk",
        "Hand Control (Yata format; 2003 World Champion, Ng Yu Leung)", "old"),
    "wcs03_tomato_control": ("decks/early/tomato_control_wcs03_2nd.ydk",
        "Tomato Control (Yata format; 2003 Worlds runner-up, Shigeki Kitamura)", "old"),
    "usnc05_goat_control": ("decks/early/goat_control_usnc05_1st.ydk",
        "Goat Control (Goat format; 2005 US National Champion, Max Suffridge)", "goat"),
    "usnc06_chaos_return": ("decks/early/chaos_return_usnc06_1st.ydk",
        "Chaos Return (Chaos Return format; 2006 US National Champion, Austin Kulman)", "old"),
    "ed_vayu_turbo": ("decks/edison/vayu_turbo_bcs10_1st.ydk",
        "Vayu Turbo (Edison format, 2010)", "mid"),
    "ed_hero_frog": ("decks/edison/hero_frog_pbr26_1st.ydk",
        "Hero Frog (Edison format, 2010)", "mid"),
    "ed_gladiator_beast": ("decks/edison/gladiator_beast_beak05_1st.ydk",
        "Gladiator Beast (Edison format, 2010)", "mid"),
    "ed_frog_monarch": ("decks/edison/frog_monarch_ewcq08_1st.ydk",
        "Frog Monarch (Edison format, 2010)", "mid"),
    "ed_dragon_turbo": ("decks/edison/dragon_turbo_pbr53_1st.ydk",
        "Dragon Turbo (Edison format, 2010)", "mid"),
    "ed_diva_hero": ("decks/edison/diva_hero_pbr43_1st.ydk",
        "Diva Hero (Edison format, 2010)", "mid"),
    "ed_diva_zombie": ("decks/edison/diva_zombie_imncs03_1st.ydk",
        "Diva Zombie (Edison format, 2010)", "mid"),
    "ed_hero_beat": ("decks/edison/hero_beat_glad01_1st.ydk",
        "Hero Beat (Edison format, 2010)", "mid"),
    "ed_machina_control": ("decks/edison/machina_control_pbr28_1st.ydk",
        "Machina Control (Edison format, 2010)", "mid"),
    "ed_gigavise": ("decks/edison/gigavise_goppo04_1st.ydk",
        "Gigavise (Edison format, 2010)", "mid"),
    "ed_fairy": ("decks/edison/fairy_ewcqgre25_1st.ydk",
        "Fairy (Edison format, 2010)", "mid"),
    "ed_zombie_teledad": ("decks/edison/zombie_teledad_ewcq03_1st.ydk",
        "Zombie TeleDAD (Edison format, 2010)", "mid"),
    "ed_lightsworn": ("decks/edison/lightsworn_10fdt_2nd.ydk",
        "Lightsworn (Edison format, 2010)", "mid"),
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
    "library_ftk": ("decks/library_ftk_obel06_1st.ydk",
        "Library FTK (Goat format, 2005)", "goat"),
    "swag": ("decks/swag_gfcs25_top8.ydk",
        "SWAG (Goat format, 2005)", "goat"),
    # Kuhb Games lists (decks/kuhb/README.md)
    "kuhb_amazoness": ("decks/kuhb/amazoness.ydk",
        "Amazoness (Goat format, Kuhb Games)", "goat"),
    "kuhb_ancient_gears": ("decks/kuhb/ancient_gears.ydk",
        "Ancient Gears (Goat format, Kuhb Games)", "goat"),
    "kuhb_archlord_zerato": ("decks/kuhb/archlord_zerato.ydk",
        "Archlord Zerato (Goat format, Kuhb Games)", "goat"),
    "kuhb_beastdown": ("decks/kuhb/beastdown.ydk",
        "Beastdown (Goat format, Kuhb Games)", "goat"),
    "kuhb_blue_eyes": ("decks/kuhb/blue_eyes.ydk",
        "Blue Eyes (Goat format, Kuhb Games)", "goat"),
    "kuhb_boar_soldier": ("decks/kuhb/boar_soldier.ydk",
        "Boar Soldier (Goat format, Kuhb Games)", "goat"),
    "kuhb_bugroth_otk_2025": ("decks/kuhb/bugroth_otk_2025.ydk",
        "Bugroth OTK (2025) (Goat format, Kuhb Games)", "goat"),
    "kuhb_camel_lacooda": ("decks/kuhb/camel_lacooda.ydk",
        "Camel Lacooda (Goat format, Kuhb Games)", "goat"),
    "kuhb_cat_earth_aggro": ("decks/kuhb/cat_earth_aggro.ydk",
        "Cat Earth Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_cold_wave_monarch": ("decks/kuhb/cold_wave_monarch.ydk",
        "Cold Wave Monarch (Goat format, Kuhb Games)", "goat"),
    "kuhb_dark_magician": ("decks/kuhb/dark_magician.ydk",
        "Dark Magician (Goat format, Kuhb Games)", "goat"),
    "kuhb_dark_magician_rgt": ("decks/kuhb/dark_magician_rgt.ydk",
        "Dark Magician Reasoning Gate Turbo (Goat format, Kuhb Games)", "goat"),
    "kuhb_dark_paladin_fusion_gate": ("decks/kuhb/dark_paladin_fusion_gate.ydk",
        "Dark Paladin Fusion Gate (Goat format, Kuhb Games)", "goat"),
    "kuhb_dark_scorpions": ("decks/kuhb/dark_scorpions.ydk",
        "Dark Scorpions (Goat format, Kuhb Games)", "goat"),
    "kuhb_dark_scorpions_2024": ("decks/kuhb/dark_scorpions_2024.ydk",
        "Dark Scorpions (2024) (Goat format, Kuhb Games)", "goat"),
    "kuhb_dd_survivor": ("decks/kuhb/dd_survivor.ydk",
        "D.D. Survivor (Goat format, Kuhb Games)", "goat"),
    "kuhb_destiny_board": ("decks/kuhb/destiny_board.ydk",
        "Destiny Board (Goat format, Kuhb Games)", "goat"),
    "kuhb_dmoc_economics_ftk": ("decks/kuhb/dmoc_economics_ftk.ydk",
        "DMOC Economics FTK (Goat format, Kuhb Games)", "goat"),
    "kuhb_doriado_chaos": ("decks/kuhb/doriado_chaos.ydk",
        "Doriado Chaos (Goat format, Kuhb Games)", "goat"),
    "kuhb_exodia_butzemmon": ("decks/kuhb/exodia_butzemmon.ydk",
        "Exodia Butzemmon (Goat format, Kuhb Games)", "goat"),
    "kuhb_gate_guardian_rgt": ("decks/kuhb/gate_guardian_rgt.ydk",
        "Gate Guardian Reasoning Gate Turbo (Goat format, Kuhb Games)", "goat"),
    "kuhb_gearfried": ("decks/kuhb/gearfried.ydk",
        "Gearfried (Goat format, Kuhb Games)", "goat"),
    "kuhb_heart_of_the_underdog": ("decks/kuhb/heart_of_the_underdog.ydk",
        "Heart of the Underdog (Goat format, Kuhb Games)", "goat"),
    "kuhb_hino_kagu_tsuchi": ("decks/kuhb/hino_kagu_tsuchi.ydk",
        "Hino Kagu Tsuchi (Goat format, Kuhb Games)", "goat"),
    "kuhb_hungry_burger": ("decks/kuhb/hungry_burger.ydk",
        "Hungry Burger (Goat format, Kuhb Games)", "goat"),
    "kuhb_lady_command_knight_fairies": ("decks/kuhb/lady_command_knight_fairies.ydk",
        "Lady Command Knight Fairies (Goat format, Kuhb Games)", "goat"),
    "kuhb_lamb_slam": ("decks/kuhb/lamb_slam.ydk",
        "Lamb Slam (Goat format, Kuhb Games)", "goat"),
    "kuhb_legendary_flame_lord": ("decks/kuhb/legendary_flame_lord.ydk",
        "Legendary Flame Lord (Goat format, Kuhb Games)", "goat"),
    "kuhb_life_gain_burn": ("decks/kuhb/life_gain_burn.ydk",
        "Life Gain Burn (Goat format, Kuhb Games)", "goat"),
    "kuhb_lord_of_d": ("decks/kuhb/lord_of_d.ydk",
        "Lord of D. (Goat format, Kuhb Games)", "goat"),
    "kuhb_machine_aggro": ("decks/kuhb/machine_aggro.ydk",
        "Machine Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_machine_aggro_2024": ("decks/kuhb/machine_aggro_2024.ydk",
        "Machine Aggro (2024) (Goat format, Kuhb Games)", "goat"),
    "kuhb_machine_duplication": ("decks/kuhb/machine_duplication.ydk",
        "Machine Duplication (Goat format, Kuhb Games)", "goat"),
    "kuhb_machine_duplication_footballer": ("decks/kuhb/machine_duplication_footballer.ydk",
        "Machine Duplication Footballer (Goat format, Kuhb Games)", "goat"),
    "kuhb_machine_reasoning_gate": ("decks/kuhb/machine_reasoning_gate.ydk",
        "Machine Reasoning Gate (Goat format, Kuhb Games)", "goat"),
    "kuhb_manticore_exodia": ("decks/kuhb/manticore_exodia.ydk",
        "Manticore Exodia (Goat format, Kuhb Games)", "goat"),
    "kuhb_mazera_deville": ("decks/kuhb/mazera_deville.ydk",
        "Mazera Deville (Goat format, Kuhb Games)", "goat"),
    "kuhb_normal_fusion_gate": ("decks/kuhb/normal_fusion_gate.ydk",
        "Normal Fusion Gate (Goat format, Kuhb Games)", "goat"),
    "kuhb_normal_law": ("decks/kuhb/normal_law.ydk",
        "Normal Law (Goat format, Kuhb Games)", "goat"),
    "kuhb_normal_water": ("decks/kuhb/normal_water.ydk",
        "Normal Water (Goat format, Kuhb Games)", "goat"),
    "kuhb_pacman_burn": ("decks/kuhb/pacman_burn.ydk",
        "PACMAN Burn (Goat format, Kuhb Games)", "goat"),
    "kuhb_reshef_chaos": ("decks/kuhb/reshef_chaos.ydk",
        "Reshef Chaos (Goat format, Kuhb Games)", "goat"),
    "kuhb_revolution": ("decks/kuhb/revolution.ydk",
        "Revolution (Goat format, Kuhb Games)", "goat"),
    "kuhb_soul_control": ("decks/kuhb/soul_control.ydk",
        "Soul Control (Goat format, Kuhb Games)", "goat"),
    "kuhb_spell_counter": ("decks/kuhb/spell_counter.ydk",
        "Spell Counter (Goat format, Kuhb Games)", "goat"),
    "kuhb_the_creator": ("decks/kuhb/the_creator.ydk",
        "The Creator (Goat format, Kuhb Games)", "goat"),
    "kuhb_ultimate_insect": ("decks/kuhb/ultimate_insect.ydk",
        "Ultimate Insect (Goat format, Kuhb Games)", "goat"),
    "kuhb_valkyrion": ("decks/kuhb/valkyrion.ydk",
        "Valkyrion (Goat format, Kuhb Games)", "goat"),
    "kuhb_water_reasoning_gate": ("decks/kuhb/water_reasoning_gate.ydk",
        "Water Reasoning Gate (Goat format, Kuhb Games)", "goat"),
    "kuhb_water_reasoning_gate_2025": ("decks/kuhb/water_reasoning_gate_2025.ydk",
        "Water Reasoning Gate (2025) (Goat format, Kuhb Games)", "goat"),
    "kuhb_xyz_machine_return": ("decks/kuhb/xyz_machine_return.ydk",
        "XYZ Machine Return (Goat format, Kuhb Games)", "goat"),
    "kuhb_zombies_anti_meta": ("decks/kuhb/zombies_anti_meta.ydk",
        "Zombies Anti Meta (Goat format, Kuhb Games)", "goat"),
    "kuhb_zombies_top8": ("decks/kuhb/zombies_top8.ydk",
        "Zombies (top 8) (Goat format, Kuhb Games)", "goat"),
    "kuhb_zorc_dice_jar": ("decks/kuhb/zorc_dice_jar.ydk",
        "Zorc Dice Jar (Goat format, Kuhb Games)", "goat"),
    "kuhb_aitsu_koitsu": ("decks/kuhb/aitsu_koitsu.ydk",
        "Aitsu Koitsu (Goat format, Kuhb Games)", "goat"),
    "kuhb_ajt_chaos_control": ("decks/kuhb/ajt_chaos_control.ydk",
        "Chaos Control (AJT) (Goat format, Kuhb Games)", "goat"),
    "kuhb_ajt_chaos_warrior": ("decks/kuhb/ajt_chaos_warrior.ydk",
        "Chaos Warrior (AJT) (Goat format, Kuhb Games)", "goat"),
    "kuhb_ancient_gear_golem": ("decks/kuhb/ancient_gear_golem.ydk",
        "Ancient Gear Golem (Goat format, Kuhb Games)", "goat"),
    "kuhb_arsenal_bug_pacman": ("decks/kuhb/arsenal_bug_pacman.ydk",
        "Arsenal Bug PACMAN (Goat format, Kuhb Games)", "goat"),
    "kuhb_batteryman_light_aggro": ("decks/kuhb/batteryman_light_aggro.ydk",
        "Batteryman Light Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_beast_fusion_gate": ("decks/kuhb/beast_fusion_gate.ydk",
        "Beast Fusion Gate (Goat format, Kuhb Games)", "goat"),
    "kuhb_beast_swarm_aggro": ("decks/kuhb/beast_swarm_aggro.ydk",
        "Beast Swarm Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_beast_swarm_rescue_cat": ("decks/kuhb/beast_swarm_rescue_cat.ydk",
        "Beast Swarm Rescue Cat OTK (Goat format, Kuhb Games)", "goat"),
    "kuhb_ben_kei_otk": ("decks/kuhb/ben_kei_otk.ydk",
        "Ben Kei OTK (Goat format, Kuhb Games)", "goat"),
    "kuhb_ben_kei_otk_2026": ("decks/kuhb/ben_kei_otk_2026.ydk",
        "Ben Kei OTK (newer) (Goat format, Kuhb Games)", "goat"),
    "kuhb_big_water_aggro": ("decks/kuhb/big_water_aggro.ydk",
        "Big Water Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_blast_with_chain_warriors": ("decks/kuhb/blast_with_chain_warriors.ydk",
        "Blast with Chain Warriors (Goat format, Kuhb Games)", "goat"),
    "kuhb_bugroth_water_otk": ("decks/kuhb/bugroth_water_otk.ydk",
        "Bugroth Water OTK (Goat format, Kuhb Games)", "goat"),
    "kuhb_chaos_turbo": ("decks/kuhb/chaos_turbo.ydk",
        "Chaos Turbo (Goat format, Kuhb Games)", "goat"),
    "kuhb_combination_attack": ("decks/kuhb/combination_attack.ydk",
        "Combination Attack (Goat format, Kuhb Games)", "goat"),
    "kuhb_direct_attack_lockdown": ("decks/kuhb/direct_attack_lockdown.ydk",
        "Direct Attack Lockdown (Goat format, Kuhb Games)", "goat"),
    "kuhb_direct_attack_machine_aggro": ("decks/kuhb/direct_attack_machine_aggro.ydk",
        "Direct Attack Machine Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_doriado_ritual_chaos": ("decks/kuhb/doriado_ritual_chaos.ydk",
        "Doriado Ritual Chaos (Goat format, Kuhb Games)", "goat"),
    "kuhb_earth_aggro_dangi": ("decks/kuhb/earth_aggro_dangi.ydk",
        "Earth Aggro (dangi, won 204 players) (Goat format, Kuhb Games)", "goat"),
    "kuhb_earth_aggro_evans": ("decks/kuhb/earth_aggro_evans.ydk",
        "Earth Aggro (Evan) (Goat format, Kuhb Games)", "goat"),
    "kuhb_earth_zombie_aggro": ("decks/kuhb/earth_zombie_aggro.ydk",
        "Earth Zombie Aggro (GGP Detroit top 8) (Goat format, Kuhb Games)", "goat"),
    "kuhb_enraged_muka_muka": ("decks/kuhb/enraged_muka_muka.ydk",
        "Enraged Muka Muka (Goat format, Kuhb Games)", "goat"),
    "kuhb_familiar_knight_aggro": ("decks/kuhb/familiar_knight_aggro.ydk",
        "Familiar Knight Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_fenrir_water": ("decks/kuhb/fenrir_water.ydk",
        "Fenrir Water (Goat format, Kuhb Games)", "goat"),
    "kuhb_fire_rescue_cat_otk": ("decks/kuhb/fire_rescue_cat_otk.ydk",
        "Fire Rescue Cat OTK (Goat format, Kuhb Games)", "goat"),
    "kuhb_fire_return": ("decks/kuhb/fire_return.ydk",
        "Fire Return (Goat format, Kuhb Games)", "goat"),
    "kuhb_gate_machines": ("decks/kuhb/gate_machines.ydk",
        "Gate Machines (Roboyarou and Robolady) (Goat format, Kuhb Games)", "goat"),
    "kuhb_gradius_option": ("decks/kuhb/gradius_option.ydk",
        "Gradius' Option (Goat format, Kuhb Games)", "goat"),
    "kuhb_gravekeeper": ("decks/kuhb/gravekeeper.ydk",
        "Gravekeeper's (Goat format, Kuhb Games)", "goat"),
    "kuhb_guardian_ceal": ("decks/kuhb/guardian_ceal.ydk",
        "Guardian Ceal (Goat format, Kuhb Games)", "goat"),
    "kuhb_gumo_sumo": ("decks/kuhb/gumo_sumo.ydk",
        "Gumo Sumo (Ez2Slayu) (Goat format, Kuhb Games)", "goat"),
    "kuhb_harpies": ("decks/kuhb/harpies.ydk",
        "Harpies (Goat format, Kuhb Games)", "goat"),
    "kuhb_heavy_slump": ("decks/kuhb/heavy_slump.ydk",
        "Heavy Slump (Goat format, Kuhb Games)", "goat"),
    "kuhb_hero_fusion_gate": ("decks/kuhb/hero_fusion_gate.ydk",
        "Elemental HERO Fusion Gate (Goat format, Kuhb Games)", "goat"),
    "kuhb_horus_reasoning_gate": ("decks/kuhb/horus_reasoning_gate.ydk",
        "Horus Reasoning Gate (Goat format, Kuhb Games)", "goat"),
    "kuhb_inferno_tempest_burn": ("decks/kuhb/inferno_tempest_burn.ydk",
        "Inferno Tempest Burn (Goat format, Kuhb Games)", "goat"),
    "kuhb_infinite_dismissal_water": ("decks/kuhb/infinite_dismissal_water.ydk",
        "Infinite Dismissal Water (Goat format, Kuhb Games)", "goat"),
    "kuhb_insect_burn": ("decks/kuhb/insect_burn.ydk",
        "Insect Burn (Goat format, Kuhb Games)", "goat"),
    "kuhb_insect_queen_control": ("decks/kuhb/insect_queen_control.ydk",
        "Insect Queen Control (Goat format, Kuhb Games)", "goat"),
    "kuhb_limited_list": ("decks/kuhb/limited_list.ydk",
        "The Limited List (Goat format, Kuhb Games)", "goat"),
    "kuhb_lockdown_burn": ("decks/kuhb/lockdown_burn.ydk",
        "Lockdown Burn (Goat format, Kuhb Games)", "goat"),
    "kuhb_machine_pacman": ("decks/kuhb/machine_pacman.ydk",
        "Machine PACMAN (Goat format, Kuhb Games)", "goat"),
    "kuhb_mirage_knight_fusion_gate": ("decks/kuhb/mirage_knight_fusion_gate.ydk",
        "Mirage Knight Fusion Gate (Goat format, Kuhb Games)", "goat"),
    "kuhb_mystic_swordsman_warriors": ("decks/kuhb/mystic_swordsman_warriors.ydk",
        "Mystic Swordsman Warriors (Goat format, Kuhb Games)", "goat"),
    "kuhb_no_skill_drain_aggro": ("decks/kuhb/no_skill_drain_aggro.ydk",
        "(No) Skill Drain Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_normal_fusion_gate_underdog": ("decks/kuhb/normal_fusion_gate_underdog.ydk",
        "Normal Fusion Gate (Heart of the Underdog) (Goat format, Kuhb Games)", "goat"),
    "kuhb_normal_water_aggro": ("decks/kuhb/normal_water_aggro.ydk",
        "Normal Water Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_nurse_burn_edison": ("decks/kuhb/nurse_burn_edison.ydk",
        "Nurse Burn (Edison format, Kuhb Games)", "mid"),
    "kuhb_orca_water_toolbox": ("decks/kuhb/orca_water_toolbox.ydk",
        "Orca Water Toolbox (Goat format, Kuhb Games)", "goat"),
    "kuhb_pacman": ("decks/kuhb/pacman.ydk",
        "PACMAN (Goat format, Kuhb Games)", "goat"),
    "kuhb_pacman_2026": ("decks/kuhb/pacman_2026.ydk",
        "PACMAN (2026 update) (Goat format, Kuhb Games)", "goat"),
    "kuhb_pacman_camel": ("decks/kuhb/pacman_camel.ydk",
        "PACMAN (Camel) (Goat format, Kuhb Games)", "goat"),
    "kuhb_pacman_finals": ("decks/kuhb/pacman_finals.ydk",
        "PACMAN (tournament finals) (Goat format, Kuhb Games)", "goat"),
    "kuhb_pacman_guardians": ("decks/kuhb/pacman_guardians.ydk",
        "PACMAN Guardians (Goat format, Kuhb Games)", "goat"),
    "kuhb_panda_burn": ("decks/kuhb/panda_burn.ydk",
        "Panda Burn (Goat format, Kuhb Games)", "goat"),
    "kuhb_pirates": ("decks/kuhb/pirates.ydk",
        "Pirates 2.0 (Goat format, Kuhb Games)", "goat"),
    "kuhb_plant_water_aggro": ("decks/kuhb/plant_water_aggro.ydk",
        "Plant Water Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_red_eyes_control": ("decks/kuhb/red_eyes_control.ydk",
        "Red-Eyes Control (Goat format, Kuhb Games)", "goat"),
    "kuhb_relinquished_chaos": ("decks/kuhb/relinquished_chaos.ydk",
        "Relinquished Chaos (Pikefreak) (Goat format, Kuhb Games)", "goat"),
    "kuhb_revival_jam_monarchs": ("decks/kuhb/revival_jam_monarchs.ydk",
        "Revival Jam Monarchs (Goat format, Kuhb Games)", "goat"),
    "kuhb_robbin_goblin_beatdown": ("decks/kuhb/robbin_goblin_beatdown.ydk",
        "Robbin' Goblin Beatdown (Goat format, Kuhb Games)", "goat"),
    "kuhb_robbin_goblin_novaethos": ("decks/kuhb/robbin_goblin_novaethos.ydk",
        "Robbin' Goblin (NovaEthos, won) (Goat format, Kuhb Games)", "goat"),
    "kuhb_rock_reasoning_gate": ("decks/kuhb/rock_reasoning_gate.ydk",
        "Rock Reasoning Gate (Goat format, Kuhb Games)", "goat"),
    "kuhb_second_coin_toss": ("decks/kuhb/second_coin_toss.ydk",
        "Second Coin Toss (Goat format, Kuhb Games)", "goat"),
    "kuhb_shield_and_sword_aggro": ("decks/kuhb/shield_and_sword_aggro.ydk",
        "Weapon Change / Shield & Sword Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_shinato_chaos_ritual": ("decks/kuhb/shinato_chaos_ritual.ydk",
        "Shinato Chaos Ritual (Goat format, Kuhb Games)", "goat"),
    "kuhb_silent_swordsman_warriors": ("decks/kuhb/silent_swordsman_warriors.ydk",
        "Silent Swordsman Warriors (Goat format, Kuhb Games)", "goat"),
    "kuhb_skill_drain_aggro": ("decks/kuhb/skill_drain_aggro.ydk",
        "Skill Drain Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_sorcerer_mind_on_air": ("decks/kuhb/sorcerer_mind_on_air.ydk",
        "Sorcerer of Dark Magic Hand Control (Goat format, Kuhb Games)", "goat"),
    "kuhb_speed_burn": ("decks/kuhb/speed_burn.ydk",
        "Speed Burn, no monsters (xEvansGRx) (Goat format, Kuhb Games)", "goat"),
    "kuhb_sphinx_gate": ("decks/kuhb/sphinx_gate.ydk",
        "Sphinx Gate (Goat format, Kuhb Games)", "goat"),
    "kuhb_spirit_of_the_pharaoh": ("decks/kuhb/spirit_of_the_pharaoh.ydk",
        "Spirit of the Pharaoh (Goat format, Kuhb Games)", "goat"),
    "kuhb_strike_ninja_return": ("decks/kuhb/strike_ninja_return.ydk",
        "Strike Ninja Return (Goat format, Kuhb Games)", "goat"),
    "kuhb_toon_cannon_chaos_warrior": ("decks/kuhb/toon_cannon_chaos_warrior.ydk",
        "Toon Cannon Chaos Warrior (Goat format, Kuhb Games)", "goat"),
    "kuhb_trollkeeper": ("decks/kuhb/trollkeeper.ydk",
        "Trollkeeper's (Goat format, Kuhb Games)", "goat"),
    "kuhb_vampire_genesis_zombies": ("decks/kuhb/vampire_genesis_zombies.ydk",
        "Vampire Genesis Zombies (Goat format, Kuhb Games)", "goat"),
    "kuhb_water_control_gfc": ("decks/kuhb/water_control_gfc.ydk",
        "Water Control (Championship 6-2) (Goat format, Kuhb Games)", "goat"),
    "kuhb_water_control_void": ("decks/kuhb/water_control_void.ydk",
        "Water Control (voidgoatformat, topped) (Goat format, Kuhb Games)", "goat"),
    "kuhb_water_return": ("decks/kuhb/water_return.ydk",
        "Water Return (Goat format, Kuhb Games)", "goat"),
    "kuhb_xyz_dragon_cannon": ("decks/kuhb/xyz_dragon_cannon.ydk",
        "XYZ-Dragon Cannon (Goat format, Kuhb Games)", "goat"),
    "kuhb_yamata_dragon_burn": ("decks/kuhb/yamata_dragon_burn.ydk",
        "Yamata Dragon Burn (Goat format, Kuhb Games)", "goat"),
    "kuhb_zombie_earth_skill_drain": ("decks/kuhb/zombie_earth_skill_drain.ydk",
        "Zombie Earth Skill Drain Aggro (Goat format, Kuhb Games)", "goat"),
    "kuhb_zombie_monarch": ("decks/kuhb/zombie_monarch.ydk",
        "Zombie Monarch (Goat format, Kuhb Games)", "goat"),
    "kuhb_zombies_friday": ("decks/kuhb/zombies_friday.ydk",
        "Zombies (Goat Format Friday) (Goat format, Kuhb Games)", "goat"),
    "kuhb_zombies_halloween": ("decks/kuhb/zombies_halloween.ydk",
        "Zombies (Halloween) (Goat format, Kuhb Games)", "goat"),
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
              "kuhb_dark_scorpions", "kuhb_lord_of_d", "kuhb_pacman_burn",
              "kuhb_dark_magician", "kuhb_normal_fusion_gate", "swag",
              "kuhb_machine_reasoning_gate", "kuhb_machine_duplication",
              "kuhb_water_reasoning_gate", "kuhb_zombies_top8",
              "kuhb_bugroth_otk_2025", "kuhb_lamb_slam"]

# later-format decks tried against Chaos Turbo
# the Goat tournament lists (Format Library, plus SWAG)
GOAT_TOURNAMENT = ["goat_control", "chaos_turbo", "warrior", "panda_burn",
                   "chaos_control", "chaos_recruiter", "earth_last_will",
                   "goat_exodia", "reasoning_gate", "stein_gate", "cat_otk",
                   "relinquished", "goat_zombie", "flip_warrior", "drain_burn",
                   "gravekeeper", "goat_monarch", "stein_otk", "empty_jar",
                   "swag", "library_ftk"]
# Kuhb Games decks picked for the Goat round robin (December 2026)
# Kuhb Games picks for the 2026 Goat field (kuhb_exodia_butzemmon is left
# out: the same 40 cards as goat_exodia)
GOAT_MEMES = [
    "kuhb_ben_kei_otk_2026", "kuhb_pacman_finals", "kuhb_cold_wave_monarch",
    "kuhb_dark_magician", "kuhb_dmoc_economics_ftk", "kuhb_earth_aggro_dangi",
    "kuhb_gumo_sumo", "kuhb_heavy_slump", "kuhb_hino_kagu_tsuchi",
    "kuhb_horus_reasoning_gate", "kuhb_lamb_slam", "kuhb_lockdown_burn",
    "kuhb_machine_reasoning_gate", "kuhb_panda_burn",
    "kuhb_relinquished_chaos", "kuhb_robbin_goblin_novaethos",
    "kuhb_speed_burn", "kuhb_the_creator", "kuhb_limited_list",
    "kuhb_shield_and_sword_aggro", "kuhb_yamata_dragon_burn",
    "kuhb_zombies_top8"]
GOAT_FIELD2 = GOAT_TOURNAMENT + GOAT_MEMES

# Championship lists from the game's first years (period-accurate, unlike
# the modern revival-event lists elsewhere; yata_chaos is the 2004 US
# National winner), plus a 2000 OCG Exodia list (from a 2026 revival event,
# with the first-printing Sangan and Witch: see decks/local_cards).
EARLY = ["ocg_exodia", "wcs03_hand_control", "wcs03_tomato_control",
         "yata_chaos", "usnc05_goat_control", "usnc06_chaos_return"]

# One winning list per era from 2014 on: Fusion, Ritual, Pendulum, Xyz,
# Link and the 2022-24 combo decks. Played under Master Rule 5 (see
# rules_for).
MODERN = ["md_chaos_shaddoll", "md_nekroz", "md_pepe", "md_zoodiac", "md_sky_striker", "md_tearlaments", "md_kashtira", "md_snake_eye"]

# Edison format (2010): the three cross-format Edison decks plus the 13
# most successful other deck types on Format Library (best winning list each)
EDISON = ["blackwing", "quickdraw", "frog_otk", "ed_vayu_turbo", "ed_hero_frog", "ed_gladiator_beast", "ed_frog_monarch", "ed_dragon_turbo", "ed_diva_hero", "ed_diva_zombie", "ed_hero_beat", "ed_machina_control", "ed_gigavise", "ed_fairy", "ed_zombie_teledad", "ed_lightsworn"]

CHALLENGERS = ["cat_control", "x_saber", "six_samurai", "agent",
               "dino_rabbit", "wind_up", "inzektor", "chaos_dragon",
               "dragon_ruler"]


def rules_for(*decks):
    """Rule set for a game: Master Rule 5 if either deck is from 2014 on
    (Pendulum, Link, the Extra Monster Zone), else the goat-era rules every
    game before them used. Old decks keep their period card texts either
    way."""
    return "mr5" if any(DECKS[d][2] == "modern" for d in decks) else "goat"


def duel_flags(rules):
    from .ocgcore import DUEL_MODE_GOAT, DUEL_MODE_MR5
    return DUEL_MODE_MR5 if rules == "mr5" else DUEL_MODE_GOAT


def load_deck(name, db):
    """(main, extra) for a registered deck. Goat lists resolve to the goat
    card pool's ids (2005 texts); lists from 2006 and earlier prefer goat
    then pre-errata entries ("ocg2000" lists the Vol. 6 local cards first); later ones take pre-errata texts where the
    database has them."""
    from .ocgcore import REPO
    path, _label, fmt = DECKS[name]
    path = os.path.join(REPO, path)
    if fmt == "goat":
        from .goat import GoatPool
        return GoatPool(db).load_decklist(path)
    return CardPool(db, goat_era=(fmt == "old"),
                    vol6=(fmt == "ocg2000")).load_decklist(path)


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
