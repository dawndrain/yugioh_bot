"""Download the registered decklists from Format Library.

  .venv/bin/python llm/fetch_decks.py            # fetch any that are missing

Finding lists: https://formatlibrary.com/api/formats gives format ids,
/api/decks?filter=formatId:eq:<id>&limit=100&page=<n> lists decks (type,
placement, event), /api/decks/<id> has the ydk.
"""
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ygo.pool import DECKS

# registry name -> Format Library deck id
IDS = {
    "teledad": 3496, "yata_chaos": 3005, "chaos_return": 3032,
    "perfect_circle": 2188, "gladiator_beast": 3480, "lightsworn": 25416,
    "blackwing": 39225, "quickdraw": 2981, "frog_otk": 50659,
    "infernity": 25843, "tengu_plant": 79509,
    "yk_soul_control": 38208, "yk_stall_mill": 5990, "yk_vanilla_beat": 2402,
    "yk_stall_burn": 6007, "yk_umi_beat": 5994, "yk_exodia": 77084,
    "yk_dragon_turbo": 2743, "yk_last_will": 5956,
    "chaos_control": 87358, "chaos_recruiter": 88425, "earth_last_will":
    40433, "goat_exodia": 65420, "reasoning_gate": 69677, "stein_gate":
    84894, "cat_otk": 67362, "relinquished": 88980, "goat_zombie": 70912,
    "flip_warrior": 55462, "drain_burn": 55433, "gravekeeper": 58814,
    "goat_monarch": 89718, "stein_otk": 46040, "empty_jar": 68898,
    "library_ftk": 20854,
    "cat_control": 25703, "x_saber": 26077, "six_samurai": 26873, "agent":
    35168, "dino_rabbit": 30493, "wind_up": 35090, "inzektor": 2758,
    "chaos_dragon": 35025, "dragon_ruler": 37314,
    "ed_vayu_turbo": 26032,
    "ed_hero_frog": 41697,
    "ed_gladiator_beast": 36063,
    "ed_frog_monarch": 42880,
    "ed_dragon_turbo": 74819,
    "ed_diva_hero": 59012,
    "ed_diva_zombie": 73950,
    "ed_hero_beat": 21290,
    "ed_machina_control": 43380,
    "ed_gigavise": 63845,
    "ed_fairy": 68153,
    "ed_zombie_teledad": 31279,
    "ed_lightsworn": 39883,
    "ocg_exodia": 73596,
    "wcs03_hand_control": 3002,
    "wcs03_tomato_control": 3003,
    "usnc05_goat_control": 4091,
    "usnc06_chaos_return": 22434,
    "md_chaos_shaddoll": 3114,
    "md_nekroz": 41217,
    "md_pepe": 42740,
    "md_zoodiac": 49641,
    "md_sky_striker": 87267,
    "md_tearlaments": 49957,
    "md_kashtira": 48958,
    "md_snake_eye": 38686,
}

if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name, did in IDS.items():
        path = os.path.join(here, DECKS[name][0])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            continue
        req = urllib.request.Request(
            f"https://formatlibrary.com/api/decks/{did}",
            headers={"User-Agent": "deck-fetch/1.0"})
        d = json.load(urllib.request.urlopen(req, timeout=40))
        with open(path, "w") as f:
            f.write(d["ydk"].rstrip() + "\n")
        print(f"{name}: {d.get('deckTypeName')} by {d.get('builderName')}, "
              f"{d.get('eventAbbreviation')} place {d.get('placement')} -> {path}")
