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
}

if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name, did in IDS.items():
        path = os.path.join(here, DECKS[name][0])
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
