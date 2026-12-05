"""Assemble the Goat Lab artifact page: template + selected replays.

Usage: .venv/bin/python viewer/build_goat_lab.py --out <path>
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GAMES = [
    ("gen6_search_vs_script", "Search v2 + RL gen 6 beats the script",
     "Gumbel search (48 sims) over process snapshots, guided by the "
     "generation-6 net from the vast.ai loop, wins a 54-turn goat mirror "
     "against the scripted agent"),
    ("gs48_vs_script", "Script-prior Gumbel search vs script",
     "The new search with the scripted agent as its prior (the +58 Elo "
     "entrant) closes out chaos turbo in five turns"),
    ("scriptv3_warrior", "Script v3: warrior vs goat",
     "Warrior toolbox beatdown curving out — a 10-turn blitz"),
    ("scriptv3_gt", "Script v3: goat vs turbo",
     "The rebuilt script after Dawn's play-review (WindBot battle logic, "
     "Sinister returns, no tribute-sets)"),
    ("scriptv3_mirror", "Script v3: goat mirror",
     "Goat control mirror — now ends by damage, not deck-out"),
    ("v3ch_vs_script", "v3ch clone beats its teacher",
     "The honest clone (no peeking at hidden cards) grinds out a 56-turn "
     "goat mirror against the omniscient script"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(os.path.join(ROOT, "nn/viewer/goat_lab_template.html")) as f:
        html = f.read()
    payload = []
    for name, title, note in GAMES:
        with open(os.path.join(ROOT, "replays", name + ".json")) as f:
            payload.append({"title": title, "note": note,
                            "data": json.load(f)})
    blob = json.dumps(payload).replace("</", "<\\/")
    html = html.replace("__REPLAYS_JSON__", blob)
    with open(args.out, "w") as f:
        f.write(html)
    print(f"wrote {args.out} ({len(html)//1024} KB, {len(payload)} replays)")


if __name__ == "__main__":
    main()
