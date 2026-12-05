"""Rebuild the Claude duel theater page from every finished recording.

  .venv/bin/python viewer/build_llm_theater.py [--max 60]

Order: Yugi-Kaiba games, single games, tournament games (Fable first),
then the prompt experiments. Unfinished recordings are skipped.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--out", default="replays/llm/theater.html")
    args = ap.parse_args()
    groups = ["replays/llm/effort/*.json", "replays/llm/yk/*.json",
              "replays/llm/*.json",
              "replays/llm/t*_fable*/*_s*.json", "replays/llm/t*_haiku*/*_s*.json",
              "replays/llm/exp_*/s*.json"]
    files = []
    for g in groups:
        got = sorted(glob.glob(os.path.join(ROOT, g)), key=os.path.getmtime,
                     reverse=True)
        for f in got:
            try:
                with open(f) as fh:
                    if json.load(fh).get("finished"):
                        files.append(f)
            except (ValueError, OSError):
                pass
    files = files[:args.max]
    tourn = []
    for d in sorted(glob.glob(os.path.join(ROOT, "replays/llm/t*_*/summary.json"))):
        tourn += ["--tournament", os.path.dirname(d)]
    subprocess.run([sys.executable, os.path.join(HERE, "build_replays.py"),
                    "--template", "llm", "--gz", "--out",
                    os.path.join(ROOT, args.out)] + tourn + files, check=True)
