"""Rebuild the Claude duel theater page from every finished recording.

  .venv/bin/python viewer/build_llm_theater.py [--max 60]

Order: the Fable cross-format games, the later-format challengers against
Chaos Turbo, the Goat round robin (Haiku, with the Kuhb Games decks), Yugi-Kaiba games, single games, other tournament games (Fable
first), then the prompt experiments. Unfinished recordings are skipped.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--out", default="replays/llm/theater.html")
    ap.add_argument("--split", default=None, help="write a multi-file page "
                    "(for publishing many games) into this directory")
    args = ap.parse_args()
    groups = ["replays/llm/t2_fable*/*_s*.json", "replays/llm/t3_frogfix_fable*/*_s*.json",
              "replays/llm/t4_challengers*/*_s*.json", "replays/llm/t4_goat_haiku_low/*_s*.json",
              "replays/llm/effort/*.json",
              "replays/llm/yk/*.json", "replays/llm/*.json",
              "replays/llm/t1_fable*/*_s*.json", "replays/llm/t*_haiku*/*_s*.json",
              "replays/llm/exp_*/s*.json"]
    files = []
    for g in groups:
        got = sorted(glob.glob(os.path.join(ROOT, g)), key=os.path.getmtime,
                     reverse=True)
        for f in got:
            if f in files:
                continue
            try:
                with open(f) as fh:
                    if json.load(fh).get("finished"):
                        files.append(f)
            except (ValueError, OSError):
                pass
    files = files[:args.max]
    with open(os.path.join(ROOT, "evals", "misplays.json")) as fh:
        for c in json.load(fh):  # flagged games are always on the page
            f = os.path.join(ROOT, c["file"])
            if f not in files and os.path.exists(f):
                files.append(f)
    tourn = []
    # newest round first, Fable before Haiku within a round
    for d in sorted(glob.glob(os.path.join(ROOT, "replays/llm/t*_*/summary.json")),
                    key=lambda p: (-int(re.search(r"/t(\d+)_", p).group(1)), "haiku" in p)):
        tourn += ["--tournament", os.path.dirname(d)]
    subprocess.run([sys.executable, os.path.join(HERE, "build_replays.py"),
                    "--template", "llm", "--gz", "--highlights",
                    os.path.join(ROOT, "evals", "misplays.json")]
                   + (["--split", os.path.join(ROOT, args.split)] if args.split else [])
                   + ["--out", os.path.join(ROOT, args.out)] + tourn + files,
                   check=True)
