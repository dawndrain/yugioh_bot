"""Gather the post-game reviews from recorded games into one Markdown page:
rulings that surprised a pilot (candidates for decks/notes/_rulings.txt,
after checking them), best and worst plays, and deck changes per deck.

  .venv/bin/python llm/collect_debriefs.py replays/llm/t4_goat_haiku_low
      [--out replays/llm/t4_goat_haiku_low/debriefs.md]
"""
import argparse
import collections
import glob
import json
import os

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = []
    for d in args.dirs:
        for f in sorted(glob.glob(os.path.join(d, "*_s*.json"))):
            try:
                with open(f) as fh:
                    g = json.load(fh)
            except (ValueError, OSError):
                continue
            for i, b in enumerate(g.get("debrief") or []):
                if b and not b.get("error"):
                    w = g.get("winner")
                    res = "won" if w == i else "lost" if w in (0, 1) else "drew"
                    rows.append(dict(file=os.path.basename(f), deck=g["decks"][i],
                                     opp=g["decks"][1 - i], model=g["models"][i],
                                     res=res, turns=g.get("turns"), **b))
    out = [f"# Post-game reviews ({len(rows)} from {len({r['file'] for r in rows})} games)", ""]
    out += ["## Rulings that surprised a pilot", "",
            "Check each against the card text and rulings before adding it to "
            "decks/notes/_rulings.txt: pilots also report their own mistakes "
            "as surprises.", ""]
    out += [f"- **{r['deck']}** vs {r['opp']} ({r['res']}, `{r['file']}`): "
            f"{r['rulings']}" for r in rows if r.get("rulings")]
    out += ["", "## Deck changes, by deck", ""]
    by = collections.defaultdict(list)
    for r in rows:
        if r.get("deck_change") and r["deck_change"].strip().lower() not in ("none", "none."):
            by[r["deck"]].append(r)
    for deck in sorted(by):
        out += [f"### {deck}", ""] + [
            f"- ({r['res']} vs {r['opp']}) {r['deck_change']}" for r in by[deck]] + [""]
    out += ["## Decisive and worst plays", ""]
    for r in rows:
        key, lab = (("decisive_play", "decisive") if r.get("decisive_play")
                    else ("best_play", "best"))  # older games asked for the best play
        out += [f"- `{r['file']}`, {r['deck']} ({r['res']}): **{lab}** "
                f"{r.get(key, '')} **worst** {r.get('worst_play', '')}"]
    path = args.out or os.path.join(args.dirs[0], "debriefs.md")
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"wrote {path}: {len(rows)} reviews")
