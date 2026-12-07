"""Build the deck browser: every registered deck, with card text and the
record each deck has in our Claude games.

  .venv/bin/python viewer/build_deck_browser.py [--out replays/llm/decks_site]

Writes index.html (viewer/decks_template.html), decks.json and b/<n>.json
(card pictures, base64 in bundles, from the YGOPRODeck CDN, cached in viewer/card_cache) into --out.
"""
import argparse
import base64
import collections
import glob
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "llm"))

from ygo.ocgcore import CoreLib  # noqa: E402
from ygo.pool import DECKS, load_deck  # noqa: E402
from ygo.llmagent import clean  # noqa: E402
from build_replays import fetch  # noqa: E402

RUNS = {  # recorded round robins whose results go on each deck's page
    "t2_fable_high": "Fable, high effort, cross-format field",
    "t2_haiku_low": "Haiku, cross-format field",
    "t3_frogfix_haiku_low": "Haiku, Frog rerun",
    "t4_goat_haiku_low": "Haiku, Goat field",
    "t4_challengers_haiku_low": "Haiku, vs Chaos Turbo",
    "t3_frogfix_fable_high": "Fable, high effort, Frog rerun",
    "t4_challengers_fable_high": "Fable, high effort, vs Chaos Turbo",
}
RACES = {1: "Warrior", 2: "Spellcaster", 4: "Fairy", 8: "Fiend", 0x10: "Zombie",
         0x20: "Machine", 0x40: "Aqua", 0x80: "Pyro", 0x100: "Rock",
         0x200: "Winged Beast", 0x400: "Plant", 0x800: "Insect",
         0x1000: "Thunder", 0x2000: "Dragon", 0x4000: "Beast",
         0x8000: "Beast-Warrior", 0x10000: "Dinosaur", 0x20000: "Fish",
         0x40000: "Sea Serpent", 0x80000: "Reptile", 0x100000: "Psychic",
         0x200000: "Divine-Beast"}
ATTRS = {1: "EARTH", 2: "WATER", 4: "FIRE", 8: "WIND", 0x10: "LIGHT",
         0x20: "DARK", 0x40: "DIVINE"}


def group(key, fmt):
    if key.startswith("kuhb_"):
        return "Kuhb Games"
    if key.startswith("yk_"):
        return "Yugi-Kaiba"
    if fmt == "goat":
        return "Goat tournaments"
    return "Other formats"


def card_info(db, c):
    r = db.cards.get(c) or {}
    t = r.get("type", 0)
    kind = "m" if t & 1 else "s" if t & 2 else "t"
    sub = ("xyz" if t & 0x800000 else "synchro" if t & 0x2000 else
           "fusion" if t & 0x40 else "ritual" if t & 0x80 else
           "normal" if (t & 1 and t & 0x10 and not t & 0x20) else
           "effect" if t & 1 else "")
    if kind == "s":
        sub = ("quick" if t & 0x10000 else "continuous" if t & 0x20000 else
               "equip" if t & 0x40000 else "field" if t & 0x80000 else
               "ritual" if t & 0x80 else "")
    if kind == "t":
        sub = ("continuous" if t & 0x20000 else "counter" if t & 0x100000 else "")
    out = dict(n=clean(db.name(c)), k=kind, s=sub, x=db.text(c),
               i=r.get("alias") or c)  # picture id: the original printing
    if kind == "m":
        out.update(l=r.get("level", 0) & 0xFF, a=r.get("atk"), d=r.get("def_"),
                   r=RACES.get(r.get("race"), ""), at=ATTRS.get(r.get("attribute"), ""))
    return out


def source(key, path):
    """(text, url) saying where the list came from."""
    with open(os.path.join(ROOT, path)) as f:
        head = f.readline().strip()
    m = re.search(r"youtu\.be/([\w-]{11})", head)
    if m:
        t = re.search(r'from the video "(.*)" \((\d{4}-\d\d-\d\d)', head)
        return (f"Kuhb Games video, {t.group(2)}: {t.group(1)}" if t else
                "Kuhb Games video", f"https://youtu.be/{m.group(1)}")
    from fetch_decks import IDS
    if key in IDS:
        stem = os.path.basename(path)[:-4]
        ev = stem[len(key) + 1:] if stem.startswith(key + "_") else stem
        ev = ev.replace("_", ", ").upper().replace("ST", "st").replace(
            "ND", "nd").replace("RD", "rd").replace("TH", "th")
        return (f"Format Library deck {IDS[key]} ({ev})",
                f"https://www.formatlibrary.com/decks/{IDS[key]}")
    if head.startswith("#") and len(head) > 8:
        return head.lstrip("#").strip(), None
    return os.path.basename(path), None


def records():
    """{deck: [[run label, wins, losses, draws], ...]} from recorded runs."""
    out = collections.defaultdict(list)
    for run, label in RUNS.items():
        tally = collections.defaultdict(lambda: [0, 0, 0])
        files = glob.glob(os.path.join(ROOT, "replays", "llm", run, "*_s*.json"))
        for f in files:
            try:
                with open(f) as fh:
                    g = json.load(fh)
            except (ValueError, OSError):
                continue
            if not g.get("finished"):
                continue
            w = g.get("winner")
            for i, d in enumerate(g["decks"]):
                tally[d][0 if w == i else 1 if w in (0, 1) else 2] += 1
        for d, (wn, ls, dr) in tally.items():
            out[d].append([label, wn, ls, dr])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "replays", "llm", "decks_site"))
    ap.add_argument("--bundles", type=int, default=250,
                    help="picture bundles (b/<n>.json); keep files under 256")
    args = ap.parse_args()
    db = CoreLib(verbose_errors=False).db
    rec = records()
    cards, decks = {}, []
    for key, (path, label, fmt) in DECKS.items():
        main, extra = load_deck(key, db)
        for c in main + extra:
            if str(c) not in cards:
                cards[str(c)] = card_info(db, c)
        cnt = lambda ids: [[str(c), n] for c, n in collections.Counter(ids).items()]
        src, url = source(key, path)
        raw = open(os.path.join(ROOT, path)).read()
        ydk = "#main\n" + raw.split("#main", 1)[1] if "#main" in raw else raw
        name, _, tag = label.rpartition(" (")
        tag = tag.rstrip(")")
        when = re.search(r"\((\d{4}-\d\d-\d\d), youtu", raw.split("\n", 1)[0])
        if key.startswith("kuhb_"):
            tag = ("video " + when.group(1) if when else "") + (
                ", Edison format" if "Edison" in tag else "")
        decks.append(dict(key=key, label=label, name=name or label, tag=tag,
                          group=group(key, fmt),
                          src=src, url=url, main=cnt(main), extra=cnt(extra),
                          rec=rec.get(key, []), ydk=ydk.strip() + "\n"))
    # pictures: packed into bundles (an artifact holds at most 512 files);
    # cards are ordered by the first deck (in the page's order) that plays
    # them, so a deck's pictures sit in a few neighbouring bundles
    order = {g: i for i, g in enumerate(["Goat tournaments", "Kuhb Games",
                                          "Other formats", "Yugi-Kaiba"])}
    shown = sorted(decks, key=lambda d: (order[d["group"]], d["name"].lower()))
    freq = collections.Counter(c for d in decks for c, _ in d["main"] + d["extra"])
    first = {}
    for i, d in enumerate(shown):
        for c, _ in d["main"] + d["extra"]:
            first.setdefault(c, i)
    pics, missing = {}, []
    for c in sorted(cards, key=lambda c: (-(freq[c] >= 12), first[c], -freq[c])):
        info = cards[c]
        if info["i"] in pics:
            continue
        src = fetch(info["i"])
        if src:
            with open(src, "rb") as f:
                pics[info["i"]] = base64.b64encode(f.read()).decode()
        else:
            missing.append(info["n"])
    ids = list(pics)
    per = -(-len(ids) // args.bundles)
    bdir = os.path.join(args.out, "b")
    shutil.rmtree(bdir, ignore_errors=True)
    os.makedirs(bdir)
    where = {}
    for k in range(0, len(ids), per):
        with open(os.path.join(bdir, f"{k // per}.json"), "w") as f:
            json.dump({str(i): pics[i] for i in ids[k:k + per]}, f)
        for i in ids[k:k + per]:
            where[i] = k // per
    for info in cards.values():
        info["b"] = where.get(info["i"])
    if missing:
        print(f"no picture for {len(missing)} cards: {', '.join(sorted(missing)[:20])}")
    with open(os.path.join(args.out, "decks.json"), "w") as f:
        json.dump(dict(decks=decks, cards=cards), f, separators=(",", ":"))
    shutil.copy(os.path.join(HERE, "decks_template.html"),
                os.path.join(args.out, "index.html"))
    print(f"wrote {args.out}: {len(decks)} decks, {len(cards)} cards, "
          f"{os.path.getsize(os.path.join(args.out, 'decks.json')) // 1024} KB")
