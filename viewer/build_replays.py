"""Assemble the Goat Replay Theater page: replay records + card images.

Card images come from the YGOPRODeck CDN (small 168x245 JPEGs, ~20 KB),
fetched once per card into viewer/card_cache/ and embedded as data URIs
for only the cards that appear in the selected replays, so the page stays
self-contained (an artifact cannot load external images).

Usage:
  .venv/bin/python viewer/build_replays.py --out replays/theater.html \
      replays/a.json "Title A" "note" replays/b.json "Title B" "note" ...
"""
import argparse
import base64
import gzip
import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "card_cache")
CDN = "https://images.ygoprodeck.com/images/cards_small/{}.jpg"


def fetch(img_id):
    path = os.path.join(CACHE, f"{img_id}.jpg")
    if os.path.exists(path) and os.path.getsize(path) > 500:
        return path
    os.makedirs(CACHE, exist_ok=True)
    try:
        req = urllib.request.Request(CDN.format(img_id),
                                     headers={"User-Agent": "goat-lab/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            data = r.read()
        if len(data) > 500:
            with open(path, "wb") as f:
                f.write(data)
            return path
    except Exception as e:
        print(f"  no image for {img_id}: {e}", file=sys.stderr)
    return None


_DB = []


def _db():
    if not _DB:
        sys.path.insert(0, os.path.dirname(HERE))
        from ygo.ocgcore import CardDatabase
        _DB.append(CardDatabase())
    return _DB[0]


def _CleanDB(db):
    from ygo.llmagent import _CleanDB as C
    return C(db)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", help="existing theater page whose replays are "
                    "appended after the new items (their images are reused)")
    ap.add_argument("--keep-max", type=int, default=99,
                    help="with --keep: carry over at most this many old entries "
                         "(the page must stay under the 16 MB artifact limit)")
    ap.add_argument("--from-dir", help="directory of gen<G>_<kind>.json "
                    "recordings (cloud/record_gens.sh); newest gens first")
    ap.add_argument("--recent", type=int, default=20,
                    help="with --from-dir: how many generations to include")
    ap.add_argument("--gz", action="store_true",
                    help="embed each game gzip+base64 (about 15x smaller); "
                         "the page inflates a game when it is selected")
    ap.add_argument("--template", default="replay", choices=["replay", "llm"],
                    help="llm: the Claude-vs-Claude page (llm_duel.py "
                         "records); items are then just paths")
    ap.add_argument("--tournament", action="append", default=[],
                    help="llm template: a llm_tournament.py output directory "
                         "whose ladder and matchup grid go on the page")
    ap.add_argument("--highlights", help="llm template: evals/misplays.json; "
                    "cases whose game is on the page get a jump-to entry")
    ap.add_argument("--split", help="write a multi-file page into this "
                    "directory (index.html, g/<game>.json, img/<id>.jpg) "
                    "instead of one self-contained file; games load on demand")
    ap.add_argument("items", nargs="*", help="path title note, repeated")
    args = ap.parse_args()
    if args.template == "llm":
        items = []
        for path in args.items:
            with open(path) as fh:
                d = json.load(fh)
            a, b = d["players"]
            w = d.get("winner")
            res = ("unfinished" if not d.get("finished", True) else "draw"
                   if w in (2, None) else f"{d['players'][w].split(' · ')[0]} wins")
            items += [path, f"{a}  vs  {b}  (seed {d['seed']})", res]
        args.items = items
    if len(args.items) % 3:
        raise SystemExit("items must be path title note triples")
    KINDS = {"self": ("self-play", "the generation's net searching both sides"),
             "script": ("vs script bot", "the generation's net (search) against the scripted agent"),
             "gs48": ("vs script-prior search", "the net's prior against the script's prior in the same search")}
    def matchup(d):
        a, b = [x.replace("_", " ") for x in (d.get("decks") or ["?", "?"])]
        return f"{a} mirror" if a == b else f"{a} vs {b}"
    if args.from_dir:
        files = []
        for f in os.listdir(args.from_dir):
            m = re.match(r"gen(\d+)_(self|script|gs48)\.json$", f)
            if m:
                files.append((int(m.group(1)), m.group(2), os.path.join(args.from_dir, f)))
        gens = sorted({g for g, _, _ in files}, reverse=True)[:args.recent]
        order = {"self": 0, "script": 1, "gs48": 2}
        for g in gens:
            for gg, kind, path in sorted(files, key=lambda t: order[t[1]]):
                if gg != g:
                    continue
                with open(path) as fh:
                    d = json.load(fh)
                who = "draw" if d.get("winner") in (2, None) else ("net wins" if d["winner"] == 0 else ("opponent wins" if kind != "self" else "player 1 wins"))
                args.items += [path, f"gen {g} · {KINDS[kind][0]}, {matchup(d)}",
                               f"{KINDS[kind][1]}; {who} in {d.get('turns')} turns"]
    replays = []
    images = {}
    kept = None
    if args.keep:
        with open(args.keep) as f:
            old = f.read()
        a = old.index("const DATA = ") + len("const DATA = ")
        b = old.index("\n", a)
        kept = json.loads(old[a:b].rstrip(";").replace("<\\/", "</"))
        for r in kept["replays"]:
            r.setdefault("key", re.sub(r"[^a-z0-9]+", "_", r["title"].lower()))
            if args.gz and r.get("data") is not None:
                r["gz"] = base64.b64encode(gzip.compress(
                    json.dumps(r.pop("data"), separators=(",", ":")).encode(), 9)).decode()
    for i in range(0, len(args.items), 3):
        path, title, note = args.items[i:i + 3]
        with open(path) as f:
            d = json.load(f)
        if args.template == "llm":
            # the Extra Decks, for the hover pile (older recordings only
            # counted them; the starting lists are in the replay header)
            for _main, extra in (d.get("replay") or {}).get("decks", []):
                for code in extra:
                    if str(code) not in d["cards"]:
                        row = _db().cards.get(code)
                        d["cards"][str(code)] = dict(
                            name=_CleanDB(_db()).name(code),
                            img=(row["alias"] if row and row["alias"] else code),
                            type=row["type"] if row else 0)
            for code, info in d["cards"].items():
                if "text" not in info:
                    info["text"] = _db().text(int(code))
                    info["line"] = _CleanDB(_db()).summary(int(code)).partition(" — ")[2]
        key = re.sub(r"\.json$", "", os.path.basename(path))
        entry = dict(title=title, note=note, key=key)
        if args.gz:
            entry["gz"] = base64.b64encode(gzip.compress(
                json.dumps(d, separators=(",", ":")).encode(), 9)).decode()
        else:
            entry["data"] = d
        replays.append(entry)
        for code, info in d["cards"].items():
            img_id = info["img"]
            if img_id in images:
                continue
            p = fetch(img_id)
            if p:
                with open(p, "rb") as f:
                    images[img_id] = ("data:image/jpeg;base64,"
                                      + base64.b64encode(f.read()).decode())
    if kept:
        new_titles = {r["title"] for r in replays}
        replays += [r for r in kept["replays"]
                    if r["title"] not in new_titles][:args.keep_max]
        for k, v in kept["images"].items():
            images.setdefault(k, v)
    with open(os.path.join(HERE, f"{args.template}_template.html")) as f:
        html = f.read()
    extra = {}
    if args.tournament:
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "llm"))
        sys.path.insert(0, os.path.dirname(HERE))
        import llm_tournament as lt
        extra["tournaments"] = []
        for tdir in args.tournament:
            with open(os.path.join(tdir, "summary.json")) as fh:
                td = json.load(fh)
            saved = os.path.join(os.path.dirname(HERE), "results",
                                 os.path.basename(tdir.rstrip("/")) + ".json")
            if os.path.exists(saved):  # the ladder as reported
                with open(saved) as fh:
                    summ = json.load(fh)
                if summ.get("games") != sum("error" not in r for r in td["results"]):
                    summ = lt.summarize(td["results"], td["decks"], reps=100)
            else:
                summ = lt.summarize(td["results"], td["decks"], reps=100)
            rnd = re.match(r"t(\d+)_", os.path.basename(tdir.rstrip("/")))
            label = {"1": "round 1 (before the harness fixes)",
                     "2": "round 2"}.get(rnd.group(1) if rnd else "", "")
            games = [dict(a=r["job"]["deck0"], b=r["job"]["deck1"],
                          w=r["winner"], turns=r["turns"],
                          key=re.sub(r"\.json$", "", os.path.basename(r["job"]["out"])))
                     for r in td["results"] if "error" not in r]
            extra["tournaments"].append(dict(
                spec=td["spec"], label=label, games=games, ladder=summ["ladder"],
                n=summ["games"], cost=summ["cost_usd"],
                first=summ["first_player_score"], turns=summ["mean_turns"]))
    if args.highlights:
        root = os.path.dirname(HERE)
        with open(args.highlights) as fh:
            cases = json.load(fh)
        runs = []
        for rf in sorted(os.listdir(os.path.join(root, "results"))):
            if rf.startswith("misplay_eval") and rf.endswith(".json"):
                with open(os.path.join(root, "results", rf)) as fh:
                    runs += json.load(fh)
        keys = {r["key"] for r in replays}
        extra["highlights"] = []
        for c in cases:
            key = re.sub(r"\.json$", "", os.path.basename(c["file"]))
            if key not in keys:
                continue
            rates = {}
            for r in runs:
                if r["id"] == c["id"] and (r["calls"] or r["cost"]) \
                        and not r.get("rulings"):
                    w = rates.setdefault(r["spec"], [0, 0])
                    w[0] += bool(r["failed"])
                    w[1] += 1
            extra["highlights"].append(dict(
                id=c["id"], key=key, step=c["step"], deck=c["deck"],
                what=c["what"], rates=rates))
    if args.split:
        # a handful of bundles rather than one file per game and per card:
        # games are fetched a bundle at a time when first opened, pictures
        # in the background after the page is up
        os.makedirs(args.split, exist_ok=True)
        per = 12
        for k in range(0, len(replays), per):
            bundle = {}
            for r in replays[k:k + per]:
                if r.get("gz") is None:
                    r["gz"] = base64.b64encode(gzip.compress(json.dumps(
                        r.pop("data"), separators=(",", ":")).encode(), 9)).decode()
                bundle[r["key"]] = r.pop("gz")
                r["bundle"] = f"games{k // per:02d}.json"
            with open(os.path.join(args.split, f"games{k // per:02d}.json"), "w") as fh:
                json.dump(bundle, fh)
        ids = sorted(images)
        nb = 4
        extra["imageBundles"] = []
        for k in range(nb):
            part = {i: images[i].split(",", 1)[1] for i in ids[k::nb]}
            with open(os.path.join(args.split, f"cards{k}.json"), "w") as fh:
                json.dump(part, fh)
            extra["imageBundles"].append(f"cards{k}.json")
        images = {}
        args.out = os.path.join(args.split, "index.html")
    blob = json.dumps({"replays": replays, "images": images, **extra})
    blob = blob.replace("</", "<\\/")
    html = html.replace("/*__DATA__*/null", blob)
    with open(args.out, "w") as f:
        f.write(html)
    print(f"wrote {args.out}: {len(replays)} replays, {len(images)} card "
          f"images, {len(html)//1024} KB")


if __name__ == "__main__":
    main()
