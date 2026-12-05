"""Build the training dashboard for a loop.py run directory.

Reads metrics.jsonl (one event per line from loop.py), eval/*.json
(matches.py outputs) and gen*/games.jsonl, and writes one self-contained
HTML page with the data embedded (publishable as an artifact). The same
page served from the run directory (python -m http.server -d runs/r1)
polls metrics.jsonl live instead.

Usage:
  python nn/viewer/build_dashboard.py --run runs/r1 --out runs/r1/dashboard.html
  bash cloud/pull_run.sh <host> <port> r1   # first, to mirror a remote run
"""
import argparse
import glob
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def load_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def collect(run_dir):
    events = load_jsonl(os.path.join(run_dir, "metrics.jsonl"))
    gens = {}
    config = None
    for e in events:
        k = e.get("kind")
        if k == "config":
            config = e
            continue
        g = e.get("gen")
        if g is None:
            continue
        slot = gens.setdefault(g, {})
        if k == "anchor" and "anchor" in slot:
            slot.setdefault("anchors_extra", []).append(e)  # 2nd+ anchors
            continue
        slot[k] = e
    # per-gen game stats from games.jsonl: deck matchups, lengths
    deck = {}
    for g in gens:
        games = load_jsonl(os.path.join(run_dir, f"gen{g}", "games.jsonl"))
        turns = [x.get("turns", 0) for x in games]
        gens[g]["games"] = dict(
            n=len(games),
            mean_turns=(sum(turns) / len(turns)) if turns else None,
            turns_hist=_hist(turns, 10, 12),
            secs=[x.get("secs", 0) for x in games][-400:],
        )
        for x in games:
            d = x.get("decks") or []
            if len(d) != 2:
                continue
            key = f"{d[0]}|{d[1]}"
            c = deck.setdefault(key, [0, 0, 0])
            c[min(x.get("winner", 2), 2)] += 1
    # latest anchor games detail
    latest = {}
    evs = sorted(glob.glob(os.path.join(run_dir, "eval", "gen*_*.json")),
                 key=lambda p: int(os.path.basename(p)[3:].split("_")[0]))
    if evs:
        with open(evs[-1]) as f:
            d = json.load(f)
        latest = dict(file=os.path.basename(evs[-1]), a=d.get("a"),
                      b=d.get("b"), games=d.get("games", [])[-60:])
    return dict(run=os.path.basename(os.path.abspath(run_dir)),
                config=config, gens=[dict(gen=g, **v) for g, v in
                                     sorted(gens.items())],
                deck=deck, latest=latest, built_at=time.time())


def _hist(values, width, nbins):
    bins = [0] * nbins
    for v in values:
        bins[min(int(v // width), nbins - 1)] += 1
    return dict(width=width, bins=bins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--theater", default="",
                    help="URL of the replay theater artifact; generations "
                         "with recordings in <run>/replays get game links")
    ap.add_argument("--mark", action="append", default=[],
                    help="gen=label: vertical marker for a config change")
    args = ap.parse_args()
    data = collect(args.run)
    data["marks"] = [dict(gen=int(x.split("=", 1)[0]), label=x.split("=", 1)[1])
                     for x in args.mark]
    data["theater"] = args.theater
    data["replays"] = sorted({f[:-5] for f in os.listdir(os.path.join(args.run, "replays"))
                              if f.endswith(".json")}) if os.path.isdir(os.path.join(args.run, "replays")) else []
    with open(os.path.join(HERE, "dashboard_template.html")) as f:
        tpl = f.read()
    html = tpl.replace("/*__DATA__*/null", json.dumps(data))
    with open(args.out, "w") as f:
        f.write(html)
    print(f"wrote {args.out}: {len(data['gens'])} generations")


if __name__ == "__main__":
    main()
