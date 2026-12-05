"""Collect DuelingBook goat replays listed by the Format Library.

Format Library (formatlibrary.com) indexes goat tournament replays with
their DuelingBook URLs, deck types, event and round. DuelingBook serves a
replay's data through a Cloudflare Turnstile check that a real browser
passes invisibly, so this script opens each replay page in a headed
Chromium (Playwright), waits for the page's own /view-replay request, and
saves that response. One page load per replay, several seconds apart:
human pace, no token automation.

Output: dbook/replays/<duel_id>.json (the raw replay) and
dbook/replays/index.jsonl (one line per replay with Format Library
metadata). Resumable: already-saved ids are skipped.

Usage:
  /opt/anaconda3/envs/py312/bin/python dbook/collect.py --max 100 --delay 8
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "replays")
FL = "https://formatlibrary.com/api/replays?filter=formatId:eq:8&limit=100&page={}"


def fl_index():
    rows = []
    for page in range(1, 200):
        with urllib.request.urlopen(FL.format(page), timeout=30) as r:
            batch = json.load(r)
        if not batch:
            break
        rows += batch
    return rows


def duel_id(url):
    m = re.search(r"[?&]id=([0-9-]+)", url)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=50, help="replays this run")
    ap.add_argument("--delay", type=float, default=8.0,
                    help="seconds between page loads (jittered)")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright
    os.makedirs(OUT, exist_ok=True)
    rows = fl_index()
    have = {f[:-5] for f in os.listdir(OUT) if f.endswith(".json")}
    todo = [r for r in rows if duel_id(r["url"]) and duel_id(r["url"]) not in have]
    print(f"index: {len(rows)} replays, {len(have)} saved, {len(todo)} to do",
          flush=True)
    done = fails = 0
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(
            os.path.join(HERE, ".browser"), headless=args.headless,
            channel="chrome",  # the real Chrome passes the challenge; bundled Chromium did not
            viewport={"width": 1280, "height": 900})
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        for r in todo[:args.max]:
            did = duel_id(r["url"])
            t0 = time.time()
            try:
                with page.expect_response(
                        lambda resp: "view-replay" in resp.url,
                        timeout=60000) as info:
                    page.goto(r["url"], wait_until="domcontentloaded")
                resp = info.value
                body = resp.text()
                data = json.loads(body)
                if "plays" not in data:
                    raise RuntimeError(f"no plays in response ({body[:80]})")
                with open(os.path.join(OUT, did + ".json"), "w") as f:
                    f.write(body)
                meta = {k: r.get(k) for k in (
                    "id", "url", "winnerName", "loserName",
                    "winningDeckTypeName", "losingDeckTypeName",
                    "eventAbbreviation", "eventId", "roundName",
                    "publishDate")}
                meta.update(duel_id=did, format=data.get("format"),
                            plays=len(data["plays"]), date=data.get("date"))
                with open(os.path.join(OUT, "index.jsonl"), "a") as f:
                    f.write(json.dumps(meta) + "\n")
                done += 1
                print(f"[{done}] {did} {r['eventAbbreviation']} "
                      f"{r['roundName']}: {r['winningDeckTypeName']} beat "
                      f"{r['losingDeckTypeName']}, {len(data['plays'])} plays,"
                      f" format {data.get('format')} [{time.time()-t0:.1f}s]",
                      flush=True)
            except Exception as e:
                fails += 1
                print(f"fail {did}: {str(e)[:120]}", flush=True)
                if fails >= 5 and done == 0:
                    print("too many failures, stopping", flush=True)
                    break
            time.sleep(args.delay * random.uniform(0.7, 1.4))
        ctx.close()
    print(f"saved {done}, failed {fails}; total on disk "
          f"{len([f for f in os.listdir(OUT) if f.endswith('.json')])}")


if __name__ == "__main__":
    main()
