"""Local checklist + receiver for capturing DuelingBook goat replays by hand.

DuelingBook protects replay data with a bot check that a person passes
and automation does not, so the capture is one click per replay in your
own browser: open a replay page, click the bookmarklet, and the page's
own replay object (window.deckData) is form-posted here (a new tab
that closes itself) and saved.

  /opt/anaconda3/envs/py312/bin/python dbook/receiver.py
  then open http://127.0.0.1:8765/  (the checklist)

The checklist lists every goat replay the Format Library indexes
(tournament games with deck types and rounds), greys out the ones already
saved, and shows the bookmarklet to drag to the bookmarks bar. Saved
replays go to dbook/replays/<duel_id>.json plus index.jsonl.
"""
import http.server
import json
import os
import re
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "replays")
INDEX = os.path.join(HERE, "fl_index.json")
FL = "https://formatlibrary.com/api/replays?filter=formatId:eq:8&limit=100&page={}"

BOOKMARKLET = (
    "javascript:(function(){var d=window.deckData;if(!d||!d.plays){alert('no replay loaded yet');return;}"
    "var m=location.search.match(/id=([0-9-]+)/);var id=m?m[1]:'unknown';"
    "var f=document.createElement('form');f.method='POST';f.target='_blank';"
    "f.action='http://127.0.0.1:8765/save/'+id;var t=document.createElement('textarea');"
    "t.name='data';t.value=JSON.stringify(d);f.appendChild(t);document.body.appendChild(f);f.submit();f.remove();})();")


def load_index():
    if os.path.exists(INDEX):
        with open(INDEX) as f:
            return json.load(f)
    rows = []
    for page in range(1, 200):
        with urllib.request.urlopen(FL.format(page), timeout=30) as r:
            batch = json.load(r)
        if not batch:
            break
        rows += batch
    with open(INDEX, "w") as f:
        json.dump(rows, f)
    return rows


def duel_id(url):
    m = re.search(r"[?&]id=([0-9-]+)", url)
    return m.group(1) if m else None


class H(http.server.BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        if "form" in self.headers.get("Content-Type", ""):
            body = urllib.parse.parse_qs(body.decode())["data"][0].encode()
        did = self.path.split("/save/")[-1].strip("/")
        if not re.fullmatch(r"[0-9-]+", did):
            did = "unnamed"
        os.makedirs(OUT, exist_ok=True)
        try:
            data = json.loads(body)
            plays = len(data.get("plays", []))
        except ValueError:
            plays = -1
        with open(os.path.join(OUT, did + ".json"), "wb") as f:
            f.write(body)
        meta = next((r for r in load_index() if duel_id(r["url"]) == did), {})
        with open(os.path.join(OUT, "index.jsonl"), "a") as f:
            f.write(json.dumps(dict(duel_id=did, plays=plays,
                                    **{k: meta.get(k) for k in (
                                        "winnerName", "loserName",
                                        "winningDeckTypeName",
                                        "losingDeckTypeName",
                                        "eventAbbreviation", "roundName",
                                        "publishDate")})) + "\n")
        print(f"saved {did} ({plays} plays)", flush=True)
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(
            f"<!doctype html><meta charset='utf-8'><title>saved {did}</title>"
            f"<body style='font:20px -apple-system,sans-serif;padding:40px'>"
            f"saved {did} ({plays} plays). <a href='/'>checklist</a>"
            f"<script>setTimeout(function(){{window.close()}},1200)</script>".encode())

    def do_GET(self):
        rows = load_index()
        have = set()
        if os.path.isdir(OUT):
            have = {f[:-5] for f in os.listdir(OUT) if f.endswith(".json")}
        items = []
        for r in rows:
            did = duel_id(r["url"])
            done = did in have
            ev = " ".join(str(r.get(k) or "") for k in ("eventAbbreviation", "roundName")).strip() or "misc"
            items.append(
                f'<li class="{"done" if done else ""}"><a href="{r["url"]}" '
                f'target="_blank" rel="noopener">{ev}: {r.get("winningDeckTypeName") or "?"} beat '
                f'{r.get("losingDeckTypeName") or "?"} ({r.get("winnerName") or "?"} vs '
                f'{r.get("loserName") or "?"})</a></li>')
        html = f"""<!doctype html><meta charset="utf-8"><title>Goat replay capture</title>
<style>body{{font:15px/1.4 -apple-system,sans-serif;max-width:900px;margin:30px auto;padding:0 16px}}
li.done a{{color:#999;text-decoration:line-through}} li{{margin:2px 0}} .bm{{display:inline-block;padding:6px 12px;background:#2a5;color:#fff;border-radius:6px;font-weight:600}}
</style>
<h1>Goat replay capture</h1>
<p><b>{len(have)}</b> of <b>{len(rows)}</b> Format Library goat replays saved to dbook/replays/.</p>
<p>1. Drag this to your bookmarks bar: <a class="bm" href="{BOOKMARKLET}">save goat replay</a><br>
2. Open a replay below (it opens in a new tab), wait for the duel to appear, click the bookmark once. The tab title changes to "saved".<br>
3. Reload this page to see progress. Done ones are greyed out.</p>
<ul>{''.join(items)}</ul>"""
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode())

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    load_index()
    print("checklist at http://127.0.0.1:8765/  (Ctrl-C to stop)", flush=True)
    http.server.HTTPServer(("127.0.0.1", 8765), H).serve_forever()
