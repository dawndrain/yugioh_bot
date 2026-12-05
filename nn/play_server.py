"""Play against the bots (or a Claude model) in your browser.

  .venv/bin/python nn/play_server.py                  # then open http://localhost:8787
  .venv/bin/python nn/play_server.py --opponent claude --deck chaos_turbo --second

The page has a setup bar: pick your deck, the opponent's deck, the
opponent (any arena spec: script, gs48, gy48e6:runs/r7/models/gen25.pt,
claude, claude:opus:high ...), and whether you go first. You
see only what your seat is entitled to: your hand, both boards with the
opponent's set cards face-down, both graveyards, counts; the log never
names the opponent's draws. Each decision lists your legal options as
buttons. The bot moves in a background thread, so the page keeps polling
while a slow opponent (Claude) thinks; its table talk lands in the log.
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from arena import DECKS, make_agent
from ygo.describe import describe, option_card, prompt_title
from ygo.duel import Duel, candidate_responses
from ygo.goat import GoatPool
from ygo.messages import SelectPlace
from ygo.ocgcore import CoreLib
from ygo.render import Narrator
from ygo.state import snapshot

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HTML_PATH = os.path.join(HERE, "viewer", "play.html")
sys.path.insert(0, os.path.join(ROOT, "viewer"))
from build_replays import fetch as fetch_card_image  # noqa: E402 (card_cache + CDN)

# opponent presets offered by the page (any arena spec also works)
PRESETS = [
    ("script", "Scripted goat player (fast)"),
    ("gs48e6", "Search, expert priors, 48 sims"),
    ("gy48e6:runs/r7/models/gen25.pt", "Search + self-play net (r7 gen25), 48 sims"),
    ("gy128e6:runs/r7/models/gen25.pt", "Search + self-play net, 128 sims (slower, stronger)"),
    ("claude", "Claude Sonnet (medium effort)"),
    ("claude:fable:low", "Claude Fable (low effort)"),
    ("claude:opus:medium", "Claude Opus (medium effort)"),
    ("claude:haiku:low", "Claude Haiku"),
    ("greedy", "1-ply greedy"),
    ("random", "Random legal moves"),
]

MAX_DECISIONS = 4000


class Game:
    """One duel between the human (seat `human`) and a bot."""

    def __init__(self, core, pool, decks, deck, opp_deck, opponent, first,
                 seed):
        self.core, self.db = core, core.db
        self.human = 0 if first else 1
        self.deck_names = (deck, opp_deck) if first else (opp_deck, deck)
        d0, d1 = decks[self.deck_names[0]], decks[self.deck_names[1]]
        self.duel = Duel(core, d0, d1, seed=seed)
        self.spec = opponent
        self.bot = make_agent(opponent, seed=seed + 1)
        self.rng = random.Random(seed)
        names = ["", ""]
        names[self.human] = "You"
        names[1 - self.human] = "Opponent"
        self.narrator = Narrator(self.db, p_names=tuple(names))
        self.lines = []
        self.request, self.options = None, []
        self.seen = 0
        self._last_warning = None
        self.busy = False
        self.status = ""
        self.error = None
        self.lock = threading.Lock()
        self.seed = seed
        self.started = time.time()
        self._cache = None
        self._thread = threading.Thread(target=self._advance, daemon=True)
        self.busy = True
        self._thread.start()
        codes = {c for d in (d0, d1) for part in d for c in part}
        threading.Thread(target=lambda: [fetch_card_image(self.img_id(c))
                                         for c in codes], daemon=True).start()

    # -- game loop -------------------------------------------------------
    def _flush(self):
        for e in self.duel.events[self.seen:]:
            line = self.narrator.line(e, viewer=self.human)
            if line:
                self.lines.append(line)
        self.seen = len(self.duel.events)

    def _bot_act(self, req):
        label = "Claude" if self.spec.startswith("claude") else "Opponent"
        self.status = f"{label} is thinking…"
        t0 = time.time()
        try:
            resp = self.bot.act(self.duel, req)
        except Exception as e:  # keep the game alive on a bot failure
            self.lines.append(f"⚠ opponent agent failed ({type(e).__name__}: "
                              f"{str(e)[:120]}); playing a random legal move")
            resp = candidate_responses(req, self.rng, cap=8, duel=self.duel)
            resp = self.rng.choice(resp)
        err = getattr(self.bot, "last_error", None)
        if err:
            if "authentication" in err.lower() or "api_key" in err.lower():
                err = ("no API credentials: export ANTHROPIC_API_KEY (or "
                       "run `ant auth login`) and restart the server")
            line = f"⚠ {label}: {err[:200]} (random move played)"
            if line != self._last_warning:  # one line per distinct failure
                self.lines.append(line)
                self._last_warning = line
            self.bot.last_error = None
        say = getattr(self.bot, "last_say", "")
        if say:
            self.lines.append(f"💬 {label}: {say}")
            self.bot.last_say = ""
        self.status = ""
        self.last_bot_secs = time.time() - t0
        return resp

    def _advance(self):
        """Run until it is the human's decision or the game ends."""
        try:
            while True:
                req = self.duel.next_request()
                self._flush()
                if req is None or self.duel.turn > 200 \
                        or len(self.duel.responses) > MAX_DECISIONS:
                    if req is not None and self.duel.winner is None:
                        self.duel.winner = 2
                        self.lines.append("The duel is called a draw (length cap)")
                    self.request, self.options = None, []
                    return
                if req.player == self.human:
                    options = candidate_responses(req, self.rng, cap=48)
                    if isinstance(req, SelectPlace) and req.count == 1 \
                            and req.free_places():
                        # zone choice never matters in goat: first free zone
                        options = [req.encode(req.free_places()[:1])]
                    if len(options) == 1:
                        self.duel.respond(options[0])  # nothing to decide
                        continue
                    self.request, self.options = req, options
                    return
                self.duel.respond(self._bot_act(req))
                self._flush()
                self._refresh()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.lines.append(f"⚠ engine error: {self.error}")
            self.request, self.options = None, []
        finally:
            self._refresh()
            self.busy = False

    def act(self, idx):
        with self.lock:
            if self.busy or self.request is None \
                    or not 0 <= idx < len(self.options):
                return False
            self.lines.append(f"▶ You: {describe(self.request, self.options[idx], self.db)}")
            self.duel.respond(self.options[idx])
            self.request, self.options = None, []
            self.busy = True
            self._refresh()
            self._thread = threading.Thread(target=self._advance, daemon=True)
            self._thread.start()
            return True

    # -- view --------------------------------------------------------------
    def _refresh(self):
        self._cache = self._build_state()

    def _build_state(self):
        players = snapshot(self.duel)
        me, opp = players[self.human], players[1 - self.human]
        facedown = lambda c: c is not None and not c.face_up

        def zones(p, hide):
            return {
                "mzone": [None if c is None else
                          {"c": 0 if hide and facedown(c) else c.code,
                           "p": c.position, "a": c.attack, "d": c.defense,
                           "hidden": hide and facedown(c)}
                          for c in p.mzone[:5]],
                "szone": [None if c is None else
                          {"c": 0 if hide and facedown(c) else c.code,
                           "p": c.position,
                           "hidden": hide and facedown(c)}
                          for c in p.szone[:5]],
                "grave": [c.code for c in p.grave if c],
                "removed": [c.code for c in p.removed if c],
                "deck": len(p.deck), "lp": p.lp,
            }
        out = {
            "me": dict(zones(me, hide=False),
                       hand=[c.code for c in me.hand if c]),
            "opp": dict(zones(opp, hide=True), hand_count=len(opp.hand)),
            "log": self.lines[-80:],
            "turn": self.duel.turn,
            "turn_player": "you" if self.duel.turn_player == self.human else "opp",
            "over": self.duel.winner is not None,
            "winner": (None if self.duel.winner is None else
                       "draw" if self.duel.winner == 2 else
                       "you" if self.duel.winner == self.human else "opp"),
            "setup": {"deck": self.deck_names[self.human],
                      "opp_deck": self.deck_names[1 - self.human],
                      "opponent": self.spec, "first": self.human == 0,
                      "seed": self.seed},
        }
        if self.request is not None:
            out["prompt"] = prompt_title(self.request, self.db,
                                         self.duel.last_select_hint)
            out["options"] = [{"label": describe(self.request, r, self.db),
                               "card": option_card(self.request, r)}
                              for r in self.options]
        codes = set(out["me"]["hand"]) | set(out["me"]["grave"]) \
            | set(out["opp"]["grave"]) | set(out["me"]["removed"]) \
            | set(out["opp"]["removed"])
        for z in (out["me"]["mzone"] + out["me"]["szone"]
                  + out["opp"]["mzone"] + out["opp"]["szone"]):
            if z and not z.get("hidden"):
                codes.add(z["c"])
        if self.request is not None:
            codes |= {o["card"] for o in out["options"] if o["card"]}
        out["cards"] = {c: {"n": self.db.name(c), "s": self.db.summary(c),
                            "t": self.db.text(c), "img": self.img_id(c)}
                        for c in codes if c}
        out["phase"] = self.duel.phase
        usage = getattr(self.bot, "usage", None)
        if usage:
            out["usage"] = usage
        return out

    def img_id(self, code):
        """Image id on the YGOPRODeck CDN: goat-entries cards alias the
        real printing (Sangan (GOAT) -> Sangan)."""
        row = self.db.cards.get(code)
        return row["alias"] if row and row["alias"] else code

    def state(self):
        s = dict(self._cache or {"log": self.lines, "over": False})
        s["busy"] = self.busy
        s["status"] = self.status
        return s


class Server:
    def __init__(self, args):
        self.core = CoreLib(verbose_errors=False)
        self.pool = GoatPool(self.core.db)
        self.decks = {n: self.pool.load_decklist(p) for n, p in DECKS.items()}
        self.game = None
        self.lock = threading.Lock()
        self.new_game(args.deck, args.opp_deck, args.opponent,
                      not args.second, args.seed)

    def new_game(self, deck, opp_deck, opponent, first, seed=None):
        if seed is None:
            seed = random.randrange(1 << 30)
        with self.lock:
            old = self.game
            self.game = Game(self.core, self.pool, self.decks, deck, opp_deck,
                             opponent, first, seed)
        if old is not None and hasattr(old.bot, "close"):
            try:
                old.bot.close()
            except Exception:
                pass
        print(f"new game: you={deck} {'first' if first else 'second'} vs "
              f"{opponent} ({opp_deck}) seed={seed}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", default="gy48e6:runs/r7/models/gen25.pt")
    ap.add_argument("--deck", default="goat_control")
    ap.add_argument("--opp-deck", default="goat_control")
    ap.add_argument("--second", action="store_true", help="you play second")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()
    srv = Server(args)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                with open(HTML_PATH, "rb") as f:
                    self._send(f.read(), "text/html")
            elif self.path.startswith("/img/"):
                img_id = self.path[5:].split(".")[0]
                path = fetch_card_image(img_id) if img_id.isdigit() else None
                if path:
                    with open(path, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "max-age=86400")
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_error(404)
            elif self.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            elif self.path == "/state":
                s = srv.game.state()
                s["decks"] = list(DECKS)
                s["presets"] = PRESETS
                self._send(json.dumps(s))
            else:
                self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/act":
                srv.game.act(int(body.get("choice", -1)))
                self._send(json.dumps(srv.game.state()))
            elif self.path == "/new":
                try:
                    seed = body.get("seed")
                    srv.new_game(body.get("deck", args.deck),
                                 body.get("opp_deck", args.opp_deck),
                                 body.get("opponent", args.opponent),
                                 bool(body.get("first", True)),
                                 int(seed) if seed not in (None, "") else None)
                    self._send(json.dumps(srv.game.state()))
                except Exception as e:
                    self._send(json.dumps({"error": f"{type(e).__name__}: {e}"}))
            else:
                self.send_error(404)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"open http://localhost:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
