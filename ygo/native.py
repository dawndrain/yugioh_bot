"""Python side of the native engine child (deps/duelserver).

Same shape as ygo/procduel.py: a factory process forked once per worker
(torch-free by construction: it is a separate binary), games and search
snapshots are clones of it, each clone connects back to a per-process
listener with a one-time token. The difference is that the child is a
136 KB C++ program instead of a 40 MB Python process, so a fork costs a
fraction as much, and board parsing, candidate sampling and feature
encoding happen natively.

What crosses the wire is defined in deps/duelserver.cpp; this module has
the matching readers/writers. An `observe` result is a dict with the keys
the search expects: winner, turn, n_responses, request (a NativeRequest
with .player/.msg/.raw), responses, key, heur, lp, and optionally
encode = (cards int32[160,7], glob f32[16], actions int32[n,6]).

The child cannot run the scripted expert (that stays in Python), so
script-prior searches keep using ygo.procduel.
"""
import atexit
import os
import random
import socket
import struct
import subprocess
import tempfile

import numpy as np

from .ocgcore import DUEL_MODE_GOAT, REPO

BIN = os.path.join(REPO, "deps", "duelserver")
CACHE_DIR = os.path.join(REPO, "deps", "luac_cache")

C_INIT, C_NEW_DUEL, C_REPLAY, C_NEXT, C_RESPOND, C_STEP, C_OBSERVE, C_CLONE, \
    C_CLONE_STEP, C_KEY, C_SNAPSHOT, C_INFO, C_PING, C_ADVANCE, C_SEARCH, \
    C_EVAL = range(16)
RP_OK, RP_ERR, RP_HELLO, RP_EVAL = 0, 1, 2, 3

MAX_CARDS, CARD_COLS, ACTION_COLS = 160, 7, 6

_listener = None
_listener_path = None
_token = 0
_factory = None


class NativeRequest:
    __slots__ = ("player", "msg", "raw")

    def __init__(self, player, msg, raw):
        self.player = player
        self.msg = msg
        self.raw = raw


class Players:  # minimal stand-in for state.PlayerState (end-of-game stats)
    __slots__ = ("lp", "hand", "field", "deck", "grave")

    def __init__(self, lp, hand, field, deck, grave):
        self.lp, self.hand, self.field, self.deck, self.grave = \
            lp, hand, field, deck, grave


# --- framing -----------------------------------------------------------------

def _send(sock, tag, payload=b""):
    sock.sendall(struct.pack("<IB", len(payload) + 1, tag) + payload)


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def _recv(sock):
    hdr = _recv_exact(sock, 4)
    if hdr is None:
        return None, None
    (n,) = struct.unpack("<I", hdr)
    body = _recv_exact(sock, n)
    if body is None:
        return None, None
    return body[0], body[1:]


class _W:
    __slots__ = ("parts",)

    def __init__(self):
        self.parts = []

    def u8(self, v): self.parts.append(struct.pack("<B", v))
    def i8(self, v): self.parts.append(struct.pack("<b", v))
    def u16(self, v): self.parts.append(struct.pack("<H", v))
    def u32(self, v): self.parts.append(struct.pack("<I", v))
    def i32(self, v): self.parts.append(struct.pack("<i", v))
    def f32(self, v): self.parts.append(struct.pack("<f", v))
    def u64(self, v): self.parts.append(struct.pack("<Q", v))
    def bytes(self, b): self.parts.append(struct.pack("<I", len(b)) + bytes(b))
    def str(self, s): self.bytes(s.encode())
    def raw(self, b): self.parts.append(bytes(b))
    def get(self): return b"".join(self.parts)


class _R:
    __slots__ = ("b", "pos")

    def __init__(self, b):
        self.b, self.pos = b, 0

    def _get(self, fmt, n):
        v = struct.unpack_from(fmt, self.b, self.pos)[0]
        self.pos += n
        return v

    def u8(self): return self._get("<B", 1)
    def i8(self): return self._get("<b", 1)
    def u16(self): return self._get("<H", 2)
    def u32(self): return self._get("<I", 4)
    def i32(self): return self._get("<i", 4)
    def f32(self): return self._get("<f", 4)

    def bytes(self):
        n = self.u32()
        v = self.b[self.pos:self.pos + n]
        self.pos += n
        return v

    def raw(self, n):
        v = self.b[self.pos:self.pos + n]
        self.pos += n
        return v


def _opts_bytes(opts):
    w = _W()
    w.u8(opts.get("cap", 12))
    w.u64(opts.get("seed", 0) & 0xFFFFFFFFFFFFFFFF)
    ev = opts.get("eval_version")
    w.i8(ev if ev else 0)
    w.u8(1 if opts.get("want_encode") else 0)
    w.u8(1 if opts.get("want_players") else 0)
    return w.get()


def _parse_observe(r):
    out = {"winner": None, "request": None}
    winner = r.i8()
    out["winner"] = winner if winner >= 0 else None
    out["turn"] = r.u16()
    out["n_responses"] = r.u32()
    has_request = r.u8()
    out["auto"] = [r.raw(r.u16()) for _ in range(r.u16())]
    if out["winner"] is not None or not has_request:
        return out
    player = r.u8()
    msg = r.u8()
    raw = r.bytes()
    out["request"] = NativeRequest(player, msg, raw)
    n = r.u8()
    resps = []
    for _ in range(n):
        k = r.u16()
        resps.append(r.raw(k))
    out["responses"] = resps
    out["key"] = r.raw(16)
    out["heur"] = r.f32()
    out["lp"] = (r.i32(), r.i32())
    if r.u8():
        cards = np.frombuffer(r.raw(MAX_CARDS * CARD_COLS * 2), dtype=np.int16)
        cards = cards.reshape(MAX_CARDS, CARD_COLS).astype(np.int32)
        glob = np.frombuffer(r.raw(16 * 4), dtype=np.float32).copy()
        acts = np.frombuffer(r.raw(n * ACTION_COLS * 2), dtype=np.int16)
        acts = acts.reshape(n, ACTION_COLS).astype(np.int32)
        out["encode"] = (cards, glob, acts)
    return out


def _ensure_listener():
    global _listener, _listener_path
    if _listener is not None:
        return _listener
    path = os.path.join(tempfile.gettempdir(),
                        f"nd-{os.getpid()}-{os.urandom(3).hex()}.sock")
    lst = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    lst.bind(path)
    lst.listen(64)
    _listener, _listener_path = lst, path
    atexit.register(lambda: _unlink(path))
    return lst


def _unlink(path):
    try:
        os.unlink(path)
    except OSError:
        pass


# --- handle ------------------------------------------------------------------

class NativeProc:
    """Parent-side handle to one duelserver process."""

    __slots__ = ("sock", "pid", "proc", "closed")

    def __init__(self, sock, pid, proc=None):
        self.sock = sock
        self.pid = pid
        self.proc = proc  # subprocess.Popen for the factory
        self.closed = False

    def _call(self, tag, payload=b""):
        if self.closed:
            raise RuntimeError("NativeProc is closed")
        _send(self.sock, tag, payload)
        rtag, body = _recv(self.sock)
        if rtag is None:
            self.closed = True
            self.sock.close()
            raise RuntimeError(f"duelserver {self.pid} died (cmd {tag})")
        if rtag == RP_ERR:
            raise RuntimeError(_R(body).bytes().decode(errors="replace"))
        return body

    def clone(self, step=None):
        global _token
        lst = _ensure_listener()
        _token += 1
        token = struct.pack("<IQ", os.getpid(), _token) + os.urandom(4)
        w = _W()
        w.str(_listener_path)
        w.bytes(token)
        if step is None:
            body = self._call(C_CLONE, w.get())
        else:
            w.bytes(step[0])
            w.raw(_opts_bytes(step[1]))
            body = self._call(C_CLONE_STEP, w.get())
        lst.settimeout(60.0)
        try:
            conn, _ = lst.accept()
        except socket.timeout:
            raise RuntimeError(f"clone of {self.pid} never connected back")
        finally:
            lst.settimeout(None)
        tag, hello = _recv(conn)
        if tag != RP_HELLO:
            conn.close()
            raise RuntimeError(f"clone of {self.pid}: bad hello")
        r = _R(hello)
        if r.bytes() != token:
            conn.close()
            raise RuntimeError(f"clone of {self.pid}: token mismatch")
        pid = r.u32()
        proc = NativeProc(conn, pid)
        if step is None:
            return proc
        r.u8()  # has_step
        ok = r.u8()
        if not ok:
            err = r.bytes().decode(errors="replace")
            proc.close()
            raise RuntimeError(err)
        return proc, _parse_observe(r)

    def step(self, response, **opts):
        w = _W()
        w.bytes(response)
        w.raw(_opts_bytes(opts))
        return _parse_observe(_R(self._call(C_STEP, w.get())))

    def observe(self, **opts):
        return _parse_observe(_R(self._call(C_OBSERVE, _opts_bytes(opts))))

    def state_key(self):
        return self._call(C_KEY)

    def snapshot(self):
        r = _R(self._call(C_SNAPSHOT))
        return [Players(r.i32(), r.u16(), r.u16(), r.u16(), r.u16())
                for _ in range(2)]

    def info(self):
        r = _R(self._call(C_INFO))
        winner = r.i8()
        out = dict(winner=winner if winner >= 0 else None, turn=r.u16(),
                   phase=r.u16(), turn_player=r.u8(),
                   n_responses=r.u32(), finished=bool(r.u8()))
        if r.u8():
            out["msg"] = r.u8()
            out["raw"] = r.bytes()
        return out

    def next_request(self):
        r = _R(self._call(C_NEXT))
        winner = r.i8()
        out = dict(winner=winner if winner >= 0 else None, turn=r.u16(),
                   phase=r.u16(), turn_player=r.u8(),
                   n_responses=r.u32(), finished=bool(r.u8()))
        if r.u8():
            msg = r.u8()
            raw = r.bytes()
            out["request"] = NativeRequest(None, msg, raw)
            out["request"].player = raw[0] if msg != 132 else raw[0]
        return out

    def respond(self, response):
        w = _W()
        w.bytes(response)
        self._call(C_RESPOND, w.get())

    # -- factory-only commands
    def _setup_payload(self, seed4, decks, flags, lp):
        w = _W()
        for s in seed4:
            w.u64(s)
        w.u64(flags)
        w.u32(lp)
        for team in (0, 1):
            main, extra = decks[team]
            for lst in (main, extra):
                w.u32(len(lst))
                for c in lst:
                    w.u32(c)
        return w

    def new_game(self, deck0, deck1, seed, flags=DUEL_MODE_GOAT, lp=8000):
        """Clone this (factory) process and start a fresh duel in it,
        shuffled exactly as ygo.duel.Duel(seed=...) would."""
        rng = random.Random(seed)
        seed4 = [rng.getrandbits(64) or 1 for _ in range(4)]
        shuffled = []
        for main, extra in (deck0, deck1):
            main = list(main)
            rng.shuffle(main)
            shuffled.append((main, list(extra)))
        proc = self.clone()
        proc._call(C_NEW_DUEL, self._setup_payload(seed4, shuffled, flags,
                                                   lp).get())
        return NativeGame(proc, seed4, shuffled, flags, lp)

    def replay(self, duel):
        """Clone this (factory) process and rebuild a live in-process
        ygo.duel.Duel (awaiting a request) inside the clone."""
        return self.replay_raw(duel.seed, duel._decks, duel._flags,
                               duel._lp, duel.responses)

    def replay_raw(self, seed4, decks, flags, lp, responses):
        """Rebuild a position from its replay key (games.jsonl carries
        one per game): the clone plays `responses` and stops at the next
        decision."""
        proc = self.clone()
        w = self._setup_payload(seed4, decks, flags, lp)
        w.u32(len(responses))
        for resp in responses:
            w.bytes(resp)
        proc._call(C_REPLAY, w.get())
        return proc

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.sock.close()
        except OSError:
            pass
        if self.proc is not None:
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class NativeGame:
    """A duel living in a duelserver clone, driven like ygo.duel.Duel."""

    def __init__(self, proc, seed4, decks, flags, lp):
        self.proc = proc
        self.seed = seed4
        self._decks = decks
        self._flags = flags
        self._lp = lp
        self.responses = []
        self.turn = 0
        self.winner = None
        self.phase = 0
        self.turn_player = 0
        self.finished = False
        self._last_raw = None
        self._last_request = None

    def next_request(self):
        info = self.proc.next_request()
        self.turn = info["turn"]
        self.winner = info["winner"]
        self.phase = info["phase"]
        self.turn_player = info["turn_player"]
        self.finished = info["finished"]
        req = info.get("request")
        if req is not None:
            self._last_raw = req.raw
        self._last_request = req
        return req

    def respond(self, response):
        self.responses.append(response)
        self.proc.respond(response)

    def clone(self):
        return self.proc.clone()

    def snapshot(self):
        return self.proc.snapshot()

    def close(self):
        self.proc.close()


# --- factory -----------------------------------------------------------------

def _init_payload(core, vocab, eval_version):
    w = _W()
    w.u8(eval_version or 1)
    w.str(core.scripts.cache_dir)
    rows = core.db.cards
    w.u32(len(rows))
    for cid, row in rows.items():
        w.u32(cid)
        w.u32(row["alias"] & 0xFFFFFFFF)
        w.u32(row["type"] & 0xFFFFFFFF)
        w.u32(row["level"] & 0xFFFFFFFF)
        w.u32(row["attribute"] & 0xFFFFFFFF)
        w.u64(row["race"] & 0xFFFFFFFFFFFFFFFF)
        w.i32(row["atk"])
        w.i32(row["def_"])
        w.u64(row["setcode"] & 0xFFFFFFFFFFFFFFFF)
    if vocab is not None:
        table = {cid: vocab.idx(cid) for cid in rows}
        table = {c: i for c, i in table.items() if i}
    else:
        table = {}
    w.u32(len(table))
    for cid, idx in table.items():
        w.u32(cid)
        w.u16(idx)
    w.u32(len(core.scripts.index))
    for name, path in core.scripts.index.items():
        w.str(name)
        w.str(path)
    return w.get()


def start_factory(core, vocab=None, eval_version=None):
    """Spawn one duelserver as this process's engine factory."""
    if not os.path.exists(BIN):
        raise RuntimeError(f"{BIN} missing: run deps/build_duelserver.sh")
    _ensure_listener()
    a, b = socket.socketpair()
    proc = subprocess.Popen([BIN, str(b.fileno())], pass_fds=[b.fileno()],
                            stdin=subprocess.DEVNULL, close_fds=True)
    b.close()
    fac = NativeProc(a, proc.pid, proc=proc)
    fac._call(C_INIT, _init_payload(core, vocab, eval_version))
    return fac


def ensure_native_factory(core, vocab=None, eval_version=None):
    global _factory
    if _factory is None or _factory.closed:
        _factory = start_factory(core, vocab, eval_version)
    return _factory


def get_native_factory():
    return _factory
