"""O(1) duel snapshots via os.fork().

ygopro-core has no snapshot API, and the replay-based `Duel.fork()` costs
time linear in the game so far (3 ms at turn 1, 22 ms by turn 40). A
process fork copies the whole engine (C++ duel + Lua VM) in ~1 ms
regardless of game length, copy-on-write. A `DuelProc` is the parent-side
handle to a child process that holds one live duel and executes commands
sent over a socketpair: step the engine, fingerprint the state, snapshot
it, ask the scripted expert for a move, encode features for the net. A
child can clone itself (fork again); the grandchild then connects back to
a listening unix socket owned by the parent and announces a one-time
token, and the parent accepts that connection. (An earlier version passed
the socket with send_fds; on macOS SCM_RIGHTS delivery is unreliable under
load and about 0.7% of clones came back wired to the wrong socket.)

Rules that keep this from leaking or deadlocking:
- Children never touch torch or any thread; they only run the engine.
- After every fork the child closes every other parent-side socket it
  inherited (the module registry), otherwise a peer's copy of a socket end
  would keep a closed handle's child alive forever.
- The parent closes a handle by closing its socket; the child sees EOF and
  exits. Direct children are reaped with waitpid; grandchildren are reaped
  by their (child) parent between commands, which also reports any clone
  that died by signal.
- Every parent-side call is synchronous, so a child is never mid-command
  when its socket closes.
"""
import os
import pickle
import random
import signal
import socket
import struct

from .duel import candidate_responses
from .state import heuristic_eval, snapshot

import atexit
import tempfile

from . import messages as M

QUIESCE = os.environ.get("YGO_QUIESCE", "1") != "0"
AUTO_STEP = os.environ.get("YGO_AUTO_STEP", "1") != "0"


def _default_response(request):
    """Deterministic default reply, identical to duelserver.cpp."""
    if isinstance(request, M.SelectChain):
        return request.encode(None)
    if isinstance(request, (M.SelectYesNo, M.SelectOption,
                            M.AnnounceNumber)):
        return request.encode(0)
    if isinstance(request, M.SelectCard):
        n = len(request.cards)
        k = max(1, min(request.min, n))
        return request.encode(list(range(k)))
    if isinstance(request, M.SelectTribute):
        idx, total = [], 0
        for i, c in enumerate(request.cards):
            if total >= request.min or len(idx) >= request.max:
                break
            idx.append(i)
            total += c.extra
        return request.encode(idx)
    if isinstance(request, M.SelectSum):
        sols = request.solutions(limit=1)
        return request.encode(sols[0] if sols else [])
    if isinstance(request, M.SelectPlace):
        places = request.free_places()
        return request.encode(places[:request.count])
    if isinstance(request, M.SelectPosition):
        for p in (1, 2, 4, 8):
            if request.positions & p:
                return request.encode(p)
        return request.encode(1)
    if isinstance(request, M.SelectUnselectCard):
        return request.encode(None) if request.finishable else request.encode(0)
    if isinstance(request, M.SelectCounter):
        need, out = request.count, []
        for c in request.cards:
            take = min(c.extra, need)
            out.append(take)
            need -= take
        return request.encode(out)
    if isinstance(request, M.SortCard):
        return request.encode(None)
    if isinstance(request, M.AnnounceBits):
        bits, got = 0, 0
        for b in range(64):
            if got >= request.count:
                break
            if (request.available >> b) & 1:
                bits |= 1 << b
                got += 1
        return request.encode(bits)
    if isinstance(request, M.RockPaperScissors):
        return request.encode(1)
    return struct.pack("<i", 0)


def quiet_eval(duel, eval_version):
    """Leaf quiescence (mirrors duelserver.cpp quiet_eval): a forked copy
    plays default replies until a main/battle prompt or game end and
    returns (heur, lp) there; None on failure."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            req = duel._last_request
            for _ in range(60):
                if req is None or isinstance(req, (M.SelectIdleCmd,
                                                  M.SelectBattleCmd)):
                    break
                duel.respond(_default_response(req))
                req = duel.next_request()
            players = snapshot(duel)
            if duel.winner is not None:
                h = 3.0 if duel.winner == 0 else -3.0 if duel.winner == 1 else 0.0
            else:
                h = heuristic_eval(players, 0, version=eval_version)
            os.write(w, struct.pack("<fii", h, players[0].lp, players[1].lp))
        except Exception:
            pass
        finally:
            os._exit(0)
    os.close(w)
    data = b""
    while len(data) < 12:
        chunk = os.read(r, 12 - len(data))
        if not chunk:
            break
        data += chunk
    os.close(r)
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    if len(data) < 12:
        return None
    h, lp0, lp1 = struct.unpack("<fii", data)
    return h, (lp0, lp1)


_registry = set()  # parent-side sockets, closed in forked children
_DEBUG = bool(os.environ.get("PROCDUEL_DEBUG"))
_listener = None   # this process's accept socket for clones
_listener_path = None
_token = 0


def _ensure_listener():
    """Per-process unix listening socket that new clones connect to."""
    global _listener, _listener_path
    if _listener is not None:
        return _listener
    path = os.path.join(tempfile.gettempdir(),
                        f"pd-{os.getpid()}-{os.urandom(3).hex()}.sock")
    lst = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    lst.bind(path)
    lst.listen(64)
    _listener, _listener_path = lst, path

    def cleanup(path=path):
        try:
            os.unlink(path)
        except OSError:
            pass
    atexit.register(cleanup)
    return lst


def _child_cleanup():
    """Run in every freshly forked engine child: drop the parent's
    handles and listener so they cannot keep anything alive."""
    global _listener, _listener_path
    for s in list(_registry):
        try:
            s.close()
        except OSError:
            pass
    _registry.clear()
    if _listener is not None:
        try:
            _listener.close()
        except OSError:
            pass
        _listener = None
        _listener_path = None


def _send(sock, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("<I", len(data)) + data)


def _recv(sock):
    hdr = _recv_exact(sock, 4)
    if hdr is None:
        return None
    (n,) = struct.unpack("<I", hdr)
    data = _recv_exact(sock, n)
    if data is None:
        return None
    return pickle.loads(data)


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


class _Holder:
    """Child-side state: the duel plus lazily-built helpers."""

    def __init__(self, duel, script_factory=None, vocab=None, core=None):
        self.duel = duel
        self.core = core if core is not None else getattr(duel, "core", None)
        self.script_factory = script_factory
        self.script = None
        self.vocab = vocab

    def observe(self, cap, seed, eval_version, want_expert, want_encode,
                want_players, request):
        """Everything the search needs about the current decision point,
        in one round trip."""
        duel = self.duel
        out = {"winner": duel.winner, "turn": duel.turn,
               "n_responses": len(duel.responses), "request": request}
        if duel.winner is not None or request is None:
            return out
        rng = random.Random(seed)
        responses = candidate_responses(request, rng, cap, duel=duel)
        out["responses"] = responses
        out["key"] = duel.state_key()
        players = snapshot(duel)
        out["heur"] = heuristic_eval(players, 0, version=eval_version)
        out["lp"] = (players[0].lp, players[1].lp)
        if QUIESCE and not isinstance(request, (M.SelectIdleCmd,
                                                M.SelectBattleCmd)):
            q = quiet_eval(duel, eval_version)
            if q is not None:
                out["heur"], out["lp"] = q
        if want_players:
            out["players"] = players
        if want_expert and self.script_factory is not None:
            if self.script is None:
                self.script = self.script_factory()
            try:
                out["expert"] = self.script.act(duel, request)
            except Exception:
                out["expert"] = None
        if want_encode and self.vocab is not None:
            # state + candidate-action rows, encoded here so the parent
            # never touches the request object for the net
            from .features import encode_actions, encode_state
            cards, glob = encode_state(duel, self.vocab, request.player,
                                       players=players)
            out["encode"] = (cards, glob,
                             encode_actions(request, responses, self.vocab))
        return out

    def handle(self, cmd, args):
        duel = self.duel
        if cmd == "new_duel":
            from .duel import Duel
            deck0, deck1, seed, kw = args
            self.duel = Duel(self.core, deck0, deck1, seed=seed, **kw)
            return None
        if cmd == "replay":
            # rebuild a live in-process duel from its (seed, decks,
            # responses) key; used when the game itself lives in a
            # process that must not fork (torch loaded)
            from .duel import Duel
            decks, seed4, flags, lp, responses = args
            d = Duel(self.core, *decks, flags=flags, lp=lp, _seed4=seed4)
            d.record_events = False
            for r in responses:
                if d.next_request() is None:
                    break
                d.respond(r)
            d.next_request()
            self.duel = d
            return None
        if cmd == "next2":
            request = duel.next_request()
            return request, {"turn": duel.turn, "winner": duel.winner,
                             "phase": duel.phase,
                             "turn_player": duel.turn_player,
                             "last_raw": getattr(duel, "_last_raw", None),
                             "finished": duel.finished}
        if cmd == "step":
            response, opts = args
            duel.respond(response)
            request = duel.next_request()
            auto = []
            # mirror of the native child's auto_advance: one-candidate
            # prompts are stepped through, they are not decisions
            while AUTO_STEP and request is not None and duel.winner is None \
                    and len(auto) < 64:
                c = candidate_responses(request, random.Random(opts["seed"]),
                                        opts["cap"], duel=duel)
                if len(c) != 1:
                    break
                duel.respond(c[0])
                auto.append(c[0])
                request = duel.next_request()
            out = self.observe(request=request, **opts)
            out["auto"] = auto
            return out
        if cmd == "observe":
            (opts,) = args
            return self.observe(request=duel._last_request, **opts)
        if cmd == "next":
            return duel.next_request()
        if cmd == "respond":
            duel.respond(args[0])
            return None
        if cmd == "key":
            return duel.state_key()
        if cmd == "snapshot":
            return snapshot(duel)
        if cmd == "responses":
            return list(duel.responses)
        if cmd == "info":
            return {"winner": duel.winner, "turn": duel.turn,
                    "phase": duel.phase, "turn_player": duel.turn_player,
                    "n_responses": len(duel.responses)}
        raise ValueError(cmd)


def _serve(sock, holder):
    """Child main loop. Never returns."""
    import faulthandler
    import sys
    import traceback
    faulthandler.enable()  # a segfault in the engine prints a trace

    def reap():
        # reap clones we forked; report anything that did not exit cleanly
        while True:
            try:
                pid, st = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                return
            if st != 0:
                sys.stderr.write(f"[procduel child {os.getpid()}] clone "
                                 f"{pid} died: status {st}\n")
                sys.stderr.flush()
    try:
        while True:
            reap()
            msg = _recv(sock)
            if msg is None:
                if _DEBUG:
                    sys.stderr.write(f"[procduel child {os.getpid()} of "
                                     f"{os.getppid()}] EOF, exiting\n")
                break
            cmd, args = msg
            if cmd in ("clone", "clone_step"):
                path, token = args[0], args[1]
                pid = os.fork()
                if pid == 0:
                    sock.close()
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    sock.connect(path)
                    payload = None
                    if cmd == "clone_step":
                        # do the first step before announcing ourselves:
                        # saves the parent one round trip per simulation
                        try:
                            payload = (True, holder.handle("step", args[2:]))
                        except Exception as e:
                            payload = (False, repr(e))
                    _send(sock, ("hello", token, os.getpid(), payload))
                    continue
                _send(sock, (True, pid))
                continue
            try:
                result = holder.handle(cmd, args)
                _send(sock, (True, result))
            except Exception as e:  # report, keep serving
                _send(sock, (False, repr(e)))
    except BaseException:
        sys.stderr.write(f"[procduel child {os.getpid()}] died:\n"
                         + traceback.format_exc())
        sys.stderr.flush()
    finally:
        os._exit(0)


class DuelProc:
    """Parent-side handle to a duel living in a child process."""

    __slots__ = ("sock", "pid", "direct", "closed")

    def __init__(self, sock, pid, direct):
        self.sock = sock
        self.pid = pid
        self.direct = direct  # our own child (reapable) vs a grandchild
        self.closed = False
        _registry.add(sock)

    @classmethod
    def factory(cls, core, script_factory=None, vocab=None):
        """A torch-free engine ancestor. Call BEFORE importing torch: a
        400 MB torch process forks in ~10 ms, a bare engine process in
        ~1 ms, and every clone inherits its ancestor's cost. Games are
        started with new_game(); live in-process duels are mirrored with
        replay()."""
        _ensure_listener()
        a, b = socket.socketpair()
        pid = os.fork()
        if pid == 0:
            a.close()
            _child_cleanup()
            _serve(b, _Holder(None, script_factory, vocab, core=core))
        b.close()
        return cls(a, pid, direct=True)

    def new_game(self, deck0, deck1, seed, **kw):
        """Clone this (factory) process and start a fresh duel in the
        clone. Returns a ProcGame."""
        proc = self.clone()
        proc._call("new_duel", deck0, deck1, seed, kw)
        return ProcGame(proc)

    def replay(self, duel):
        """Clone this (factory) process and rebuild `duel` (a live
        in-process Duel awaiting a request) inside the clone."""
        proc = self.clone()
        proc._call("replay", duel._decks, duel.seed, duel._flags, duel._lp,
                   list(duel.responses))
        return proc

    @classmethod
    def fork_from(cls, duel, script_factory=None, vocab=None):
        """Snapshot a live in-process duel: fork this process, the child
        serves its copy. The parent keeps using `duel` as before."""
        _ensure_listener()
        a, b = socket.socketpair()
        pid = os.fork()
        if pid == 0:
            a.close()
            _child_cleanup()
            _serve(b, _Holder(duel, script_factory, vocab))
        b.close()
        return cls(a, pid, direct=True)

    def _call(self, cmd, *args):
        if self.closed:
            raise RuntimeError("DuelProc is closed")
        _send(self.sock, (cmd, args))
        reply = _recv(self.sock)
        if reply is None:
            self.closed = True
            _registry.discard(self.sock)
            self.sock.close()
            raise RuntimeError(f"duel process died (pid {self.pid}, "
                               f"direct={self.direct}, cmd={cmd})")
        ok, result = reply
        if not ok:
            raise RuntimeError(result)
        return result

    def clone(self, step=None):
        """Clone this process. With `step=(response, opts)` the clone
        also performs that step before connecting back, and the result is
        returned alongside the handle: (proc, result)."""
        global _token
        if self.closed:
            raise RuntimeError("DuelProc is closed")
        lst = _ensure_listener()
        _token += 1
        token = (os.getpid(), _token, os.urandom(4).hex())
        if step is None:
            _send(self.sock, ("clone", (_listener_path, token)))
        else:
            _send(self.sock, ("clone_step", (_listener_path, token,
                                             step[0], _opts(step[1]))))
        reply = _recv(self.sock)
        if reply is None:
            self.closed = True
            self.sock.close()
            raise RuntimeError("clone failed: duel process died")
        ok, pid = reply
        if not ok:
            raise RuntimeError(f"clone failed: {pid}")
        lst.settimeout(60.0)
        try:
            conn, _ = lst.accept()
        except socket.timeout:
            raise RuntimeError(f"clone of {self.pid}: child {pid} never "
                               "connected back")
        finally:
            lst.settimeout(None)
        hello = _recv(conn)
        if not hello or hello[0] != "hello" or hello[1] != token:
            conn.close()
            raise RuntimeError(f"clone of {self.pid}: bad hello {hello!r}")
        if _DEBUG:
            import sys
            sys.stderr.write(f"[procduel parent {os.getpid()}] clone of "
                             f"{self.pid} -> pid {pid} fd {conn.fileno()}\n")
        proc = DuelProc(conn, hello[2], direct=False)
        if step is None:
            return proc
        ok, result = hello[3]
        if not ok:
            proc.close()
            raise RuntimeError(result)
        return proc, result

    def step(self, response, **opts):
        return self._call("step", response, _opts(opts))

    def observe(self, **opts):
        return self._call("observe", _opts(opts))

    def next_request(self):
        return self._call("next")

    def respond(self, response):
        return self._call("respond", response)

    def state_key(self):
        return self._call("key")

    def snapshot(self):
        return self._call("snapshot")

    def responses(self):
        return self._call("responses")

    def info(self):
        return self._call("info")

    def close(self):
        if self.closed:
            return
        self.closed = True
        if _DEBUG:
            import sys
            sys.stderr.write(f"[procduel parent {os.getpid()}] close pid "
                             f"{self.pid} fd {self.sock.fileno()}\n")
        _registry.discard(self.sock)
        try:
            self.sock.close()
        except OSError:
            pass
        if self.direct:
            try:
                os.waitpid(self.pid, 0)
            except ChildProcessError:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _opts(opts):
    return {"cap": opts.get("cap", 12), "seed": opts.get("seed", 0),
            "eval_version": opts.get("eval_version"),
            "want_expert": opts.get("want_expert", False),
            "want_encode": opts.get("want_encode", False),
            "want_players": opts.get("want_players", False)}


class ProcGame:
    """A duel that lives in a child process, driven like ygo.duel.Duel
    from the parent: next_request()/respond()/turn/winner/responses.
    clone() gives the search its root snapshot in O(1)."""

    def __init__(self, proc):
        self.proc = proc
        self.responses = []
        self.turn = 0
        self.winner = None
        self.phase = 0
        self.turn_player = 0
        self.finished = False
        self._last_raw = None
        self._last_request = None

    def next_request(self):
        request, info = self.proc._call("next2")
        self.turn = info["turn"]
        self.winner = info["winner"]
        self.phase = info["phase"]
        self.turn_player = info["turn_player"]
        self.finished = info["finished"]
        if request is not None:
            self._last_raw = info["last_raw"]
        self._last_request = request
        return request

    def respond(self, response):
        self.responses.append(response)
        self.proc.respond(response)

    def clone(self):
        return self.proc.clone()

    def snapshot(self):
        return self.proc.snapshot()

    def close(self):
        self.proc.close()


_factory = None


def ensure_factory(core, script_factory=None, vocab=None):
    """Create the process-wide engine factory once (before torch)."""
    global _factory
    if _factory is None or _factory.closed:
        _factory = DuelProc.factory(core, script_factory, vocab)
    return _factory


def get_factory():
    return _factory


def pin_to_cpu(index):
    """Pin this process (and every engine child it forks) to one CPU.
    Parent/child socket handoffs between cores cost ~4 ms each on a
    32-thread box; on one core they are plain context switches (48-sim
    search 335 ms -> 86 ms, measured)."""
    if not hasattr(os, "sched_setaffinity"):
        return
    try:
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpus[index % len(cpus)]})
    except OSError:
        pass
