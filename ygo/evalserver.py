"""Batched net evaluation server over a unix socket, plus its client.

Why: in self-play the parent process spends ~3 ms of CPU per leaf running
the transformer at batch ~3, which is 80% of its CPU and the thing 28
workers fight over, while the box's GPU idles. One server process holds
the model on the GPU, gathers requests from every worker, runs one
forward per ~2 ms, and answers each in order. Workers that use it never
import torch at all.

Design (ported from tactics_arena's eval_server.py, adapted to dense
tensors):
- one reader thread per client parses requests and pushes them onto a
  single queue without waiting for replies; ONE batcher thread drains up
  to --max-batch items waiting at most --linger-ms, runs the forward, and
  writes each client's reply on that client's socket. A client's
  requests enter the queue in order and are answered in batch order, so
  per-client reply order is preserved.
- every failure inside the batcher answers with uniform logits and zero
  residual and logs, instead of dying silently and hanging every worker.
- the server unlinks a stale socket path before binding; clients and the
  loop check readiness by connecting, never by testing the path.

Wire format: length-prefixed pickle, same framing as procduel. A request
is a list of items (cards int16[N,7], glob f32[16], actions int16[A,6],
n_actions); the reply is a list of (logits f32[n_actions], residual).

Usage:
  .venv/bin/python -m ygo.evalserver --model models/v3ch.pt --sock /tmp/eval.sock
"""
import argparse
import os
import pickle
import queue
import socket
import struct
import sys
import threading
import time

import numpy as np


def _send(sock, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("<I", len(data)) + data)


def _recv(sock):
    buf = bytearray()
    while len(buf) < 4:
        chunk = sock.recv(4 - len(buf))
        if not chunk:
            return None
        buf += chunk
    (n,) = struct.unpack("<I", bytes(buf))
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            return None
        buf += chunk
    return pickle.loads(bytes(buf))


# --- client ------------------------------------------------------------------

class RemoteNet:
    """Drop-in for the parts of NetWrapper that the search uses, backed
    by a server. `evaluate_np` takes dense numpy inputs for a batch and
    returns (logits [B, A] float32 with -inf beyond each row's count,
    residual [B])."""

    def __init__(self, sock_path, retries=120):
        self.sock_path = sock_path
        self.sock = None
        for i in range(retries):
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(sock_path)
                self.sock = s
                break
            except OSError:
                time.sleep(0.5)
        if self.sock is None:
            raise RuntimeError(f"eval server not reachable at {sock_path}")
        hello = _recv(self.sock)
        self.masked = bool(hello["masked"])
        self.vocab_size = hello["vocab_size"]
        self.device = "remote"

    def evaluate_np(self, cards, glob, actions, counts):
        items = [(cards[b].astype(np.int16), glob[b].astype(np.float32),
                  actions[b, :counts[b]].astype(np.int16), int(counts[b]))
                 for b in range(len(counts))]
        _send(self.sock, items)
        reply = _recv(self.sock)
        if reply is None:
            raise RuntimeError("eval server died")
        return reply  # list of (logits, residual)

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None


# --- server ------------------------------------------------------------------

def serve(args):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    from ygo.features import MAX_ACTIONS, ACTION_CARDS, CARD_INT_COLS, MAX_CARDS
    from ygo.model import PolicyValueNet
    torch.set_num_threads(args.threads)
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available()
                             else "cpu")
    ckpt = torch.load(args.model, map_location="cpu")
    net = PolicyValueNet(ckpt["vocab_size"], dim=ckpt["dim"],
                         layers=ckpt["layers"], pointer=ckpt.get("pointer", False),
                         action_tokens=ckpt.get("action_tokens", False),
                         card_unembed=ckpt.get("card_unembed", False),
                         strict_pointer=ckpt.get("strict_pointer", False),
                         card_text=(ckpt["model"]["card_text_emb"] if "card_text_emb" in ckpt["model"] else None),
                         card_text_residual=ckpt.get("card_text_residual", False)).to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()
    masked = bool(ckpt.get("masked", False))
    hello = {"masked": masked, "vocab_size": ckpt["vocab_size"],
             "model": args.model}
    q = queue.Queue()
    stats = {"items": 0, "batches": 0, "errors": 0}
    stop = threading.Event()

    def forward(cards, glob, acts, mask):
        with torch.no_grad():
            t = lambda x: torch.from_numpy(x).to(device)
            if device == "cuda" and args.bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, res = net(t(cards), t(glob), t(acts), t(mask))
                return logits.float().cpu().numpy(), res.float().cpu().numpy()
            logits, res = net(t(cards), t(glob), t(acts), t(mask))
            return logits.cpu().numpy(), res.cpu().numpy()

    # warm up every batch bucket so the first real request is not slow
    for b in (1, 8, 64, args.max_batch):
        forward(np.zeros((b, MAX_CARDS, CARD_INT_COLS), np.int64),
                np.zeros((b, 16), np.float32),
                np.zeros((b, MAX_ACTIONS, 3 + ACTION_CARDS), np.int64),
                np.ones((b, MAX_ACTIONS), bool))

    def batcher():
        while not stop.is_set():
            try:
                first = q.get(timeout=0.5)
            except queue.Empty:
                continue
            reqs = [first]
            n_items = len(first[1])
            deadline = time.perf_counter() + args.linger_ms / 1000.0
            while n_items < args.max_batch:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    r = q.get(timeout=remaining)
                except queue.Empty:
                    break
                reqs.append(r)
                n_items += len(r[1])
            B = n_items
            cards = np.zeros((B, MAX_CARDS, CARD_INT_COLS), np.int64)
            glob = np.zeros((B, 16), np.float32)
            acts = np.zeros((B, MAX_ACTIONS, 3 + ACTION_CARDS), np.int64)
            mask = np.zeros((B, MAX_ACTIONS), bool)
            counts = []
            i = 0
            for _, items in reqs:
                for c, g, a, n in items:
                    n = min(n, MAX_ACTIONS)
                    cards[i] = c
                    glob[i] = g
                    acts[i, :n] = a[:n]
                    mask[i, :n] = True
                    counts.append(n)
                    i += 1
            try:
                logits, res = forward(cards, glob, acts, mask)
            except Exception as e:  # never hang the workers
                stats["errors"] += 1
                sys.stderr.write(f"[evalserver] forward failed: {e!r}\n")
                logits = np.zeros((B, MAX_ACTIONS), np.float32)
                res = np.zeros(B, np.float32)
            i = 0
            for client, items in reqs:
                reply = []
                for _ in items:
                    n = counts[i]
                    reply.append((logits[i, :n].astype(np.float32),
                                  float(res[i])))
                    i += 1
                try:
                    with client["lock"]:
                        _send(client["sock"], reply)
                except OSError:
                    pass
            stats["items"] += B
            stats["batches"] += 1

    def reader(client):
        sock = client["sock"]
        try:
            while True:
                items = _recv(sock)
                if items is None:
                    break
                q.put((client, items))
        except OSError:
            pass
        finally:
            try:
                sock.close()
            except OSError:
                pass

    def reporter():
        last = dict(stats)
        while not stop.is_set():
            time.sleep(30)
            di = stats["items"] - last["items"]
            db = stats["batches"] - last["batches"]
            last = dict(stats)
            sys.stderr.write(f"[evalserver] {di/30:.0f} evals/s, avg batch "
                             f"{di/max(db,1):.1f}, errors {stats['errors']}\n")
            sys.stderr.flush()

    try:
        os.unlink(args.sock)
    except OSError:
        pass
    lst = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    lst.bind(args.sock)
    lst.listen(256)
    threading.Thread(target=batcher, daemon=True).start()
    if args.metrics:
        threading.Thread(target=reporter, daemon=True).start()
    sys.stderr.write(f"[evalserver] ready on {args.sock} ({device}, "
                     f"{args.model})\n")
    sys.stderr.flush()
    try:
        while True:
            conn, _ = lst.accept()
            client = {"sock": conn, "lock": threading.Lock()}
            try:
                _send(conn, hello)
            except OSError:  # a readiness probe: connect and close
                conn.close()
                continue
            threading.Thread(target=reader, args=(client,),
                             daemon=True).start()
    finally:
        stop.set()
        lst.close()
        try:
            os.unlink(args.sock)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sock", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-batch", type=int, default=256)
    ap.add_argument("--linger-ms", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--metrics", action="store_true")
    serve(ap.parse_args())


if __name__ == "__main__":
    main()
