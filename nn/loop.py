"""Generation loop: self-play -> train -> measure, resumable.

Ported from tactics_arena's loop.py, minus the parts that were about its
Rust binaries. What carried over:
- Resume after the NEWEST finished generation (not the first gap; a
  pruned mid-run file once cost a night of compute in tactics_arena).
- Self-play always uses the latest net (--data-policy latest). Gating is
  off by default: with latest-net self-play a gate controls nothing, and a
  small gate emits a number too noisy to act on. Strength is measured
  separately with an anchor match of --anchor-games (60+) sharded games.
- Replay window: each generation trains on the base corpus plus the last
  --window generations, warm-started from the previous net at a low
  learning rate. Both were required for RL to climb in tactics_arena
  (600 games at lr 1e-3 was -191 Elo; 1920 games at 1e-4 was +232).
- metrics.jsonl: one JSON line per event (selfplay, train, anchor, disk).

Layout under --dir: gen<N>/ (shards + games.jsonl), models/gen<N>.pt,
eval/gen<N>_<anchor>.json, metrics.jsonl, latest.txt.

Usage:
  .venv/bin/python nn/loop.py --dir runs/r1 --gens 4 --games 400 --workers 8 \
      --sims 48 --init models/v3ch.pt --base-data data_clone3 --mask \
      --anchor script --anchor-games 60
Gen 0 with no --init uses the scripted teacher as priors (expert
iteration); every later generation uses the newest net.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root: children run from here
PY = sys.executable


def emit(run_dir, kind, **kw):
    rec = dict(kind=kind, t=time.time(), **kw)
    with open(os.path.join(run_dir, "metrics.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{kind}] " + " ".join(f"{k}={v}" for k, v in kw.items()),
          flush=True)


def run(cmd, log_path):
    print("$ " + " ".join(cmd), flush=True)
    with open(log_path, "a") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                              cwd=HERE).returncode


class EvalServer:
    """One ygo.evalserver process for a model; readiness is checked by
    connecting (a stale socket file makes an existence check lie)."""

    def __init__(self, model, sock, log_path, device=None):
        try:
            os.unlink(sock)
        except OSError:
            pass
        cmd = [PY, "-m", "ygo.evalserver", "--model", model, "--sock", sock,
               "--metrics"]
        if device:
            cmd += ["--device", device]
        self.log = open(log_path, "a")
        self.proc = subprocess.Popen(cmd, stdout=self.log,
                                     stderr=subprocess.STDOUT, cwd=HERE)
        self.sock = sock
        import socket as _socket
        for _ in range(240):
            if self.proc.poll() is not None:
                raise RuntimeError("eval server exited during startup")
            try:
                s = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
                s.connect(sock)
                s.close()
                return
            except OSError:
                time.sleep(0.5)
        raise RuntimeError("eval server never became ready")

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def newest_gen(run_dir):
    """Highest generation whose model exists."""
    best = -1
    for p in glob.glob(os.path.join(run_dir, "models", "gen*.pt")):
        try:
            best = max(best, int(os.path.basename(p)[3:-3]))
        except ValueError:
            pass
    return best


def selfplay_stats(gen_dir):
    games, samples, full, secs, wins = 0, 0, 0, 0.0, [0, 0, 0]
    path = os.path.join(gen_dir, "games.jsonl")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        for line in f:
            try:
                g = json.loads(line)
            except ValueError:
                continue
            games += 1
            samples += g.get("samples", 0)
            full += g.get("full", 0)
            secs += g.get("secs", 0.0)
            wins[min(g.get("winner", 2), 2)] += 1
    return dict(games=games, samples=samples, policy_rows=full,
                secs_per_game=round(secs / max(games, 1), 1),
                p0_wins=wins[0], p1_wins=wins[1], draws=wins[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--gens", type=int, default=1, help="generations to ADD")
    ap.add_argument("--games", type=int, default=400, help="games per gen")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sims", type=int, default=48)
    ap.add_argument("--pcap", default="0.25,4")
    ap.add_argument("--init", default=None, help="starting net (gen -1)")
    ap.add_argument("--base-data", default="",
                    help="comma list of shard dirs always in the window")
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--value-weight", type=float, default=4.0)
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--pol-sharpen", type=float, default=1.0)
    ap.add_argument("--train-extra", default="",
                    help="extra arguments appended to every train.py call, e.g. "
                         "'--action-tokens --dim 256 --layers 3 --card-text runs/card_text_bge.npy "
                         "--card-text-residual --warmup-const --ema 0.999'")
    ap.add_argument("--pol-smooth", type=float, default=0.0,
                    help="label smoothing of policy targets over legal moves")
    ap.add_argument("--q-mix", type=float, default=0.5)
    ap.add_argument("--mask", action="store_true")
    ap.add_argument("--train-device", default=None)
    ap.add_argument("--anchor", default="script",
                    help="comma list of arena agent specs to measure each"
                         " gen against (e.g. script,gs48)")
    ap.add_argument("--data-policy", default="latest",
                    choices=["latest", "script"],
                    help="who generates self-play: the newest net (RL) or"
                         " the script-prior search (expert iteration; use"
                         " while the net guide is weaker than the script"
                         " prior, with a large --window)")
    ap.add_argument("--anchor-games", type=int, default=60)
    ap.add_argument("--anchor-shards", type=int, default=6)
    ap.add_argument("--anchor-sims", type=int, default=None,
                    help="sims for the gn anchor entrant (default --sims)")
    ap.add_argument("--decks", default=None)
    ap.add_argument("--eval-server", action="store_true",
                    help="serve the net from one GPU process (ygo/evalserver)"
                         " for self-play and the anchor match; workers then"
                         " never import torch")
    ap.add_argument("--eval-device", default=None)
    ap.add_argument("--leaf-value", default="heur",
                    choices=["heur", "net", "auto"],
                    help="leaf value for net-guided search in self-play and"
                         " anchors (gy = heuristic, gn = net residual);"
                         " auto starts at heur and flips on the A/B")
    ap.add_argument("--value-ab", type=int, default=0,
                    help="every N generations play net-leaf vs heuristic-"
                         "leaf search with the new net (--anchor-games"
                         " games); with --leaf-value auto the winner with a"
                         " clear margin sets the leaf value")
    ap.add_argument("--record-children", type=int, default=4)
    ap.add_argument("--eval-version", type=int, default=None,
                    help="heuristic version for self-play leaves and the"
                         " gy anchor entrant (spec suffix eN)")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.dir)
    leaf_file = os.path.join(run_dir, "leaf_value.txt")
    if args.leaf_value == "auto":
        args.leaf_value = (open(leaf_file).read().strip()
                           if os.path.exists(leaf_file) else "heur")
        auto_leaf = True
    else:
        auto_leaf = False
    os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "eval"), exist_ok=True)
    log_path = os.path.join(run_dir, "loop.log")
    start = newest_gen(run_dir) + 1
    emit(run_dir, "config", start_gen=start, **vars(args))

    for gen in range(start, start + args.gens):
        if os.path.exists(os.path.join(run_dir, "STOP")):
            print("STOP file present; exiting between generations",
                  flush=True)
            return 0
        gen_dir = os.path.join(run_dir, f"gen{gen}")
        prev = (os.path.join(run_dir, "models", f"gen{gen-1}.pt")
                if gen > 0 else args.init)
        # 1. self-play with the newest net (or the scripted teacher)
        if os.path.exists(gen_dir):
            shutil.rmtree(gen_dir)  # a partial gen is regenerated whole
        per_worker = -(-args.games // args.workers)
        cmd = [PY, "nn/selfplay.py", "--games", str(per_worker), "--workers",
               str(args.workers), "--sims", str(args.sims), "--pcap",
               args.pcap, "--seed", str(1000 * (gen + 1)), "--out", gen_dir,
               "--leaf-value", args.leaf_value,
               "--record-children", str(args.record_children)]
        if args.eval_version:
            cmd += ["--eval-version", str(args.eval_version)]
        if args.decks:
            cmd += ["--decks", args.decks]
        server = None
        if args.data_policy == "script":
            cmd += ["--teacher", "script"]
        elif prev and args.eval_server:
            sock = os.path.join(run_dir, "eval_selfplay.sock")
            server = EvalServer(prev, sock, os.path.join(run_dir,
                                                         "evalserver.log"),
                                args.eval_device)
            cmd += ["--model", "remote:" + sock]
        elif prev:
            cmd += ["--model", prev]
        else:
            cmd += ["--teacher", "script"]
        t0 = time.time()
        try:
            rc = run(cmd, log_path)
        finally:
            if server:
                server.close()
        st = selfplay_stats(gen_dir)
        emit(run_dir, "selfplay", gen=gen, rc=rc, wall=round(time.time()
                                                            - t0),
             guide=("script" if args.data_policy == "script"
                    else prev or "script"), **st)
        if rc != 0 or not st.get("games"):
            print("self-play failed; stopping", flush=True)
            return 1
        # 2. train on base corpus + window, warm-started
        window = [os.path.join(run_dir, f"gen{g}")
                  for g in range(max(0, gen - args.window + 1), gen + 1)]
        # a generation may have a checkpoint but no self-play data (a net
        # substituted from outside the loop): skip it instead of failing
        window = [d for d in window if os.path.isdir(d)]
        data = [d for d in args.base_data.split(",") if d] + window
        out = os.path.join(run_dir, "models", f"gen{gen}.pt")
        cmd = [PY, "nn/train.py", "--data", ",".join(data), "--epochs",
               str(args.epochs), "--lr", str(args.lr), "--value-weight",
               str(args.value_weight), "--aux-weight", str(args.aux_weight),
               "--pol-sharpen", str(args.pol_sharpen), "--pol-smooth",
               str(args.pol_smooth), "--q-mix", str(args.q_mix), "--out", out]
        if args.mask:
            cmd.append("--mask")
        if prev:
            cmd += ["--init", prev]
        if args.train_device:
            cmd += ["--device", args.train_device]
        if args.train_extra:
            import shlex
            cmd += shlex.split(args.train_extra)
        t0 = time.time()
        rc = run(cmd, log_path)
        val, extra = {}, {}
        if rc == 0 and os.path.exists(out):
            import torch
            ck = torch.load(out, map_location="cpu")
            val = ck.get("val", {})
            extra = dict(history=ck.get("history", []),
                         n_samples=ck.get("n_samples"),
                         n_policy_rows=ck.get("n_policy_rows"))
        emit(run_dir, "train", gen=gen, rc=rc, wall=round(time.time() - t0),
             data=data, **{f"val_{k}": round(float(v), 4)
                           for k, v in val.items()}, **extra)
        if rc != 0:
            print("training failed; stopping", flush=True)
            return 1
        with open(os.path.join(run_dir, "latest.txt"), "w") as f:
            f.write(out + "\n")
        # 3. measure: net-guided search vs the anchor, sharded
        for anchor in [a for a in args.anchor.split(",") if a]:
            if args.anchor_games <= 0:
                break
            sims = args.anchor_sims or args.sims
            ev = os.path.join(run_dir, "eval",
                              f"gen{gen}_{anchor.replace(':', '_')}.json")
            server = None
            pre = "gy" if args.leaf_value == "heur" else "gn"
            evs = f"e{args.eval_version}" if args.eval_version else ""
            entrant = f"{pre}{sims}{evs}:{out}"
            if args.eval_server:
                sock = os.path.join(run_dir, "eval_anchor.sock")
                server = EvalServer(out, sock, os.path.join(
                    run_dir, "evalserver.log"), args.eval_device)
                entrant = f"{pre}{sims}{evs}:remote:{sock}"
            cmd = [PY, "nn/matches.py", "--a", entrant, "--b", anchor,
                   "--games", str(args.anchor_games),
                   "--shards", str(args.anchor_shards), "--seed",
                   str(5000 + gen), "--out", ev]
            t0 = time.time()
            try:
                rc = run(cmd, log_path)
            finally:
                if server:
                    server.close()
            summ = {}
            if rc == 0 and os.path.exists(ev):
                with open(ev) as f:
                    summ = json.load(f)["summary"]
            emit(run_dir, "anchor", gen=gen, rc=rc,
                 wall=round(time.time() - t0), anchor=anchor,
                 **{k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in summ.items()})
        # 4. value-head A/B: net leaves vs heuristic leaves, same net
        if args.value_ab and (gen + 1) % args.value_ab == 0 \
                and args.anchor_games > 0:
            sims = args.anchor_sims or args.sims
            ev = os.path.join(run_dir, "eval", f"gen{gen}_valueab.json")
            server = None
            a_spec, b_spec = f"gn{sims}:{out}", f"gy{sims}:{out}"
            if args.eval_server:
                sock = os.path.join(run_dir, "eval_anchor.sock")
                server = EvalServer(out, sock, os.path.join(
                    run_dir, "evalserver.log"), args.eval_device)
                a_spec, b_spec = (f"gn{sims}:remote:{sock}",
                                  f"gy{sims}:remote:{sock}")
            cmd = [PY, "nn/matches.py", "--a", a_spec, "--b", b_spec,
                   "--games", str(args.anchor_games), "--shards",
                   str(args.anchor_shards), "--seed", str(7000 + gen),
                   "--out", ev]
            t0 = time.time()
            try:
                rc = run(cmd, log_path)
            finally:
                if server:
                    server.close()
            summ = {}
            if rc == 0 and os.path.exists(ev):
                with open(ev) as f:
                    summ = json.load(f)["summary"]
            decision = args.leaf_value
            if auto_leaf and summ.get("games"):
                lo, hi = summ["elo_ci95"]
                if lo > 0:
                    decision = "net"
                elif hi < 0:
                    decision = "heur"
                if decision != args.leaf_value:
                    args.leaf_value = decision
                    with open(leaf_file, "w") as f:
                        f.write(decision + "\n")
            emit(run_dir, "valueab", gen=gen, rc=rc,
                 wall=round(time.time() - t0), leaf_value=decision,
                 **{k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in summ.items()})
        free = shutil.disk_usage(run_dir).free // (1 << 30)
        emit(run_dir, "disk", gen=gen, free_gb=free)
    return 0


if __name__ == "__main__":
    sys.exit(main())
