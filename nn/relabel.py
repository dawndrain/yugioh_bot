"""Relabel recorded positions with values from a deeper search.

The value head trained on outcomes and shallow root values never beat
the material heuristic as a leaf value (net leaves lost at every residual
scale). This gives it a better target: every recorded root position of a
generation is rebuilt from its replay key (games.jsonl) in a native engine
clone and searched again with many more simulations and heuristic
leaves; the search's root value becomes the row's root_q. Trained with
--q-mix 1.0 the head then predicts "what a deep search says", which is
the thing a leaf value should be.

Cost: ~2 ms per simulation, so 256 sims is ~0.5 s per position and a
1000-game generation (~35k root rows) takes ~4-5 minutes on 80 workers.

Usage:
  .venv/bin/python nn/relabel.py --dir runs/r7/gen3 --sims 256 --workers 28 \
      [--model models/x.pt | remote:<sock>]   (net priors; default plain)
Writes <dir>/relabeled/shard_*.npz (same rows, root_q replaced,
`relabeled` = True) which train.py loads like any shard directory.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root


def load_games(path):
    games = {}
    with open(path) as f:
        for line in f:
            try:
                g = json.loads(line)
            except ValueError:
                continue
            if "seed4" in g:
                games[int(g["seed"])] = g
    return games


def worker(args, wid, files, q):
    from ygo.features import Vocab
    from ygo.goat import GoatPool
    from ygo.native import ensure_native_factory
    from ygo.ocgcore import CoreLib
    from ygo.procduel import pin_to_cpu
    from ygo.search import GumbelSearch, NetPriors, PlainPriors
    pin_to_cpu(wid)
    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    vocab = Vocab(pool)
    fac = ensure_native_factory(core, vocab)
    priors = PlainPriors()
    if args.model:
        if args.model.startswith("remote:"):
            from ygo.evalserver import RemoteNet
            priors = NetPriors(RemoteNet(args.model[7:]), value="heur")
        else:
            import torch
            torch.set_num_threads(1)
            from ygo.nnagent import NetWrapper
            priors = NetPriors(NetWrapper(args.model, device="cpu"),
                               value="heur")
    games = load_games(os.path.join(args.dir, "games.jsonl"))
    out_dir = os.path.join(args.dir, "relabeled")
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        z = dict(np.load(path))
        n = len(z["z"])
        if "game_seed" not in z:
            q.put((wid, path, 0, 0, "no replay keys in shard"))
            continue
        root_q = z["root_q"].copy()
        relabeled = np.zeros(n, dtype=bool)
        todo = [i for i in range(n) if z["has_policy"][i]
                and not z.get("child", np.zeros(n, bool))[i]]
        # group by game, replay each position once
        by_game = {}
        for i in todo:
            by_game.setdefault(int(z["game_seed"][i]), []).append(i)
        done = 0
        t0 = time.time()
        for gseed, rows in by_game.items():
            g = games.get(gseed)
            if g is None:
                continue
            responses = [bytes.fromhex(h) for h in g["responses"]]
            decks = [(m, e) for m, e in g["decks_shuffled"]]
            for i in sorted(rows, key=lambda i: z["nresp"][i]):
                k = int(z["nresp"][i])
                try:
                    proc = fac.replay_raw(g["seed4"], decks, g["flags"],
                                          g["lp0"], responses[:k])
                except RuntimeError as e:
                    continue
                search = GumbelSearch(priors, sims=args.sims, cap=args.cap,
                                      seed=k, explore=False,
                                      eval_version=args.eval_version)
                try:
                    obs = proc.observe(cap=args.cap, seed=k,
                                       eval_version=args.eval_version,
                                       want_encode=isinstance(priors,
                                                              NetPriors))
                    if obs["winner"] is not None or obs["request"] is None:
                        continue
                    node, needs_eval = search._make_node(obs, 0)
                    node.snap = proc
                    node.request = obs["request"]
                    search._root = node
                    if needs_eval:
                        from ygo.search import Descent
                        search._eval_pending([Descent([node], child=node,
                                                      needs_eval=True)])
                    if len(node.responses) > 1:
                        search.run(node, args.sims)
                    sign = 1.0 if node.player == 0 else -1.0
                    if node.visits:
                        root_q[i] = sign * node.q()
                        relabeled[i] = True
                        done += 1
                finally:
                    search.close()
                    if not proc.closed:
                        proc.close()
        z["root_q"] = root_q.astype(np.float32)
        z["relabeled"] = relabeled
        out = os.path.join(out_dir, os.path.basename(path))
        np.savez_compressed(out, **z)
        q.put((wid, path, done, len(todo), round(time.time() - t0, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--sims", type=int, default=256)
    ap.add_argument("--cap", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default=None)
    ap.add_argument("--eval-version", type=int, default=3)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dir, "shard_*.npz")))
    if not files:
        raise SystemExit(f"no shards in {args.dir}")
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    chunks = [files[i::args.workers] for i in range(args.workers)]
    procs = [ctx.Process(target=worker, args=(args, w, chunks[w], q))
             for w in range(args.workers) if chunks[w]]
    for p in procs:
        p.start()
    t0 = time.time()
    total_done = total = 0
    for _ in range(len(files)):
        wid, path, done, todo, info = q.get()
        total_done += done
        total += todo
        print(f"[w{wid}] {os.path.basename(path)}: {done}/{todo} rows "
              f"relabeled ({info}) [{time.time()-t0:.0f}s]", flush=True)
    for p in procs:
        p.join()
    print(f"relabeled {total_done}/{total} root rows in {time.time()-t0:.0f}s"
          f" -> {os.path.join(args.dir, 'relabeled')}")


if __name__ == "__main__":
    main()
