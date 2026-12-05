"""Self-play data generation with Gumbel search over process snapshots.

Records, at every multi-candidate decision: the state and candidate
actions, the improved-policy target (softmax of logits + sigma(completed
Q) over all root actions, not visit counts), the search's own root value
(root_q, a far lower-variance value target than the outcome in a game
this luck-heavy), and at game end the outcome, a win/draw/loss class and
the final life-point margin as auxiliary targets.

Playout cap randomization (--pcap FRAC,DIV): only a FRAC of decisions get
the full sim budget and a policy target; the rest run sims/DIV and record a
value target only (has_policy = False), so games are ~3x cheaper for the
same number of policy targets.

Shards are flushed every --flush-games games (a killed worker loses at
most that much), as shard_<seed>_<worker>_<k>.npz, plus one line per game
in games.jsonl.

Usage:
  .venv/bin/python nn/selfplay.py --games 50 --sims 48 --workers 8 --teacher script
  .venv/bin/python nn/selfplay.py --games 50 --sims 48 --workers 8 --model models/v3ch.pt
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from ygo.duel import Duel  # noqa: E402
from ygo.features import (ACTION_CARDS, CARD_INT_COLS, MAX_ACTIONS,  # noqa
                          MAX_CARDS, Vocab, encode_actions)
from ygo.goat import GoatPool  # noqa: E402
from ygo.ocgcore import CoreLib  # noqa: E402
from ygo.search import (ExpertPriors, GumbelSearch, NetPriors,  # noqa
                        PlainPriors, terminal_value)

DECKS = {
    "goat_control": "decks/goat_control_pwcq87_1st.ydk",
    "chaos_turbo": "decks/chaos_turbo_flc41_3rd.ydk",
    "warrior": "decks/warrior_flc41_1st.ydk",
    "panda_burn": "decks/panda_burn_pwcq89_3rd.ydk",
}


def make_priors(args, pool):
    if args.teacher == "script":
        return ExpertPriors(args.expert_prior), True
    if args.model and args.model.startswith("remote:"):
        # eval server: this worker never imports torch
        from ygo.evalserver import RemoteNet
        return NetPriors(RemoteNet(args.model[len("remote:"):]),
                         value=args.leaf_value), False
    if args.model:
        # torch is imported here, AFTER the engine factory was forked: a
        # torch-loaded process forks in ~10 ms instead of ~1 ms, and every
        # engine clone inherits its ancestor's cost
        import torch
        torch.set_num_threads(1)  # one search process = one thread
        from ygo.nnagent import NetWrapper
        if not hasattr(make_priors, "_wrapper"):
            make_priors._wrapper = NetWrapper(args.model, device=args.device)
        return NetPriors(make_priors._wrapper, value=args.leaf_value), False
    return PlainPriors(), False


def play_one(core, pool, vocab, decks, seed, args, priors, use_script):
    rng = random.Random(seed)
    names = rng.sample(list(decks), 2) if args.mirror_frac <= rng.random() \
        else [rng.choice(list(decks))] * 2
    from ygo.native import get_native_factory
    from ygo.procduel import get_factory
    nfac = get_native_factory() if not use_script else None
    fac = get_factory()
    if nfac is not None:
        duel = nfac.new_game(decks[names[0]], decks[names[1]], seed)
    elif fac is not None:
        duel = fac.new_game(decks[names[0]], decks[names[1]], seed)
    else:
        duel = Duel(core, decks[names[0]], decks[names[1]], seed=seed)
    from ygo.search import make_search
    search = make_search(priors, sims=args.sims, cap=args.cap,
                         seed=seed, explore=True, max_parked=args.parked,
                         record_children=args.record_children > 0,
                         eval_version=args.eval_version)
    script_factory = None
    if use_script:
        def script_factory(pool=pool, seed=seed):
            from ygo.heuristics import GoatHeuristicAgent
            return GoatHeuristicAgent(pool, seed=seed)
    frac, div = args.pcap
    samples = []
    seen, seen_turn = Counter(), -1
    n_full = n_cheap = n_child = 0
    try:
        while True:
            request = duel.next_request()
            if request is None:
                break
            if duel.turn != seen_turn:
                seen.clear()
                seen_turn = duel.turn
            seen[duel._last_raw] += 1
            if (duel.turn > args.max_turns
                    or len(duel.responses) > args.max_decisions
                    or seen[duel._last_raw] > 25):
                duel.winner = 2
                break
            full = rng.random() < frac
            sims = args.sims if full else max(4, args.sims // div)
            response, root = search.search(
                duel, request, sims=sims, script_factory=script_factory,
                vocab=vocab, record=True)
            if response is None:
                break
            if root.terminal_value is None and len(root.responses) > 1 \
                    and root.obs is not None and "encode" in root.obs:
                cards, glob, _ = root.obs["encode"]
                me = request.player
                sign = 1.0 if me == 0 else -1.0
                heur = float(np.tanh(root.obs["heur"])) * sign
                policy = (search.improved_policy(root) if full
                          else np.zeros(len(root.responses), np.float32))
                enc_acts = root.obs["encode"][2]
                if enc_acts is None or len(enc_acts) != len(root.responses):
                    enc_acts = encode_actions(request, root.responses, vocab)
                samples.append(dict(
                    game_seed=seed, nresp=len(duel.responses),
                    cards=cards, glob=glob, actions=enc_acts,
                    policy=policy, has_policy=full, player=me,
                    heuristic=heur, root_q=sign * root.q(),
                    turn=duel.turn))
                n_full += full
                n_cheap += not full
                if full and args.record_children > 0:
                    for c in search.child_records(root, args.record_children):
                        samples.append(dict(
                            game_seed=seed, nresp=len(duel.responses),
                            cards=c["cards"], glob=c["glob"],
                            actions=np.zeros((0, 3 + ACTION_CARDS), np.int32),
                            policy=np.zeros(0, np.float32), has_policy=False,
                            player=c["player"], heuristic=c["heuristic"],
                            root_q=c["q"], turn=duel.turn, child=True))
                        n_child += 1
            duel.respond(response)
    finally:
        search.close()
    winner = duel.winner if duel.winner is not None else 2
    from ygo.state import snapshot
    players = duel.snapshot() if hasattr(duel, "clone") else snapshot(duel)
    lp = (players[0].lp, players[1].lp)
    duel.close()
    z0 = terminal_value(winner)
    margin0 = max(-1.0, min(1.0, (lp[0] - lp[1]) / 8000.0))
    for s in samples:
        sign = 1.0 if s["player"] == 0 else -1.0
        z = z0 * sign
        s["z"] = np.float32(z)
        s["residual"] = np.float32(z - s["heuristic"])
        s["wdl"] = np.int8(2 if z > 0 else (1 if z == 0 else 0))
        s["margin"] = np.float32(margin0 * sign)
    info = dict(decks=names, winner=winner, turns=duel.turn, lp=lp,
                # replay key: with these any recorded position of the game
                # can be rebuilt (relabel.py), ~10 KB per game
                seed4=[int(x) for x in duel.seed],
                decks_shuffled=[[list(m), list(e)] for m, e in duel._decks],
                flags=int(duel._flags), lp0=int(duel._lp),
                responses=[r.hex() for r in duel.responses],
                samples=len(samples), full=n_full, cheap=n_cheap,
                child_rows=n_child,
                sims=search.stats["sims"], clones=search.stats["clones"],
                rejected=search.stats["rejected"])
    return samples, info


def pack(samples):
    n = len(samples)
    cards = np.zeros((n, MAX_CARDS, CARD_INT_COLS), dtype=np.int32)
    glob = np.zeros((n, 16), dtype=np.float32)
    actions = np.zeros((n, MAX_ACTIONS, 3 + ACTION_CARDS), dtype=np.int32)
    mask = np.zeros((n, MAX_ACTIONS), dtype=bool)
    policy = np.zeros((n, MAX_ACTIONS), dtype=np.float32)
    has_policy = np.zeros(n, dtype=bool)
    z = np.zeros(n, dtype=np.float32)
    residual = np.zeros(n, dtype=np.float32)
    heur = np.zeros(n, dtype=np.float32)
    root_q = np.zeros(n, dtype=np.float32)
    wdl = np.zeros(n, dtype=np.int8)
    margin = np.zeros(n, dtype=np.float32)
    player = np.zeros(n, dtype=np.int8)
    turn = np.zeros(n, dtype=np.int16)
    child = np.zeros(n, dtype=bool)
    game_seed = np.zeros(n, dtype=np.int64)
    nresp = np.zeros(n, dtype=np.int32)
    for i, s in enumerate(samples):
        a = min(len(s["policy"]), MAX_ACTIONS)
        cards[i] = s["cards"]
        glob[i] = s["glob"]
        actions[i, :a] = s["actions"][:a]
        mask[i, :a] = True
        p = s["policy"][:a]
        policy[i, :a] = p / max(p.sum(), 1e-9) if s["has_policy"] else 0
        has_policy[i] = s["has_policy"]
        z[i] = s["z"]
        residual[i] = s["residual"]
        heur[i] = s["heuristic"]
        root_q[i] = s["root_q"]
        wdl[i] = s["wdl"]
        margin[i] = s["margin"]
        player[i] = s["player"]
        turn[i] = s["turn"]
        child[i] = s.get("child", False)
        game_seed[i] = s.get("game_seed", 0)
        nresp[i] = s.get("nresp", 0)
    return dict(cards=cards, glob=glob, actions=actions, mask=mask,
                policy=policy, has_policy=has_policy, z=z,
                residual=residual, heuristic=heur, root_q=root_q, wdl=wdl,
                margin=margin, player=player, turn=turn, child=child,
                game_seed=game_seed, nresp=nresp)


def worker(args, worker_id):
    from ygo.procduel import ensure_factory, pin_to_cpu
    pin_to_cpu(worker_id)
    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    vocab = Vocab(pool)
    decks = {n: pool.load_decklist(DECKS[n]) for n in args.decks.split(",")}

    def script_factory(pool=pool, seed=args.seed + worker_id):
        from ygo.heuristics import GoatHeuristicAgent
        return GoatHeuristicAgent(pool, seed=seed)
    ensure_factory(core, script_factory, vocab)  # before torch is imported
    if args.engine == "native" and args.teacher != "script":
        from ygo.native import ensure_native_factory
        ensure_native_factory(core, vocab)
    priors, use_script = make_priors(args, pool)
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "games.jsonl"), "a")
    t0 = time.time()
    buf, k = [], 0

    def flush():
        nonlocal buf, k
        if not buf:
            return
        path = os.path.join(args.out,
                            f"shard_{args.seed}_{worker_id}_{k}.npz")
        np.savez_compressed(path, **pack(buf))
        print(f"[w{worker_id}] wrote {path} ({len(buf)} samples)",
              flush=True)
        buf, k = [], k + 1
    for g in range(args.games):
        seed = args.seed + worker_id * 1_000_000 + g
        tg = time.time()
        try:
            samples, info = play_one(core, pool, vocab, decks, seed, args,
                                     priors, use_script)
        except Exception as e:
            print(f"[w{worker_id}] game {g} failed: {e!r}", flush=True)
            continue
        buf.extend(samples)
        info.update(worker=worker_id, game=g, seed=seed,
                    secs=round(time.time() - tg, 1))
        log.write(json.dumps(info) + "\n")
        log.flush()
        print(f"[w{worker_id}] {g+1}/{args.games} {info['decks'][0]} vs "
              f"{info['decks'][1]} winner {info['winner']} t{info['turns']} "
              f"{info['samples']} samples ({info['full']} full) "
              f"{info['secs']}s  avg {(time.time()-t0)/(g+1):.0f}s/game",
              flush=True)
        if (g + 1) % args.flush_games == 0:
            flush()
    flush()
    log.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20, help="games per worker")
    ap.add_argument("--sims", type=int, default=48)
    ap.add_argument("--cap", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    ap.add_argument("--model", default=None,
                    help="checkpoint for net-guided selfplay")
    ap.add_argument("--teacher", default=None, choices=[None, "script"],
                    help="'script': expert-iteration teacher priors")
    ap.add_argument("--expert-prior", type=float, default=0.6)
    ap.add_argument("--engine", default="native", choices=["native", "python"],
                    help="engine child for net-guided search: the native "
                         "duelserver (deps/build_duelserver.sh) or the "
                         "Python child; the scripted teacher always uses "
                         "the Python child")
    ap.add_argument("--eval-version", type=int, default=None,
                    help="heuristic version for leaf values and recorded "
                         "heuristics (1 default; 3 = position-aware stat +"
                         " battle exposure)")
    ap.add_argument("--record-children", type=int, default=4,
                    help="also record value rows for root children with at"
                         " least this many visits (0 = off): the off-policy"
                         " positions the value head is evaluated on")
    ap.add_argument("--leaf-value", default="heur", choices=["heur", "net"],
                    help="leaf value under net priors: the heuristic alone "
                         "(measured +83 Elo vs script) or heuristic + net "
                         "residual (measured -215; the value head is not "
                         "calibrated on off-policy leaf positions)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pcap", default="0.25,4",
                    help="playout cap randomization FRAC,DIV; '1,1' = off")
    ap.add_argument("--flush-games", type=int, default=10)
    ap.add_argument("--parked", type=int, default=32,
                    help="max parked engine processes per search")
    ap.add_argument("--decks", default=",".join(DECKS))
    ap.add_argument("--mirror-frac", type=float, default=0.0,
                    help="fraction of games that are deck mirrors")
    ap.add_argument("--max-turns", type=int, default=120)
    ap.add_argument("--max-decisions", type=int, default=4000)
    args = ap.parse_args()
    frac, div = args.pcap.split(",")
    args.pcap = (float(frac), int(div))
    if args.workers <= 1:
        worker(args, 0)
        return
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(args, w))
             for w in range(args.workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
