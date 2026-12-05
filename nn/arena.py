"""Arena: round-robin matches between (deck, agent) entrants with Elo.

Usage:
  /usr/bin/python3 nn/arena.py --games 50 --agents random           # deck RR
  /usr/bin/python3 nn/arena.py --games 8 --agents random,greedy    # mixed
"""
import argparse
import itertools
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from ygo.duel import Duel, GreedyAgent, RandomAgent
from ygo.goat import GoatPool
from ygo.mcts import MCTSAgent
from ygo.ocgcore import CoreLib

DECKS = {
    "goat_control": "decks/goat_control_pwcq87_1st.ydk",
    "chaos_turbo": "decks/chaos_turbo_flc41_3rd.ydk",
    "warrior": "decks/warrior_flc41_1st.ydk",
    "panda_burn": "decks/panda_burn_pwcq89_3rd.ydk",
}


_net_cache = {}


def make_agent(kind, seed):
    if kind == "random":
        return RandomAgent(seed=seed)
    if kind == "greedy":
        return GreedyAgent(seed=seed, cap=8)
    if kind == "script":
        from ygo.goat import GoatPool
        from ygo.heuristics import GoatHeuristicAgent
        from ygo.ocgcore import CardDatabase
        if "script_pool" not in _net_cache:
            _net_cache["script_pool"] = GoatPool(CardDatabase())
        return GoatHeuristicAgent(_net_cache["script_pool"], seed=seed)
    if kind.startswith("mcts"):
        spec = kind[4:]
        ev = None
        if "e" in spec:
            spec, _, evs = spec.partition("e")
            ev = int(evs)
        sims = int(spec) if spec else 48
        return MCTSAgent(sims=sims, cap=10, seed=seed, eval_version=ev)
    if kind.startswith("exit"):
        from ygo.goat import GoatPool
        from ygo.mcts import ScriptMCTSAgent
        from ygo.ocgcore import CardDatabase
        if "script_pool" not in _net_cache:
            _net_cache["script_pool"] = GoatPool(CardDatabase())
        sims = int(kind[4:]) if len(kind) > 4 else 48
        return ScriptMCTSAgent(_net_cache["script_pool"], sims=sims,
                               seed=seed)
    if kind.startswith("g") and not kind.startswith("greedy"):
        # Gumbel search over process snapshots (ygo/search.py):
        #   gN        plain (uniform root priors, UCT below)
        #   gsN       scripted-expert priors
        #   gnN:path  net priors + net value
        #   gyN:path  net priors + heuristic leaf value (isolation test)
        #   gvN:path  script priors + net leaf value (isolation test)
        # optional eN suffix picks the heuristic eval version (g48e2)
        from ygo.search import GumbelAgent
        name, _, path = kind.partition(":")
        spec = name[1:]
        sub = "plain"
        if spec.startswith("s"):
            sub, spec = "script", spec[1:]
        elif spec.startswith("n"):
            sub, spec = "net", spec[1:]
        elif spec.startswith("y"):
            sub, spec = "net_heurvalue", spec[1:]
        elif spec.startswith("v"):
            sub, spec = "expert_netvalue", spec[1:]
        elif spec.startswith("w"):
            sub, spec = "net_depth1value", spec[1:]
        ev = None
        if "e" in spec:
            spec, _, evs = spec.partition("e")
            ev = int(evs)
        sims = int(spec) if spec else 48
        pool = wrapper = None
        if sub in ("script", "expert_netvalue"):
            from ygo.goat import GoatPool
            from ygo.ocgcore import CardDatabase
            if "script_pool" not in _net_cache:
                _net_cache["script_pool"] = GoatPool(CardDatabase())
            pool = _net_cache["script_pool"]
        if sub in ("net", "net_heurvalue", "expert_netvalue", "net_depth1value"):
            path = path or "models/v3c.pt"
            if path not in _net_cache:
                if path.startswith("remote:"):
                    from ygo.evalserver import RemoteNet
                    _net_cache[path] = RemoteNet(path[len("remote:"):])
                else:
                    import torch
                    torch.set_num_threads(1)
                    from ygo.nnagent import NetWrapper
                    _net_cache[path] = NetWrapper(path, device="cpu")
            wrapper = _net_cache[path]
        return GumbelAgent(sub, sims=sims, cap=10, seed=seed, pool=pool,
                           wrapper=wrapper, eval_version=ev)
    if kind.startswith("claude"):
        # claude | claude:<model> | claude:<model>:<effort>
        from ygo.llmagent import ClaudeAgent, DEFAULT_EFFORT, DEFAULT_MODEL
        parts = kind.split(":")
        model = parts[1] if len(parts) > 1 and parts[1] else DEFAULT_MODEL
        effort = parts[2] if len(parts) > 2 and parts[2] else DEFAULT_EFFORT
        return ClaudeAgent(model=model, effort=effort, seed=seed)
    if kind.startswith("nn"):
        # nn:path or nnmctsN:path
        name, _, path = kind.partition(":")
        path = path or "models/v0.pt"
        if path not in _net_cache:
            from ygo.nnagent import NetWrapper
            _net_cache[path] = NetWrapper(path)
        wrapper = _net_cache[path]
        if name.startswith("nnmcts"):
            from ygo.nnagent import NNMCTSAgent
            sims = int(name[6:]) if len(name) > 6 else 48
            return NNMCTSAgent(wrapper, sims=sims, seed=seed)
        from ygo.nnagent import NNPolicyAgent
        return NNPolicyAgent(wrapper, seed=seed)
    raise ValueError(kind)


def elo_table(entrants, results):
    """Simple iterative Elo fit from aggregate results."""
    ratings = {e: 1500.0 for e in entrants}
    for _ in range(200):
        for (e1, e2), (w1, w2, dr) in results.items():
            n = w1 + w2 + dr
            if not n:
                continue
            score = (w1 + 0.5 * dr) / n
            expected = 1 / (1 + 10 ** ((ratings[e2] - ratings[e1]) / 400))
            delta = 4.0 * (score - expected) * n
            ratings[e1] += delta
            ratings[e2] -= delta
    return ratings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20,
                    help="games per pairing (alternating first player)")
    ap.add_argument("--agents", default="random",
                    help="comma list: random, greedy, mctsN")
    ap.add_argument("--decks", default=",".join(DECKS))
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--out", default=None, help="write results json")
    args = ap.parse_args()

    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    decks = {name: pool.load_decklist(DECKS[name])
             for name in args.decks.split(",")}
    agent_kinds = args.agents.split(",")

    entrants = [(d, a) for d in decks for a in agent_kinds]
    results = {}
    t0 = time.time()
    for e1, e2 in itertools.combinations(entrants, 2):
        w = [0, 0, 0]
        for g in range(args.games):
            first, second = (e1, e2) if g % 2 == 0 else (e2, e1)
            duel = Duel(core, decks[first[0]], decks[second[0]], seed=g)
            agents = [make_agent(first[1], seed=g * 7 + 1),
                      make_agent(second[1], seed=g * 7 + 2)]
            winner = duel.run(agents, max_turns=args.max_turns)
            for ag in agents:
                if hasattr(ag, "close"):
                    ag.close()
            if winner in (None, 2):
                w[2] += 1
            else:
                won = first if winner == 0 else second
                w[0 if won == e1 else 1] += 1
            duel.close()
        results[(e1, e2)] = tuple(w)
        print(f"{e1[0]}+{e1[1]:>7} vs {e2[0]}+{e2[1]:<7}: "
              f"{w[0]:3}-{w[1]:<3} ({w[2]} draws)  [{time.time()-t0:.0f}s]",
              flush=True)

    ratings = elo_table(entrants, results)
    print("\nElo (anchored 1500 avg):")
    for e, r in sorted(ratings.items(), key=lambda kv: -kv[1]):
        print(f"  {r:7.0f}  {e[0]} + {e[1]}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"results": {f"{k[0][0]}+{k[0][1]}|{k[1][0]}+{k[1][1]}":
                                   v for k, v in results.items()},
                       "elo": {f"{e[0]}+{e[1]}": r
                               for e, r in ratings.items()}}, f, indent=2)


if __name__ == "__main__":
    main()
