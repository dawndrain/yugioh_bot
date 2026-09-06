"""Gumbel AlphaZero search over process-forked duel snapshots.

Ported from the tactics_arena engine (mcts.rs choose_gumbel /
improved_policy / select_edge), reshaped for a game where tree nodes hold
live engine copies instead of states:

- Root: Gumbel-top-m candidates from the priors, sequential halving over
  the sim budget, final pick by g + logit + sigma(Q). With the candidate
  cap at 10-12 the m=16 default covers every root action, so halving is
  simply how the budget is spent across them.
- Non-root: the deterministic completed-Q rule (Danihelka 2022 section 5):
  pick the action whose visit share lags the improved policy most.
  Unvisited actions complete Q with the node's running mean, which fixes
  PUCT's Q=0 first-play problem at 32-48 sims. Nodes without priors fall
  back to UCT.
- Policy target: improved_policy() = softmax(logits + sigma(completed Q))
  over all root actions, instead of visit counts that are hopelessly mushy
  at 48 sims.
- Engine: every node that has been expanded keeps a `DuelProc` snapshot
  (a forked child process). A simulation clones the nearest parked
  ancestor (~1 ms) and steps it down the fresh edges, so nothing is ever
  replayed from the start. Parked snapshots are LRU-evicted past
  `max_parked`; the root's is pinned.
- Net leaves: within one halving round the surviving candidates own
  disjoint subtrees, so one descent per candidate is done first, then the
  net evaluates all new leaves in a single batch, then each is finished.
  No virtual loss needed (same argument as tactics_arena's sweep).

Values are stored from player 0's perspective in [-1, 1].
"""
import math
import random

import numpy as np

from .procduel import DuelProc

NO_PROGRESS_PENALTY = 0.05
# leaf value = heuristic + VALUE_SCALE * residual head; the head is trained
# on residual/2 so 2.0 reconstructs it exactly. Smaller scales trade bias
# for precision: the head's RMSE (~0.13 in value units at scale 2) is
# larger than typical heuristic differences between sibling leaves.
import os as _os
VALUE_SCALE = float(_os.environ.get("YGO_VALUE_SCALE", "2.0"))
SIMS_PER_CAND = int(_os.environ.get("YGO_SIMS_PER_CAND", "16"))
# Non-root selection follows the net's prior with no exploration noise, so a
# legal move the net rates near zero is never tried (and, since policy
# targets come from visit counts, never recovers). PRIOR_MIX blends the
# selection policy with uniform: every move gets at least eps/n.
PRIOR_MIX = float(_os.environ.get("YGO_PRIOR_MIX", "0.0"))


class Node:
    __slots__ = ("player", "responses", "children", "visits", "wsum",
                 "terminal_value", "snap", "logits", "leaf_value", "key",
                 "request", "obs", "enc", "heur", "depth", "auto",
                 "edge_autos")

    def __init__(self, player, responses, terminal_value=None):
        self.player = player
        self.responses = responses
        self.children = [None] * len(responses)
        self.visits = 0
        self.wsum = 0.0
        self.terminal_value = terminal_value
        self.snap = None          # parked DuelProc at this decision point
        self.logits = None        # prior logits over responses (or None)
        self.leaf_value = None    # value used when this node was created
        self.key = None
        self.request = None
        self.obs = None           # kept only for the root (recording)
        self.enc = None           # (cards, glob) if record_children
        self.heur = None          # tanh(heuristic), player-0 view
        self.depth = 0            # plies below the search root
        self.auto = ()            # responses to the one-candidate prompts stepped through to get here
        self.edge_autos = None    # native tree: the same per outgoing edge

    def q(self):
        return self.wsum / self.visits if self.visits else 0.0


def terminal_value(winner):
    if winner == 0:
        return 1.0
    if winner == 1:
        return -1.0
    return 0.0


class Descent:
    __slots__ = ("path", "value", "child", "snap", "attach", "needs_eval")

    def __init__(self, path, value=None, child=None, snap=None,
                 attach=None, needs_eval=False):
        self.path = path
        self.value = value
        self.child = child
        self.snap = snap
        self.attach = attach      # (parent, edge index) for a new child
        self.needs_eval = needs_eval


# --- prior / value providers ----------------------------------------------

class PlainPriors:
    """No priors: uniform logits at the root (so Gumbel sampling is
    uniform), UCT below it."""
    want_expert = False
    want_encode = False
    root_only = True

    def logits(self, obs, responses):
        return [0.0] * len(responses)


class ExpertPriors:
    """Expert-iteration priors: the scripted agent's move gets
    `expert_prior` of the mass, the rest is uniform. The expert move is
    always a candidate."""
    want_expert = True
    want_encode = False
    root_only = False

    def __init__(self, expert_prior=0.6):
        self.expert_prior = expert_prior

    def logits(self, obs, responses):
        expert = obs.get("expert")
        n = len(responses)
        if expert is None:
            return [0.0] * n
        if expert not in responses:
            responses.append(expert)
            n += 1
        rest = (1.0 - self.expert_prior) / max(n - 1, 1)
        return [math.log(self.expert_prior if r == expert else rest)
                for r in responses]


class NetPriors:
    """Policy logits and value from the trained net, batched across the
    leaves of one sweep. Value = heuristic + 2 * predicted residual.
    `wrapper` is a NetWrapper (in-process torch) or a RemoteNet (eval
    server; the worker never imports torch)."""
    want_expert = False
    want_encode = True
    root_only = False

    def __init__(self, wrapper, policy="net", value="net",
                 expert_prior=0.6):
        """policy: 'net' | 'expert' (scripted agent's move gets
        expert_prior of the mass); value: 'net' | 'heur' (heuristic leaf
        only). The off-diagonal combinations isolate which head is
        responsible for a guide's strength (tactics_arena's 'y' mode)."""
        self.wrapper = wrapper
        self.policy = policy
        self.value = value
        self.expert_prior = expert_prior
        self.want_expert = policy == "expert"

    def evaluate_batch(self, items):
        """items: list of (obs, responses). Returns list of
        (logits list, value for the acting player)."""
        from .features import MAX_ACTIONS, mask_hidden
        w = self.wrapper
        B = len(items)
        cards0, glob0, acts0 = items[0][0]["encode"]
        cards = np.zeros((B,) + cards0.shape, dtype=np.int64)
        glob = np.zeros((B,) + glob0.shape, dtype=np.float32)
        acts = np.zeros((B, MAX_ACTIONS, acts0.shape[1]), dtype=np.int64)
        counts = np.zeros(B, dtype=np.int64)
        for b, (obs, responses) in enumerate(items):
            c, g, a = obs["encode"]
            cards[b] = mask_hidden(c) if w.masked else c
            glob[b] = g
            n = min(len(responses), MAX_ACTIONS)
            acts[b, :n] = a[:n]
            counts[b] = n
        if hasattr(w, "evaluate_np"):
            rows = w.evaluate_np(cards, glob, acts, counts)
            logits_rows = [np.asarray(lg, dtype=np.float64) for lg, _ in rows]
            res = np.array([r for _, r in rows], dtype=np.float32)
        else:
            import torch
            mask = np.zeros((B, MAX_ACTIONS), dtype=bool)
            for b in range(B):
                mask[b, :counts[b]] = True
            dev = w.device
            with torch.no_grad():
                logits, res_t = w.net(torch.from_numpy(cards).to(dev),
                                      torch.from_numpy(glob).to(dev),
                                      torch.from_numpy(acts).to(dev),
                                      torch.from_numpy(mask).to(dev))
            logits = logits.cpu().numpy()
            res = res_t.cpu().numpy()
            logits_rows = [logits[b, :counts[b]].astype(np.float64)
                           for b in range(B)]
        out = []
        for b, (obs, responses) in enumerate(items):
            if self.policy == "expert":
                lg = ExpertPriors(self.expert_prior).logits(obs, responses)
            else:
                lg = logits_rows[b]
                lg = list(lg - lg.max()) + [-30.0] * (len(responses)
                                                       - len(lg))
            heur = math.tanh(obs["heur"])
            if obs["request"].player == 1:
                heur = -heur
            if self.value == "heur":
                value = heur
            else:  # "net" and "net1" (depth gating happens in the search)
                value = max(-1.0, min(1.0, heur + VALUE_SCALE * float(res[b])))
            out.append((lg, value))
        return out


# --- the search ------------------------------------------------------------

class GumbelSearch:
    def __init__(self, priors=None, sims=48, cap=12, m=16, c_visit=50.0,
                 c_scale=1.0, c_uct=1.2, seed=None, max_parked=32,
                 eval_version=None, explore=True, max_depth=200,
                 record_children=False):
        self.priors = priors or PlainPriors()
        self.sims = sims
        self.cap = cap
        self.m = m
        self.c_visit = c_visit
        self.c_scale = c_scale
        self.c_uct = c_uct
        self.rng = random.Random(seed)
        self.max_parked = max_parked
        self.eval_version = eval_version
        self.explore = explore
        self.max_depth = max_depth
        self.record_children = record_children  # keep features per node
        self._parked = []       # LRU of nodes holding snaps (root excluded)
        self._root = None
        self.stats = {"sims": 0, "clones": 0, "rejected": 0}

    # -- snapshot bookkeeping -------------------------------------------

    def _opts(self, want_root=False):
        p = self.priors
        return dict(cap=self.cap, seed=self.rng.getrandbits(32),
                    eval_version=self.eval_version,
                    want_expert=p.want_expert,
                    want_encode=p.want_encode or want_root)

    def _park(self, node, snap):
        node.snap = snap
        self._parked.append(node)
        while len(self._parked) > self.max_parked:
            old = self._parked.pop(0)
            if old.snap is not None and old is not self._root:
                old.snap.close()
                old.snap = None

    def _free_tree(self, node, keep=None):
        """Close every snapshot in `node`'s subtree except under `keep`."""
        stack = [node]
        while stack:
            n = stack.pop()
            if n is keep:
                continue
            if n.snap is not None:
                n.snap.close()
                n.snap = None
            stack.extend(c for c in n.children if c is not None)
        self._parked = [n for n in self._parked if n.snap is not None]

    def close(self):
        if self._root is not None:
            self._free_tree(self._root)
            self._root = None

    # -- node creation ----------------------------------------------------

    def _make_node(self, obs, chooser):
        """Build the node for a step result. Returns (node, needs_eval)."""
        if obs["winner"] is not None or obs["request"] is None:
            return Node(0, [], terminal_value=terminal_value(
                obs["winner"] if obs["winner"] is not None else 2)), False
        request = obs["request"]
        responses = list(obs["responses"])
        node = Node(request.player, responses)
        node.key = obs["key"]
        node.auto = tuple(obs.get("auto") or ())
        node.request = request
        heur = math.tanh(obs["heur"])
        node.leaf_value = heur
        node.heur = heur
        if self.record_children and "encode" in obs:
            node.enc = (obs["encode"][0], obs["encode"][1])
        if isinstance(self.priors, NetPriors):
            node.obs = obs
            return node, True
        if not self.priors.root_only:
            node.logits = self.priors.logits(obs, responses)
            if len(responses) != len(node.children):
                node.children = [None] * len(responses)
        return node, False

    # -- selection --------------------------------------------------------

    def _sigma(self, node):
        max_n = max((c.visits for c in node.children if c is not None),
                    default=0)
        return (self.c_visit + max_n) * self.c_scale

    def _completed_q(self, node):
        """Q per action in the acting player's view; unvisited actions get
        the node's running mean."""
        sign = 1.0 if node.player == 0 else -1.0
        v_node = sign * node.q()
        return [sign * c.q() if c is not None and c.visits else v_node
                for c in node.children]

    def _improved_policy(self, node):
        q = self._completed_q(node)
        s = self._sigma(node)
        z = [l + s * qi for l, qi in zip(node.logits, q)]
        mx = max(z)
        e = [math.exp(v - mx) for v in z]
        tot = sum(e)
        p = [v / tot for v in e]
        if PRIOR_MIX > 0 and len(p) > 1:
            u = PRIOR_MIX / len(p)
            p = [(1.0 - PRIOR_MIX) * v + u for v in p]
        return p

    def _select(self, node):
        if node.logits is not None:
            pi = self._improved_policy(node)
            total = sum(c.visits for c in node.children if c is not None)
            best_i, best_u = 0, -1e18
            for i, c in enumerate(node.children):
                n_i = c.visits if c is not None else 0
                u = pi[i] - n_i / (1.0 + total)
                if u > best_u:
                    best_i, best_u = i, u
            return best_i
        sign = 1.0 if node.player == 0 else -1.0
        log_n = math.log(node.visits + 1)
        best_i, best_u = 0, -1e18
        for i, c in enumerate(node.children):
            if c is None:
                u = 1e9 + self.rng.random()
            else:
                u = sign * c.q() + self.c_uct * math.sqrt(
                    log_n / (c.visits + 1))
            if u > best_u:
                best_i, best_u = i, u
        return best_i

    # -- one simulation, split into descend / finish -----------------------

    def _descend(self, root, forced_edge=None):
        path, edges, node = [root], [], root
        first = True
        while node.terminal_value is None:
            if len(path) > self.max_depth:
                return Descent(path, value=node.q())
            i = forced_edge if (first and forced_edge is not None) \
                else self._select(node)
            first = False
            edges.append(i)
            child = node.children[i]
            if child is None:
                break
            path.append(child)
            node = child
        leaf_parent = path[-1]
        if leaf_parent.terminal_value is not None:
            return Descent(path, value=leaf_parent.terminal_value)
        if not leaf_parent.responses:
            return Descent(path, value=leaf_parent.leaf_value or 0.0)
        for start in range(len(path) - 1, -1, -1):
            if path[start].snap is not None and not path[start].snap.closed:
                break
        else:
            raise RuntimeError("no snapshot on path (root must be parked)")
        # clone the nearest parked ancestor and take the first step in the
        # same round trip; later steps (rare: only when parked snapshots
        # were evicted along the path) go one by one
        snap = None
        self.stats["clones"] += 1
        for depth in range(start, len(edges)):
            node_here = path[depth]
            try:
                if snap is None:
                    snap, obs = path[start].snap.clone(
                        step=(node_here.responses[edges[depth]],
                              self._opts()))
                else:
                    obs = snap.step(node_here.responses[edges[depth]],
                                    **self._opts())
            except RuntimeError:
                self.stats["rejected"] += 1
                if snap is not None:
                    snap.close()
                if depth + 1 < len(path):
                    return Descent(path[:depth + 1], value=0.0)
                child = Node(0, [], terminal_value=(
                    -1.0 if node_here.player == 0 else 1.0))
                return Descent(path, value=child.terminal_value,
                               child=child, attach=(node_here, edges[depth]))
            if depth + 1 < len(path):
                nxt = path[depth + 1]
                if nxt.key is not None and obs.get("key") is not None \
                        and obs["key"] != nxt.key:
                    value = math.tanh(obs["heur"]) if obs["winner"] is None \
                        else terminal_value(obs["winner"])
                    snap.close()
                    return Descent(path[:depth + 2], value=value)
                continue
            child, needs_eval = self._make_node(obs, node_here.player)
            child.depth = depth + 1
            if child.terminal_value is None and child.key is not None:
                if any(n.key == child.key for n in path):
                    pen = NO_PROGRESS_PENALTY if node_here.player == 0 \
                        else -NO_PROGRESS_PENALTY
                    child = Node(node_here.player, [],
                                 terminal_value=child.leaf_value - pen)
                    needs_eval = False
            return Descent(path, value=child.terminal_value, child=child,
                           snap=snap, attach=(node_here, edges[depth]),
                           needs_eval=needs_eval)
        raise AssertionError("unreachable")

    def _finish(self, d):
        child = d.child
        if d.attach is not None:
            parent, i = d.attach
            parent.children[i] = child
            d.path.append(child)
        if child is not None and child.terminal_value is None:
            if d.value is None:
                d.value = child.leaf_value
            if d.snap is not None and child.responses:
                self._park(child, d.snap)
            elif d.snap is not None:
                d.snap.close()
        elif d.snap is not None:
            d.snap.close()
        for n in d.path:
            n.visits += 1
            n.wsum += d.value
        self.stats["sims"] += 1
        return d.value

    def _eval_pending(self, descents):
        pend = [d for d in descents if d.needs_eval]
        if not pend:
            return
        items = [(d.child.obs, d.child.responses) for d in pend]
        for d, (logits, value) in zip(pend, self.priors.evaluate_batch(items)):
            node = d.child
            node.logits = logits
            if len(node.responses) != len(node.children):
                node.children = [None] * len(node.responses)
            if getattr(self.priors, "value", "net") == "net1" \
                    and node.depth != 1:
                node.leaf_value = node.heur   # net value only at depth 1
            else:
                node.leaf_value = value if node.player == 0 else -value
            d.value = node.leaf_value
            if node is not self._root:
                node.obs = None
            d.needs_eval = False

    def _sweep(self, root, edges):
        descents = [self._descend(root, forced_edge=e) for e in edges]
        self._eval_pending(descents)
        for d in descents:
            self._finish(d)

    # -- root: Gumbel top-m + sequential halving ----------------------------

    def _gumbel(self):
        u = self.rng.random()
        return -math.log(-math.log(max(u, 1e-12)))

    def run(self, root, sims):
        """Spend `sims` simulations at `root`; returns the chosen edge.
        The budget scales with the number of candidates (SIMS_PER_CAND
        each, at least 8): a 2-way chain window does not deserve the
        budget of a 12-way main phase (tactics_arena: ~40% cheaper for
        free)."""
        n = len(root.responses)
        if n <= 1:
            return 0
        sims = min(sims, max(8, SIMS_PER_CAND * n))
        logits = root.logits if root.logits is not None else [0.0] * n
        g = [self._gumbel() if self.explore else 0.0 for _ in range(n)]
        order = sorted(range(n), key=lambda i: -(g[i] + logits[i]))
        cand = order[:min(self.m, n)]
        rounds = max(1, math.ceil(math.log2(len(cand))))
        used = 0
        sign = 1.0 if root.player == 0 else -1.0
        for r in range(rounds):
            per = max(1, (sims - used) // ((rounds - r) * len(cand)))
            for _ in range(per):
                self._sweep(root, cand)
                used += len(cand)
            if len(cand) <= 1:
                break
            s = self._sigma(root)

            def score(i):
                c = root.children[i]
                q = sign * c.q() if c is not None and c.visits \
                    else sign * root.q()
                return g[i] + logits[i] + s * q
            cand = sorted(cand, key=lambda i: -score(i))
            cand = cand[:max(1, math.ceil(len(cand) / 2))]
        return cand[0]

    def improved_policy(self, root):
        if root.logits is None:
            root.logits = [0.0] * len(root.responses)
        return np.array(self._improved_policy(root), dtype=np.float32)

    # -- public: search from a live in-process duel -----------------------

    def _reroot(self, duel):
        """Walk the previous tree along the responses actually played;
        returns the reached node (with its snapshot if still parked) or
        None."""
        node = self._root
        if node is None:
            return None
        played = duel.responses[self._root_nresp:]
        k = 0
        while k < len(played):
            if node is None or node.terminal_value is not None:
                node = None
                break
            try:
                i = node.responses.index(played[k])
            except ValueError:
                node = None
                break
            child = node.children[i]
            if child is None:
                node = None
                break
            # the child sits past its run of forced (one-candidate) prompts;
            # the game must have answered them the same way
            auto = list(child.auto)
            got = played[k + 1:k + 1 + len(auto)]
            if got != auto[:len(got)]:
                node = None
                break
            k += 1 + len(auto)
            node = child
        if node is not None and k > len(played):
            return "pending"  # the game is inside that forced run: keep the tree
        if node is None or node.terminal_value is not None \
                or not node.responses:
            self.close()
            return None
        self._free_tree(self._root, keep=node)
        return node

    _root_nresp = 0

    def search(self, duel, request, sims=None, script_factory=None,
               vocab=None, record=False):
        """Run a search for the pending `request` of the live `duel`.
        Returns (response bytes, root node)."""
        sims = self.sims if sims is None else sims
        root = self._reroot(duel)
        pending = root == "pending"
        if pending:
            root = None
        fresh = root is None or root.snap is None or root.snap.closed
        if fresh:
            from .native import get_native_factory
            from .procduel import get_factory
            fac = get_factory()
            nfac = get_native_factory()
            if hasattr(duel, "clone"):        # ProcGame / NativeGame: O(1)
                snap = duel.clone()
            elif nfac is not None and not self.priors.want_expert:
                snap = nfac.replay(duel)      # native child: cheapest forks
            elif fac is not None:             # torch-free ancestor: replay
                snap = fac.replay(duel)
            else:
                snap = DuelProc.fork_from(duel, script_factory=script_factory,
                                          vocab=vocab)
            obs = snap.observe(**self._opts(want_root=record))
            node, needs_eval = self._make_node(obs, request.player)
            if pending and len(node.responses) == 1:
                # a forced prompt inside the reused tree's run: answer it,
                # keep the old tree for the next real decision
                snap.close()
                node.request = request
                return node.responses[0], node
            if pending:
                self.close()  # parity broken: the child saw one candidate here
            if node.terminal_value is not None or not node.responses:
                snap.close()
                self._root = None
                return (node.responses[0] if node.responses else None), node
            if record:
                node.obs = obs
            if root is not None and root.key == node.key \
                    and root.responses == node.responses and root.visits:
                node.children = root.children  # keep statistics
                node.visits, node.wsum = root.visits, root.wsum
                if root.logits is not None and len(root.logits) == len(
                        node.responses):
                    node.logits = root.logits
                    needs_eval = False
            elif root is not None:
                self._free_tree(root)  # stats unusable: drop its snaps
            root = node
            root.snap = snap
            if needs_eval:
                d = Descent([root], child=root, needs_eval=True)
                self._eval_pending([d])
        else:
            self._parked = [n for n in self._parked if n is not root]
            if record and root.obs is None:
                root.obs = root.snap.observe(**self._opts(want_root=True))
                root.obs["responses"] = root.responses
        self._root = root
        self._root_nresp = len(duel.responses)
        if root.request is None:
            root.request = request
        if len(root.responses) == 1:
            return root.responses[0], root
        best = self.run(root, sims)
        return root.responses[best], root

    def child_records(self, root, min_visits=4):
        """Value-only training rows for the root's children: the positions
        after each candidate move, with the search's own value as target.
        These are the off-policy leaf positions the value head is asked
        about during search and never saw when trained on played
        positions only. Each row: cards, glob, player, heuristic, q (actor
        view), visits."""
        out = []
        for child in root.children:
            if child is None or child.enc is None or child.visits < min_visits:
                continue
            if child.terminal_value is not None or child.heur is None:
                continue
            sign = 1.0 if child.player == 0 else -1.0
            out.append(dict(cards=child.enc[0], glob=child.enc[1],
                            player=child.player, heuristic=sign * child.heur,
                            q=sign * child.q(), visits=child.visits))
        return out

    def visit_counts(self, root):
        return np.array([c.visits if c is not None else 0
                         for c in root.children], dtype=np.float32)




# --- the same search, run inside the engine child ---------------------------

class NativeSearch(GumbelSearch):
    """GumbelSearch's interface over the tree that lives in the native
    child (deps/duelserver.cpp, C_SEARCH). The child holds the root
    position, expands nodes by fork-and-replay, and asks this side for net
    evaluations one batch at a time; the finished tree comes back and is
    rebuilt as Node objects, so improved_policy/child_records/the recorder
    see exactly what they saw before. Expert (scripted) priors are not
    supported: use GumbelSearch for those."""

    def __init__(self, priors=None, sims=48, cap=12, m=16, seed=None,
                 eval_version=None, explore=True, max_depth=200,
                 record_children=False, **_ignored):
        super().__init__(priors, sims=sims, cap=cap, m=m, seed=seed,
                         eval_version=eval_version, explore=explore,
                         max_depth=max_depth, record_children=record_children)
        if self.priors.want_expert:
            raise ValueError("NativeSearch: expert priors need GumbelSearch")
        self.mode = 1 if isinstance(self.priors, NetPriors) else 0
        self.proc = None

    # -- process lifecycle
    def _spawn(self, duel):
        from .native import get_native_factory
        nfac = get_native_factory()
        if hasattr(duel, "clone") and hasattr(duel, "proc"):   # NativeGame
            self.proc = duel.clone()
        elif nfac is not None:
            self.proc = nfac.replay(duel)
        else:
            raise RuntimeError("NativeSearch needs the native factory")
        self._root_nresp = len(duel.responses)

    def close(self):
        if self.proc is not None:
            try:
                self.proc.close()
            except Exception:
                pass
            self.proc = None
        self._root = None

    # -- evaluation requests from the child
    def _evaluate(self, body):
        from .native import (NativeRequest, _R, _W, MAX_CARDS, CARD_COLS,
                             ACTION_COLS)
        r = _R(body)
        n = r.u32()
        items, depths = [], []
        for _ in range(n):
            player, depth, heur, k = r.u8(), r.u16(), r.f32(), r.u8()
            enc = r.bytes()
            cards = np.frombuffer(enc, dtype=np.int16, count=MAX_CARDS * CARD_COLS)
            cards = cards.reshape(MAX_CARDS, CARD_COLS).astype(np.int32)
            off = MAX_CARDS * CARD_COLS * 2
            glob = np.frombuffer(enc, dtype=np.float32, count=16, offset=off).copy()
            acts = np.frombuffer(enc, dtype=np.int16, count=k * ACTION_COLS,
                                 offset=off + 64).reshape(k, ACTION_COLS).astype(np.int32)
            req = NativeRequest(player, 0, b"")
            items.append(({"encode": (cards, glob, acts), "heur": heur,
                           "request": req}, [None] * k))
            depths.append(depth)
        out = self.priors.evaluate_batch(items)
        w = _W()
        w.u32(n)
        for (obs, resps), (logits, value), depth in zip(items, out, depths):
            if getattr(self.priors, "value", "net") == "net1" and depth != 1:
                h = math.tanh(obs["heur"])
                value = h if obs["request"].player == 0 else -h
            w.u8(len(resps))
            for i in range(len(resps)):
                w.f32(float(logits[i]) if i < len(logits) else -30.0)
            w.f32(float(value))
        return w.get()

    def _search_call(self, payload):
        from .native import _send, _recv, C_SEARCH, C_EVAL, RP_OK, RP_ERR, RP_EVAL, _R
        sock = self.proc.sock
        _send(sock, C_SEARCH, payload)
        while True:
            tag, body = _recv(sock)
            if tag is None:
                self.proc.closed = True
                raise RuntimeError("search child died")
            if tag == RP_EVAL:
                _send(sock, C_EVAL, self._evaluate(body))
            elif tag == RP_OK:
                return body
            elif tag == RP_ERR:
                raise RuntimeError(_R(body).bytes().decode(errors="replace"))

    # -- rebuild the child's tree as Node objects
    def _build(self, body, request):
        from .native import NativeRequest, _R, MAX_CARDS, CARD_COLS, ACTION_COLS
        r = _R(body)
        best, sims, forks, rejected, root_i, n = (r.i32(), r.u32(), r.u32(),
                                                   r.u32(), r.i32(), r.u32())
        transpositions = r.u32()
        self.stats["sims"] += sims
        self.stats["clones"] += forks
        self.stats["rejected"] += rejected
        self.stats["transpositions"] = self.stats.get("transpositions", 0) + transpositions
        self.last_transpositions = transpositions
        nodes, kids = [], []
        for _ in range(n):
            player = r.u8(); terminal = r.u8(); tv = r.f32()
            visits = r.u32(); wsum = r.f32(); depth = r.u16()
            has_logits = r.u8(); k = r.u8(); logits = [r.f32() for _ in range(k)]
            leaf_value = r.f32(); heur_raw = r.f32(); has_key = r.u8(); key = r.raw(16)
            msg = r.u8(); raw = r.bytes()
            responses = [r.bytes() for _ in range(r.u8())]
            children = [r.i32() for _ in range(r.u8())]
            edge_autos = [tuple(r.bytes() for _ in range(r.u8())) for _ in children]
            has_enc = r.u8(); enc = r.bytes() if has_enc else None
            node = Node(player, responses, terminal_value=tv if terminal else None)
            node.visits, node.wsum, node.depth = visits, wsum, depth
            node.logits = logits if has_logits else None
            node.leaf_value = leaf_value
            node.heur = math.tanh(heur_raw)
            node.key = bytes(key) if has_key else None
            node.request = NativeRequest(player, msg, raw) if raw else None
            node.auto = ()
            node.edge_autos = edge_autos
            if enc is not None:
                cards = np.frombuffer(enc, dtype=np.int16, count=MAX_CARDS * CARD_COLS)
                cards = cards.reshape(MAX_CARDS, CARD_COLS).astype(np.int32)
                off = MAX_CARDS * CARD_COLS * 2
                glob = np.frombuffer(enc, dtype=np.float32, count=16, offset=off).copy()
                kk = len(responses)
                acts = np.frombuffer(enc, dtype=np.int16, count=kk * ACTION_COLS,
                                     offset=off + 64).reshape(kk, ACTION_COLS).astype(np.int32)
                node.enc = (cards, glob)
                node.obs = {"encode": (cards, glob, acts), "heur": heur_raw,
                            "request": node.request or request}
            nodes.append(node); kids.append(children)
        try:
            self.last_timing = dict(total_us=r.f32(), fork_us=r.f32(), replay_us=r.f32(),
                                    observe_us=r.f32(), quiesce_us=r.f32(), eval_us=r.f32(),
                                    expansions=r.u32())
        except Exception:
            self.last_timing = None
        for node, ch in zip(nodes, kids):
            node.children = [nodes[c] if c >= 0 else None for c in ch]
            # the recorder's principal variation reads child.auto: with
            # transpositions a node can be reached by different forced runs,
            # so report the run along this parent's edge
            for c, ea in zip(node.children, node.edge_autos):
                if c is not None and not c.auto:
                    c.auto = ea
        root = nodes[root_i] if 0 <= root_i < len(nodes) else Node(0, [])
        if root.request is None:
            root.request = request
        return root, best

    def search(self, duel, request, sims=None, script_factory=None,
               vocab=None, record=False):
        from .native import _W, C_ADVANCE
        sims = self.sims if sims is None else sims
        if self.proc is None or self.proc.closed:
            self._spawn(duel)
        else:
            played = duel.responses[self._root_nresp:]
            w = _W()
            w.u32(len(played))
            for resp in played:
                w.bytes(resp)
            try:
                self.proc._call(C_ADVANCE, w.get())
            except RuntimeError:
                self.close()
                self._spawn(duel)
            self._root_nresp = len(duel.responses)
        w = _W()
        w.u16(min(sims, 65535)); w.u8(self.m); w.u8(self.cap)
        w.u64(self.rng.getrandbits(64)); w.i8(self.eval_version or 0)
        w.u8(1 if self.explore else 0); w.u8(self.mode)
        w.u8(1 if self.record_children else 0); w.u8(1 if record else 0)
        w.u16(min(self.max_depth, 65535))
        body = self._search_call(w.get())
        root, best = self._build(body, request)
        self._root = root
        if best < 0 or not root.responses:
            return None, root
        return root.responses[best], root


def make_search(priors=None, **kw):
    """GumbelSearch, or NativeSearch (the tree inside the engine child)
    with YGO_NATIVE_SEARCH=1. Measured 2026-09-05: the two are equal in
    speed (a simulation is the fork-and-replay expansion either way, ~1 ms
    quiet / 2+ ms at chain windows) and produce the same trees, so the
    Python tree stays the default; the native one is kept for the in-place
    quiescence and as the base for parallel expansions."""
    priors = priors or PlainPriors()
    want = _os.environ.get("YGO_NATIVE_SEARCH", "0") == "1"
    if want and not priors.want_expert:
        from .native import get_native_factory
        if get_native_factory() is not None:
            return NativeSearch(priors, **kw)
    return GumbelSearch(priors, **kw)


# --- agents ------------------------------------------------------------------

class GumbelAgent:
    """Search agent for arena play. kind: 'plain' | 'script' | 'net'."""

    def __init__(self, kind="plain", sims=48, cap=12, seed=None, pool=None,
                 wrapper=None, explore=False, eval_version=None, m=16,
                 max_parked=32, expert_prior=0.6):
        self.kind = kind
        self.pool = pool
        self.seed = seed
        if kind == "script":
            priors = ExpertPriors(expert_prior)
        elif kind == "net":
            priors = NetPriors(wrapper)
        elif kind == "net_heurvalue":     # net policy, heuristic leaf value
            priors = NetPriors(wrapper, policy="net", value="heur")
        elif kind == "net_depth1value":   # net value at depth 1 only
            priors = NetPriors(wrapper, policy="net", value="net1")
        elif kind == "expert_netvalue":   # script policy, net leaf value
            priors = NetPriors(wrapper, policy="expert", value="net",
                               expert_prior=expert_prior)
        else:
            priors = PlainPriors()
        self.search = make_search(priors, sims=sims, cap=cap, m=m,
                                  seed=seed, explore=explore,
                                  eval_version=eval_version,
                                  max_parked=max_parked)
        self.vocab = getattr(wrapper, "vocab", None)

    def _script_factory(self):
        if self.kind not in ("script", "expert_netvalue"):
            return None
        pool, seed = self.pool, self.seed

        def make():
            from .heuristics import GoatHeuristicAgent
            return GoatHeuristicAgent(pool, seed=seed)
        return make

    _seen_raw = None
    _seen_turn = -1
    _repeats = 0

    def act(self, duel, request):
        # anti-cycle: a deterministic searcher that activates and then
        # cancels sees the identical request again; on a repeat within the
        # same turn, search with Gumbel noise so the loop can break
        raw = getattr(duel, "_last_raw", None)
        if duel.turn != self._seen_turn:
            self._seen_turn, self._repeats = duel.turn, 0
        repeat = raw is not None and raw == self._seen_raw
        self._seen_raw = raw
        s = self.search
        old = s.explore
        if repeat:
            s.explore = True
        import time as _time
        t0 = _time.perf_counter()
        sims0 = s.stats["sims"]; rej0 = s.stats.get("rejected", 0)
        try:
            response, root = s.search(
                duel, request, script_factory=self._script_factory(),
                vocab=self.vocab)
        finally:
            s.explore = old
        # for replay recording: the analysed root and what it cost
        self.last_root = root
        self.last_response = response
        self.last_sims = s.stats["sims"] - sims0
        self.last_transpositions = int(getattr(s, "last_transpositions", 0))
        self.last_rejected = s.stats.get("rejected", 0) - rej0
        self.last_ms = (_time.perf_counter() - t0) * 1000.0
        return response

    def close(self):
        self.search.close()
