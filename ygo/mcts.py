"""Perfect-information MCTS baseline (cheat vision: sees both hands).

The engine has no snapshot API, so tree nodes don't store states — a node
is identified by its response path from the root. Live forked duels get
"parked" at leaves after expansion; a simulation descends by pure UCT
bookkeeping (no engine), grabs the nearest parked duel on its path,
advances it edge by edge (consuming it), expands one new leaf, evaluates
with the heuristic, and parks the duel there. A full replay-from-start
happens only when no parked duel exists on the path.

Values are stored from player 0's perspective in [-1, 1].
"""
import math
import random

from .duel import candidate_responses
from .state import heuristic_eval, snapshot


class Node:
    __slots__ = ("player", "responses", "children", "visits", "value_sum",
                 "terminal_value", "parked", "priors", "net_value", "key")

    def __init__(self, player, responses, terminal_value=None):
        self.player = player          # acting player (request.player)
        self.responses = responses    # candidate response bytes, by index
        self.children = [None] * len(responses) if responses else []
        self.visits = 0
        self.value_sum = 0.0
        self.terminal_value = terminal_value  # set for game-over nodes
        self.parked = None            # a live Duel whose pending request is
                                      # this node's decision, or None
        self.priors = None            # optional policy priors (PUCT mode)
        self.net_value = None         # optional net leaf value (p0 view)
        self.key = None               # state fingerprint (transpositions)

    def q(self):
        return self.value_sum / self.visits if self.visits else 0.0


def terminal_value(winner):
    if winner == 0:
        return 1.0
    if winner == 1:
        return -1.0
    return 0.0


class MCTS:
    def __init__(self, sims=64, c_uct=1.2, cap=12, rollout_len=0,
                 seed=None, max_parked=256, eval_version=None):
        self.sims = sims
        self.c_uct = c_uct
        self.cap = cap
        self.rollout_len = rollout_len
        self.rng = random.Random(seed)
        self.max_parked = max_parked
        self.eval_version = eval_version
        self._parked_order = []
        # transposition table: state fingerprint -> Node. Merges lines
        # that differ only in ordering of commuting actions (playing
        # Upstart Goblin then Pot of Greed vs the reverse), so their
        # statistics accumulate in one node instead of two subtrees.
        self.table = {}
        self.transpositions = 0

    # -- tree building ----------------------------------------------------

    def _make_node(self, duel, request):
        if request is None:
            return Node(0, [], terminal_value=terminal_value(duel.winner))
        responses = candidate_responses(request, self.rng, self.cap)
        return Node(request.player, responses)

    def _evaluate(self, duel):
        if duel.winner is not None:
            return terminal_value(duel.winner)
        score = heuristic_eval(snapshot(duel), 0, version=self.eval_version)
        return math.tanh(score)

    def _park(self, node, duel):
        node.parked = duel
        self._parked_order.append(node)
        while len(self._parked_order) > self.max_parked:
            old = self._parked_order.pop(0)
            if old.parked is not None:
                old.parked.close()
                old.parked = None

    def _take_parked(self, node):
        duel = node.parked
        node.parked = None
        # transposition merges can park an engine whose hidden RNG stream
        # differs from the recorded line; only trust a parked duel whose
        # full fingerprint still matches this node
        try:
            if node.key is not None and duel.state_key() != node.key:
                duel.close()
                return None
        except Exception:
            duel.close()
            return None
        return duel

    # -- one simulation ---------------------------------------------------

    def _select_child(self, node):
        sign = 1.0 if node.player == 0 else -1.0
        if node.priors is not None:  # PUCT (AlphaZero-style)
            sqrt_n = math.sqrt(node.visits + 1)
            best_i, best_u = 0, -1e18
            for i, child in enumerate(node.children):
                q = sign * child.q() if child is not None else 0.0
                n_i = child.visits if child is not None else 0
                u = q + self.c_uct * node.priors[i] * sqrt_n / (1 + n_i)
                if u > best_u:
                    best_i, best_u = i, u
            return best_i
        log_n = math.log(node.visits + 1)
        best_i, best_u = 0, -1e18
        for i, child in enumerate(node.children):
            if child is None:
                u = 1e9 + self.rng.random()  # expand unvisited first
            else:
                u = (sign * child.q()
                     + self.c_uct * math.sqrt(log_n / (child.visits + 1)))
            if u > best_u:
                best_i, best_u = i, u
        return best_i

    def _simulate(self, root, root_duel_fork):
        # 1. selection: walk stored stats only
        path = [root]
        edges = []
        node = root
        path_ids = {id(root)}
        while node.terminal_value is None:
            i = self._select_child(node)
            edges.append(i)
            child = node.children[i]
            if child is None:
                break
            if id(child) in path_ids:
                # transposition edge back into our own path (a do-undo
                # cycle): score with the node's running estimate, don't
                # descend forever
                value = child.q()
                for n in path:
                    n.visits += 1
                    n.value_sum += value
                return value
            path.append(child)
            path_ids.add(id(child))
            node = child
        leaf_parent = path[-1]

        if leaf_parent.terminal_value is not None:
            value = leaf_parent.terminal_value
        else:
            # 2. find nearest parked duel at or before leaf_parent
            start, duel = None, None
            for depth in range(len(path) - 1, -1, -1):
                if path[depth].parked is not None:
                    duel = self._take_parked(path[depth])
                    if duel is not None:
                        start = depth
                        break
            if duel is None:
                start = 0
                duel = root_duel_fork()
            # 3. advance the duel along remaining edges (incl. the new one)
            ok = True
            for depth in range(start, len(edges)):
                node_here = path[depth]
                try:
                    duel.respond(node_here.responses[edges[depth]])
                    request = duel.next_request()
                    if depth + 1 < len(path):
                        # interior edge: child exists. Transposed merges
                        # can hide divergent engine RNG state (same board,
                        # different shuffle stream), so verify we actually
                        # arrived where the tree says; if not, score this
                        # line as a rollout and stop.
                        nxt = path[depth + 1]
                        if nxt.key is not None and \
                                duel.state_key() != nxt.key:
                            value = self._evaluate(duel)
                            duel.close()
                            for n in path[:depth + 2]:
                                n.visits += 1
                                n.value_sum += value
                            return value
                        continue
                    child = self._make_node(duel, request)
                    if child.terminal_value is None:
                        key = duel.state_key()
                        path_keys = {n.key for n in path
                                     if n.key is not None}
                        if key in path_keys:
                            # no-progress move (state identical to an
                            # ancestor): worth strictly less than the
                            # status quo for whoever played it, so wasted
                            # moves never look attractive
                            penalty = 0.05 if node_here.player == 0 \
                                else -0.05
                            child = Node(node_here.player, [],
                                         terminal_value=self._evaluate(
                                             duel) - penalty)
                        elif key in self.table:
                            child = self.table[key]
                            self.transpositions += 1
                        else:
                            child.key = key
                            self.table[key] = child
                except Exception:
                    if depth + 1 < len(path):
                        # a diverged line the fingerprint checks didn't
                        # catch: drop the sim rather than crash the game
                        duel.close()
                        return 0.0
                    # rejected/unparseable at the frontier: score the edge
                    # as a loss for whoever chose it
                    child = Node(0, [], terminal_value=(
                        -1.0 if node_here.player == 0 else 1.0))
                    ok = False
                node_here.children[edges[depth]] = child
                path.append(child)
            value = child.terminal_value
            if value is None:
                value = (child.net_value if child.net_value is not None
                         else self._evaluate(duel))
            if ok and child.terminal_value is None and child.parked is None:
                self._park(child, duel)
            else:
                duel.close()

        # 4. backprop
        for node in path:
            node.visits += 1
            node.value_sum += value
        return value

    # -- public -----------------------------------------------------------

    def search(self, duel, request, root=None):
        if root is None:
            root = self._make_node(duel, request)
        if root.key is None and root.terminal_value is None:
            try:
                root.key = duel.state_key()
                self.table[root.key] = root
            except Exception:
                pass
        if len(root.responses) == 1:
            return root.responses[0], root
        root_fork = duel.fork
        for _ in range(self.sims):
            self._simulate(root, root_fork)
        # cleanup parked duels (tree stats stay reusable, live engines not)
        for node in self._parked_order:
            if node.parked is not None:
                node.parked.close()
                node.parked = None
        self._parked_order.clear()
        # random tie-break: index order lists summon/set before activate,
        # so lowest-index ties systematically bias against effects
        best = max(range(len(root.responses)),
                   key=lambda i: ((root.children[i].visits
                                   if root.children[i] else -1),
                                  self.rng.random()))
        return root.responses[best], root


class ScriptMCTS(MCTS):
    """Expert-iteration search: PUCT with priors from the scripted goat
    agent (its chosen move gets most of the prior mass and is guaranteed
    to be a candidate), heuristic leaf evals. Search amplifies the script
    policy the way AlphaGo's tree amplified its SL policy."""

    def __init__(self, script_agent, sims=48, c_uct=1.5, cap=10,
                 expert_prior=0.6, **kw):
        super().__init__(sims=sims, c_uct=c_uct, cap=cap, **kw)
        self.script = script_agent
        self.expert_prior = expert_prior

    def _make_node(self, duel, request):
        node = super()._make_node(duel, request)
        if request is None or len(node.responses) <= 1:
            return node
        try:
            expert = self.script.act(duel, request)
        except Exception:
            return node
        if expert not in node.responses:
            node.responses.append(expert)
            node.children.append(None)
        n = len(node.responses)
        rest = (1.0 - self.expert_prior) / max(n - 1, 1)
        node.priors = [self.expert_prior if r == expert else rest
                       for r in node.responses]
        return node


class TreeReuseMixin:
    """Carries the search tree across consecutive decisions of one game:
    walk the old tree along the actual responses played since our last
    search; if every step matches a known edge, the reached subtree (with
    its statistics and priors) becomes the new root."""

    _tree = None
    _resp_len = 0

    def _find_root(self, duel):
        node = self._tree
        if node is None:
            return None
        for resp in duel.responses[self._resp_len:]:
            if node is None or node.terminal_value is not None:
                return None
            try:
                i = node.responses.index(resp)
            except ValueError:
                return None
            node = node.children[i]
        return node

    def act(self, duel, request):
        root = self._find_root(duel)
        if root is not None and (root.terminal_value is not None
                                 or not root.responses):
            root = None  # dummy/terminal node can't act as a root
        if root is not None and root.key is not None:
            # the walked-to node may describe a transposed line whose
            # hidden RNG stream diverged from the real game: verify
            try:
                if duel.state_key() != root.key:
                    root = None
            except Exception:
                root = None
        response, root = self.mcts.search(duel, request, root=root)
        self._tree = root
        self._resp_len = len(duel.responses)
        return response


class MCTSAgent(TreeReuseMixin):
    def __init__(self, sims=64, cap=12, seed=None, c_uct=1.2,
                 eval_version=None):
        self.mcts = MCTS(sims=sims, cap=cap, seed=seed, c_uct=c_uct,
                         eval_version=eval_version)


class ScriptMCTSAgent(TreeReuseMixin):
    def __init__(self, pool, sims=48, cap=10, seed=None, c_uct=1.5,
                 expert_prior=0.6):
        from .heuristics import GoatHeuristicAgent
        script = GoatHeuristicAgent(pool, seed=seed)
        self.mcts = ScriptMCTS(script, sims=sims, cap=cap, seed=seed,
                               c_uct=c_uct, expert_prior=expert_prior)
