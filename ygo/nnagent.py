"""Agents that use the trained policy-value net: raw policy argmax, and
PUCT MCTS with net priors + net value at leaves."""
import math
import random

import numpy as np
import torch

from .duel import candidate_responses
from .features import (MAX_ACTIONS, Vocab, encode_actions, encode_state,
                       mask_hidden)
from .goat import GoatPool
from .mcts import MCTS, Node, TreeReuseMixin, terminal_value
from .model import PolicyValueNet
from .ocgcore import CardDatabase
from .state import heuristic_eval, snapshot


class NetWrapper:
    def __init__(self, path, device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available()
                                 else "cpu")
        ckpt = torch.load(path, map_location="cpu")
        self.vocab = Vocab(GoatPool(CardDatabase()))
        assert ckpt["vocab_size"] == len(self.vocab)
        self.net = PolicyValueNet(ckpt["vocab_size"], dim=ckpt["dim"],
                                  layers=ckpt["layers"], pointer=ckpt.get("pointer", False),
                         action_tokens=ckpt.get("action_tokens", False),
                         card_unembed=ckpt.get("card_unembed", False),
                         strict_pointer=ckpt.get("strict_pointer", False),
                         card_text=(ckpt["model"]["card_text_emb"] if "card_text_emb" in ckpt["model"] else None),
                         card_text_residual=ckpt.get("card_text_residual", False)).to(self.device)
        self.net.load_state_dict(ckpt["model"])
        self.net.eval()
        self.masked = ckpt.get("masked", False)

    @torch.no_grad()
    def evaluate(self, duel, request, responses):
        """Returns (priors over responses, value in [-1,1] for the acting
        player). Value = heuristic + 2 * predicted residual, clamped."""
        cards, glob = encode_state(duel, self.vocab, request.player)
        if self.masked:
            cards = mask_hidden(cards)
        acts = encode_actions(request, responses, self.vocab)
        a = min(len(responses), MAX_ACTIONS)
        actions = np.zeros((MAX_ACTIONS, acts.shape[1]), dtype=np.int32)
        actions[:a] = acts[:a]
        mask = np.zeros(MAX_ACTIONS, dtype=bool)
        mask[:a] = True
        t = lambda x: torch.from_numpy(np.asarray(x)[None]).to(self.device)
        logits, res = self.net(t(cards).long(), t(glob), t(actions).long(),
                               t(mask))
        probs = torch.softmax(logits[0, :a], dim=-1).cpu().numpy()
        heur = math.tanh(heuristic_eval(snapshot(duel), request.player))
        value = max(-1.0, min(1.0, heur + 2.0 * float(res[0])))
        return probs, value


class NNPolicyAgent:
    """Raw policy: argmax of the net over candidates (no search)."""

    def __init__(self, model_path, seed=None, cap=12, temperature=0.0):
        self.wrapper = (model_path if isinstance(model_path, NetWrapper)
                        else NetWrapper(model_path))
        self.rng = random.Random(seed)
        self.cap = cap
        self.temperature = temperature

    _seen_raw = None

    def act(self, duel, request):
        responses = candidate_responses(request, self.rng, self.cap)
        if len(responses) == 1:
            return responses[0]
        probs, _ = self.wrapper.evaluate(duel, request, responses)
        # anti-cycle: if this exact request already appeared (e.g. we
        # activated and then canceled), sample instead of argmax so a
        # deterministic loop cannot form
        raw = getattr(duel, "_last_raw", None)
        repeat = raw is not None and raw == self._seen_raw
        self._seen_raw = raw
        if self.temperature > 0 or repeat:
            temp = self.temperature or 1.0
            p = probs ** (1 / temp)
            p /= p.sum()
            return responses[self.rng.choices(range(len(responses)),
                                              weights=list(p))[0]]
        return responses[int(probs.argmax())]


class NeuralMCTS(MCTS):
    """PUCT with net priors and net leaf values."""

    def __init__(self, wrapper, sims=48, c_uct=1.5, cap=12, seed=None,
                 **kw):
        super().__init__(sims=sims, c_uct=c_uct, cap=cap, seed=seed, **kw)
        self.wrapper = wrapper

    def _make_node(self, duel, request):
        if request is None:
            return Node(0, [], terminal_value=terminal_value(duel.winner))
        responses = candidate_responses(request, self.rng, self.cap)
        node = Node(request.player, responses)
        if len(responses) > 1:
            priors, value = self.wrapper.evaluate(duel, request, responses)
            node.priors = priors.tolist()
            node.net_value = value if request.player == 0 else -value
        return node


class NNMCTSAgent(TreeReuseMixin):
    def __init__(self, model_path, sims=48, cap=10, seed=None, c_uct=1.5):
        wrapper = (model_path if isinstance(model_path, NetWrapper)
                   else NetWrapper(model_path))
        self.mcts = NeuralMCTS(wrapper, sims=sims, cap=cap, seed=seed,
                               c_uct=c_uct)
