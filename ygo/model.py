"""Policy-value network: small entity transformer over card rows, with a
pointer-style policy head over candidate action rows and a value head that
predicts the residual of the game outcome over the heuristic eval.
"""
import torch
import torch.nn as nn

from .features import ACTION_CARDS, CARD_INT_COLS, MAX_CARDS


class PolicyValueNet(nn.Module):
    def __init__(self, vocab_size, dim=128, heads=4, layers=2,
                 n_zones=8, n_kinds=20, n_msgs=200, pointer=False,
                 action_tokens=False, card_unembed=False, strict_pointer=False,
                 card_text=None, card_text_residual=False):
        super().__init__()
        # card text: a FROZEN per-card text embedding (name, type, stats and
        # effect text through a sentence-embedding model), projected into the
        # model, replaces the learned per-code table, so a card outside the
        # training decks gets a meaningful vector from its description alone.
        # With card_text_residual a learned table is added on top.
        self.card_text = card_text is not None
        self.card_text_residual = card_text_residual
        if card_text is not None:
            ct = torch.as_tensor(card_text, dtype=torch.float32)
            self.register_buffer("card_text_emb", ct)
            self.card_text_proj = nn.Sequential(nn.Linear(ct.shape[1], dim), nn.GELU(), nn.Linear(dim, dim))
        # strict pointer (AlphaStar-style): the candidate's logit is a
        # kind-specific query dotted with the CONTEXTUAL token of the card the
        # action acts on (rows whose card code matches; several copies are
        # averaged), plus a per-kind bias from the state for card-free actions.
        # Nothing is learned per card code on the output side, so an unseen
        # card is scored from its stats and context like any other.
        self.strict_pointer = strict_pointer
        if strict_pointer:
            self.ptr_query = nn.Linear(dim, dim)   # from (kind + msg + state) to a query
            self.ptr_key = nn.Linear(dim, dim)
            self.ptr_bias = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(), nn.Linear(dim, 1))
        # card unembedding: a maximal-vocabulary output matrix U[kind, card]
        # (AlphaZero-style, masked to the legal candidates) dotted with the
        # state vector, added to the candidate's logit; gives every (kind,
        # card) pair its own learned direction instead of a low-rank sum
        self.card_unembed = card_unembed
        self.n_kinds = n_kinds
        if card_unembed:
            self.unembed = nn.Embedding(n_kinds * vocab_size, dim)
            nn.init.normal_(self.unembed.weight, std=0.02)
            self.unembed_state = nn.Linear(dim, dim)
        # action tokens: each candidate action is a token in the SAME
        # transformer as the cards (after the global token and the cards), so
        # it sees the board through every layer and its alternatives beside
        # it; one logit is read off each action token. Cards and the global
        # token never attend to actions, so the board representation (and the
        # value head) does not depend on which prompt is open.
        self.action_tokens = action_tokens
        # pointer head: each candidate action attends over the CONTEXTUAL card
        # tokens (the encoder output) instead of seeing only the static
        # embeddings of its cards plus one pooled state vector, so "attack the
        # weaker monster" / "reposition the exposed token" become expressible
        self.pointer = pointer
        if pointer:
            self.act_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.act_norm = nn.LayerNorm(dim)
        self.card_embed = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.zone_embed = nn.Embedding(n_zones, dim)
        self.ctrl_embed = nn.Embedding(2, dim)
        self.pos_embed = nn.Embedding(16, dim)
        self.level_embed = nn.Embedding(13, dim)
        self.atk_embed = nn.Embedding(48, dim)
        self.def_embed = nn.Embedding(48, dim)
        self.global_proj = nn.Linear(16, dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            batch_first=True, norm_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.kind_embed = nn.Embedding(n_kinds, dim)
        self.msg_embed = nn.Embedding(n_msgs, dim)
        self.extra_proj = nn.Linear(1, dim)
        self.action_mlp = nn.Sequential(
            nn.Linear(dim * (3 if pointer else 2), dim), nn.ReLU(),
            nn.Linear(dim, 1))
        if action_tokens:
            self.action_out = nn.Sequential(
                nn.LayerNorm(dim), nn.Linear(dim, dim), nn.ReLU(),
                nn.Linear(dim, 1))
        self.value_head = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1), nn.Tanh())

    def _card_vec(self, codes):
        """per-code vector: learned table, or frozen text projection (+ table)"""
        if not self.card_text:
            return self.card_embed(codes)
        v = self.card_text_proj(self.card_text_emb[codes])
        return v + self.card_embed(codes) if self.card_text_residual else v

    def _embed_cards(self, cards):
        # cards: [B, MAX_CARDS, CARD_INT_COLS] int
        e = (self._card_vec(cards[..., 0])
             + self.zone_embed(cards[..., 1])
             + self.ctrl_embed(cards[..., 2])
             + self.pos_embed(cards[..., 3])
             + self.level_embed(cards[..., 4])
             + self.atk_embed(cards[..., 5])
             + self.def_embed(cards[..., 6]))
        return e

    def forward(self, cards, glob, actions, action_mask):
        """cards [B,N,7] int; glob [B,16] float; actions [B,A,3+K] int;
        action_mask [B,A] bool (True = real candidate).
        Returns (logits [B,A] with -inf at masked, value [B])."""
        logits, value, _ = self.forward_full(cards, glob, actions,
                                             action_mask)
        return logits, value

    def forward_full(self, cards, glob, actions, action_mask):
        """As forward, plus the pooled state vector [B, dim] that the
        training-only auxiliary heads (train.py) read."""
        B = cards.shape[0]
        # padding = zone 0 (vocab 0 is a legitimate "hidden card" token)
        card_pad = cards[..., 1] == 0
        tokens = self._embed_cards(cards)
        g = self.global_proj(glob).unsqueeze(1)
        tokens = torch.cat([g, tokens], dim=1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool,
                                     device=cards.device), card_pad], dim=1)
        a_cards = self._card_vec(actions[..., 3:3 + ACTION_CARDS]).sum(-2)
        a = (self.kind_embed(actions[..., 0])
             + self.msg_embed(actions[..., 1].clamp(max=199))
             + self.extra_proj(actions[..., 2:3].float() / 10.0)
             + a_cards)
        ub = None
        if self.card_unembed:
            kind = actions[..., 0].clamp(max=self.n_kinds - 1)
            first = actions[..., 3]  # the action's first card (0 = none)
            u = self.unembed(kind * self.card_embed.num_embeddings + first)
            ub = (u * self.unembed_state(tokens[:, 0]).unsqueeze(1)).sum(-1)
        if self.strict_pointer:
            h = self.encoder(tokens, src_key_padding_mask=pad)
            state_vec = h[:, 0]
            hc = h[:, 1:]                                   # [B, N, dim] contextual card tokens
            codes = cards[..., 0]                           # [B, N]
            act_codes = actions[..., 3:3 + ACTION_CARDS]    # [B, A, K]
            # rows matching any of the action's cards (code 0 = no card)
            match = (codes.unsqueeze(1).unsqueeze(-1) == act_codes.unsqueeze(2)) & (act_codes.unsqueeze(2) > 0)
            match = match.any(-1) & ~card_pad.unsqueeze(1)  # [B, A, N]
            w = match.float()
            cnt = w.sum(-1, keepdim=True)
            pointed = torch.einsum("ban,bnd->bad", w, hc) / cnt.clamp(min=1.0)
            has_card = (cnt.squeeze(-1) > 0).float()
            kind_vec = (self.kind_embed(actions[..., 0]) + self.msg_embed(actions[..., 1].clamp(max=199))
                        + self.extra_proj(actions[..., 2:3].float() / 10.0))
            q = self.ptr_query(kind_vec + state_vec.unsqueeze(1))
            k = self.ptr_key(pointed)
            dot = (q * k).sum(-1) / (q.shape[-1] ** 0.5)
            bias = self.ptr_bias(torch.cat([kind_vec, state_vec.unsqueeze(1).expand_as(kind_vec)], -1)).squeeze(-1)
            logits = bias + has_card * dot
            if ub is not None:
                logits = logits + ub
            logits = logits.masked_fill(~action_mask, float("-inf"))
            value = self.value_head(state_vec).squeeze(-1)
            return logits, value, state_vec
        if self.action_tokens:
            A = a.shape[1]
            n_state = tokens.shape[1]
            seq = torch.cat([tokens, a], dim=1)
            pad_all = torch.cat([pad, ~action_mask], dim=1)
            # rows = queries, cols = keys; True = blocked: state rows may not
            # look at action columns, action rows see everything real
            attn = torch.zeros(n_state + A, n_state + A, dtype=torch.bool,
                               device=cards.device)
            attn[:n_state, n_state:] = True
            h_all = self.encoder(seq, mask=attn, src_key_padding_mask=pad_all)
            state_vec = h_all[:, 0]
            logits = self.action_out(h_all[:, n_state:]).squeeze(-1)
            if ub is not None:
                logits = logits + ub
            logits = logits.masked_fill(~action_mask, float("-inf"))
            value = self.value_head(state_vec).squeeze(-1)
            return logits, value, state_vec
        h = self.encoder(tokens, src_key_padding_mask=pad)
        state_vec = h[:, 0]  # global token after attention
        if self.pointer:
            att, _ = self.act_attn(self.act_norm(a), h, h,
                                   key_padding_mask=pad, need_weights=False)
            sa = torch.cat([a, att, state_vec.unsqueeze(1).expand_as(a)],
                           dim=-1)
        else:
            sa = torch.cat([a, state_vec.unsqueeze(1).expand_as(a)], dim=-1)
        logits = self.action_mlp(sa).squeeze(-1)
        if ub is not None:
            logits = logits + ub
        logits = logits.masked_fill(~action_mask, float("-inf"))
        value = self.value_head(state_vec).squeeze(-1)
        return logits, value, state_vec
