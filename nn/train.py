"""Train the policy-value net on self-play / clone shards.

Ported from tactics_arena's train_conv.py where it applies:
- --data takes several dirs (a replay window: the clone corpus plus the
  last few generations), so one generation is a nudge on a large stable
  dataset rather than a fit to a small self-correlated batch. That
  difference was a 400-Elo swing in tactics_arena.
- --pol-sharpen a: policy targets raised to a power and renormalized.
  Search targets are flat at 48 sims; sharpening keeps the net opinionated.
- --q-mix q: value target = (1-q)*outcome + q*root_q (the search's own root
  value; a much lower-variance target in a luck-heavy game).
- --value-weight: default 4, because policy cross-entropy dwarfs the
  residual MSE through the shared trunk at 1:1 and starves the value head.
- Training-only aux heads (--aux-weight): win/draw/loss 3-way and the final
  LP margin. Dense extra supervision from the same games; never exported,
  the agent code does not change.
- Policy loss is normalized by the number of rows that carry a policy
  target (playout-cap rows carry only a value target).

Legacy shards (no root_q / wdl / margin / has_policy) load with defaults:
root_q = z, has_policy = True, aux targets masked out.

Usage: .venv/bin/python nn/train.py --data data_clone3,data_gen0 --epochs 4 \
    --init models/v3ch.pt --lr 1e-4 --mask --out models/gen0.pt
"""
import argparse
import glob
import os
import sys
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from ygo.features import Vocab  # noqa: E402
from ygo.goat import GoatPool  # noqa: E402
from ygo.model import PolicyValueNet  # noqa: E402
from ygo.ocgcore import CardDatabase  # noqa: E402


def list_shards(dirs):
    files = []
    for d in dirs:
        pat = d if d.endswith(".npz") else os.path.join(d, "*.npz")
        found = sorted(glob.glob(pat))
        if not found:  # a silently missing corpus cost a week of RL in r1
            raise SystemExit(f"no shards match {pat}")
        files += found
    if not files:
        raise SystemExit(f"no shards under {dirs}")
    return files


def load_shards(dirs, files=None):
    """Concatenate the shards under `dirs` (or exactly `files`) into arrays."""
    arrays = {}
    if files is None:
        files = list_shards(dirs)
    n_legacy = 0
    for f in files:
        with np.load(f) as z:
            n = len(z["z"])
            keys = set(z.files)
            legacy = "root_q" not in keys
            n_legacy += n if legacy else 0
            for k in z.files:
                a = z[k]
                if a.dtype == np.int32:
                    a = a.astype(np.int16)
                arrays.setdefault(k, []).append(a)
            if legacy:
                arrays.setdefault("root_q", []).append(z["z"])
                arrays.setdefault("has_policy", []).append(
                    np.ones(n, dtype=bool))
                arrays.setdefault("wdl", []).append(np.zeros(n, np.int8))
                arrays.setdefault("margin", []).append(
                    np.zeros(n, np.float32))
                arrays.setdefault("has_aux", []).append(
                    np.zeros(n, dtype=bool))
            else:
                arrays.setdefault("has_aux", []).append(
                    np.ones(n, dtype=bool))
    for k in ("player", "turn", "child", "game_seed", "nresp", "relabeled"):
        if k in arrays and len(arrays[k]) != len(files):
            del arrays[k]
    data = {k: np.concatenate(v) for k, v in arrays.items()}
    return data, files, n_legacy


def prepare_arrays(data, args):
    """Apply the training-time transforms to a loaded shard set (in place)."""
    if args.mask:
        from ygo.features import mask_hidden
        data["cards"] = mask_hidden(data["cards"])
    target = (1 - args.q_mix) * data["z"] + args.q_mix * data["root_q"]
    data["vt"] = np.clip(target - data["heuristic"], -2, 2) / 2
    if args.pol_sharpen != 1.0:
        p = data["policy"] ** args.pol_sharpen
        data["policy"] = (p / np.maximum(p.sum(-1, keepdims=True),
                                         1e-9)).astype(np.float32)
    data["cards_v"] = np.ascontiguousarray(data["cards"][..., 0].astype(np.int16))
    data["cards_r"] = np.ascontiguousarray(data["cards"][..., 1:].astype(np.uint8))
    del data["cards"]
    return data


TENSOR_KEYS = ["cards_v", "cards_r", "glob", "actions", "mask", "policy",
               "has_policy", "vt", "wdl", "margin", "has_aux", "heuristic", "z"]


def to_tensors(data, pin):
    out = {}
    for k in TENSOR_KEYS:
        a = data[k]
        if a.dtype == np.int32:
            a = a.astype(np.int16)
        t = torch.from_numpy(np.ascontiguousarray(a))
        out[k] = t.pin_memory() if pin else t
    return out


class AuxHeads(nn.Module):
    """Training-only heads on the pooled state vector."""

    def __init__(self, dim):
        super().__init__()
        self.wdl = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(),
                                 nn.Linear(dim, 3))
        self.margin = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(),
                                    nn.Linear(dim, 1), nn.Tanh())

    def forward(self, state_vec):
        return self.wdl(state_vec), self.margin(state_vec).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data",
                    help="comma-separated shard dirs (or .npz globs)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--pointer", action="store_true",
                    help="policy head attends over the contextual card tokens")
    ap.add_argument("--action-tokens", action="store_true",
                    help="candidate actions are tokens in the same transformer")
    ap.add_argument("--card-text", default=None,
                    help=".npy [vocab_size, d] frozen text embedding per card; replaces the learned card table")
    ap.add_argument("--card-text-residual", action="store_true",
                    help="with --card-text: also add the learned per-card table")
    ap.add_argument("--strict-pointer", action="store_true",
                    help="AlphaStar-style pointer head: kind query dotted with the acted-on card's contextual token")
    ap.add_argument("--card-unembed", action="store_true",
                    help="add a (kind x card) unembedding term to each logit")
    ap.add_argument("--stream", type=int, default=0,
                    help="stream training data: load this many shard files at a time "
                         "(every 20th file is held out for validation); 0 = whole corpus in memory")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="keep an exponential moving average of the weights (decay per step, e.g. 0.999); "
                         "validation and the saved model use the average (the raw weights are saved as model_raw)")
    ap.add_argument("--warmup-const", action="store_true",
                    help="linear warmup over the first 2%% of steps (at most 2000), then constant --lr")
    ap.add_argument("--warmup-cosine", action="store_true",
                    help="linear warmup over the first 2%% of steps, then cosine decay to 5%% of --lr")
    ap.add_argument("--log-every", type=int, default=0,
                    help="every N training steps append the windowed train "
                         "policy loss and a fixed-subset val loss to "
                         "<out>.curve.jsonl (0 = off)")
    ap.add_argument("--value-weight", type=float, default=4.0)
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--pol-sharpen", type=float, default=1.0)
    ap.add_argument("--pol-smooth", type=float, default=0.0,
                    help="label smoothing over LEGAL candidates: target = "
                         "(1-eps)*pi + eps/n_legal, so no legal move's prior "
                         "can collapse to zero (the non-root Gumbel selection "
                         "never visits a ~0-prior move, and unvisited moves "
                         "get a 0 target: a self-sealing blind spot)")
    ap.add_argument("--q-mix", type=float, default=0.5)
    ap.add_argument("--out", default="models/v0.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--mask", action="store_true",
                    help="hide opponent hand/facedowns (honest student)")
    ap.add_argument("--init", default=None,
                    help="checkpoint to warm-start from (fine-tuning)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available()
                             else "cpu")
    torch.manual_seed(args.seed)
    stream = args.stream > 0
    if stream:
        # streaming: every 20th shard file is held out for validation and kept
        # in memory; training walks the rest in shuffled chunks of --stream
        # files, so memory scales with the chunk, not the corpus
        all_files = list_shards(args.data.split(","))
        val_files = all_files[::20][:200]
        train_files = [f for f in all_files if f not in set(val_files)]
        n_rows = {}
        for f in all_files:
            with np.load(f) as z:
                n_rows[f] = len(z["z"])
        n_train = sum(n_rows[f] for f in train_files)
        data, _, n_legacy = load_shards(None, files=val_files)
        data = prepare_arrays(data, args)
        n = n_train
        print(f"streaming {n_train} training rows from {len(train_files)} shards in chunks of "
              f"{args.stream} files; validation {len(data['z'])} rows from {len(val_files)} shards; "
              f"device={device}; masked={args.mask}; q_mix={args.q_mix} sharpen={args.pol_sharpen} "
              f"smooth={args.pol_smooth}", flush=True)
    else:
        data, files, n_legacy = load_shards(args.data.split(","))
        n = len(data["z"])
        n_pol_rows = int(data["has_policy"].sum()); n_aux_rows = int(data["has_aux"].sum())
        data = prepare_arrays(data, args)
        print(f"{n} samples from {len(files)} shards ({n_legacy} legacy rows); "
              f"policy rows {n_pol_rows}, aux rows {n_aux_rows}; device={device}; "
              f"masked={args.mask}; q_mix={args.q_mix} sharpen={args.pol_sharpen} smooth={args.pol_smooth}")

    vocab = Vocab(GoatPool(CardDatabase()))
    card_text = np.load(args.card_text) if args.card_text else None
    net = PolicyValueNet(len(vocab), dim=args.dim,
                         layers=args.layers, pointer=args.pointer,
                         action_tokens=args.action_tokens,
                         card_unembed=args.card_unembed,
                         strict_pointer=args.strict_pointer,
                         card_text=card_text, card_text_residual=args.card_text_residual).to(device)
    if card_text is not None:
        print(f"card text embeddings {tuple(card_text.shape)} from {args.card_text}"
              + (" + learned residual table" if args.card_text_residual else " (no learned per-card table)"))
    aux = AuxHeads(args.dim).to(device)
    if args.init:
        ckpt = torch.load(args.init, map_location=device)
        # partial warm start: keep every weight whose name and shape still
        # match (trunk, embeddings, value head), so a head change (--pointer,
        # --action-tokens) or a resized net does not throw the run back to
        # scratch; the new parameters start fresh
        own = net.state_dict()
        keep = {k: v for k, v in ckpt["model"].items()
                if k in own and own[k].shape == v.shape}
        missing = [k for k in own if k not in keep]
        dropped = [k for k in ckpt["model"] if k not in keep]
        net.load_state_dict(keep, strict=False)
        if "aux" in ckpt:
            try:
                aux.load_state_dict(ckpt["aux"])
            except RuntimeError:
                print("aux heads re-initialised (shape change)")
        print(f"warm-started from {args.init}: {len(keep)} tensors kept, "
              f"{len(missing)} new, {len(dropped)} dropped"
              + (f"; new: {missing[:6]}" if missing else ""))
    params = list(net.parameters()) + list(aux.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)

    if stream:
        val_idx = np.arange(len(data["z"]))
        train_idx = np.arange(n)   # only its length matters (schedules)
    else:
        idx = np.random.default_rng(0).permutation(n)
        n_val = max(min(n // 10, 5000), 1)
        val_idx, train_idx = idx[:n_val], idx[n_val:]
    ema = None
    if args.ema > 0:
        import copy
        ema = copy.deepcopy(net).eval()
        for p_ in ema.parameters():
            p_.requires_grad_(False)

    def ema_update():
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(args.ema).add_(pn.detach(), alpha=1.0 - args.ema)
            for be, bn in zip(ema.buffers(), net.buffers()):
                be.copy_(bn)

    def swap_ema():
        """swap the raw and averaged weights in place (call twice to restore)"""
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                tmp = pn.data.clone(); pn.data.copy_(pe.data); pe.data.copy_(tmp)
    sched = None
    if args.warmup_const:
        total = max(1, args.epochs * ((len(train_idx) + args.batch - 1) // args.batch))
        warm = max(1, min(2000, int(0.02 * total)))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda st: min(1.0, (st + 1) / warm))
    elif args.warmup_cosine:
        import math
        total = max(1, args.epochs * ((len(train_idx) + args.batch - 1) // args.batch))
        warm = max(1, int(0.02 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda st: (st + 1) / warm if st < warm else
            0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total - warm))))

    # Keep the whole dataset on the training device and gather batches
    # there: building batches on the host (numpy fancy indexing + ten
    # tensor conversions per step) cost ~45 ms/step and left the GPU idle;
    # 2.4M rows of int16 cards is ~5.5 GB, which fits a 16 GB card. Falls
    # back to host tensors if the device runs out of memory.
    keys = ["glob", "actions", "mask", "policy", "has_policy",
            "vt", "wdl", "margin", "has_aux", "heuristic", "z"]
    # cards are stored compactly: the vocab column as int16, the six small
    # columns (zone, controller, position, level, atk/def buckets, all
    # < 256) as uint8. That is 8 bytes per card row instead of 14, so a
    # 2.4M-row window is ~3 GB and fits an 8 GB card.
    keys = TENSOR_KEYS
    tensors = {}
    tdev = device if device != "mps" else "cpu"  # mps int16 gather is slow
    if tdev == "cuda":
        nbytes = sum(int(data[k].nbytes) // (2 if data[k].dtype == np.int32
                                              else 1) for k in keys)
        free, total = torch.cuda.mem_get_info()
        if nbytes > 0.4 * free:  # leave room for activations
            print(f"dataset {nbytes/2**30:.1f} GB vs {free/2**30:.1f} GB free"
                  f" on cuda: keeping it on the host", flush=True)
            tdev = "cpu"
    try:
        for k in keys:
            a = data[k]
            if a.dtype == np.int32:
                a = a.astype(np.int16)
            tensors[k] = torch.from_numpy(np.ascontiguousarray(a)).to(tdev)
    except RuntimeError as e:  # out of memory: stay on the host
        print(f"dataset on {tdev} failed ({str(e)[:60]}); using host tensors")
        tdev = "cpu"
        tensors = {k: torch.from_numpy(np.ascontiguousarray(
            data[k].astype(np.int16) if data[k].dtype == np.int32
            else data[k])) for k in keys}
    if tdev == "cpu" and device == "cuda":
        tensors = {k: v.pin_memory() for k, v in tensors.items()}
    print(f"dataset tensors on {tdev}", flush=True)

    def batches(indices, shuffle, src=None):
        src = tensors if src is None else src
        order = (np.random.permutation(indices) if shuffle else indices)
        for i in range(0, len(order), args.batch):
            b = torch.from_numpy(order[i:i + args.batch]).to(
                src["cards_v"].device)
            cards = torch.cat([src["cards_v"][b].long().unsqueeze(-1),
                               src["cards_r"][b].long()], dim=-1)
            yield {
                "cards": cards,
                "glob": src["glob"][b],
                "actions": src["actions"][b].long(),
                "mask": src["mask"][b],
                "policy": src["policy"][b],
                "has_policy": src["has_policy"][b],
                "vt": src["vt"][b],
                "wdl": src["wdl"][b].long(),
                "margin": src["margin"][b],
                "has_aux": src["has_aux"][b],
                "heur": src["heuristic"][b],
                "z": src["z"][b],
            }

    curve = dict(step=0, epoch=0, win_p=0.0, win_n=0.0, t0=time.time())
    def stream_batches():
        """one pass over the training shards, a chunk of files at a time"""
        files = list(train_files)
        np.random.shuffle(files)
        for i in range(0, len(files), args.stream):
            chunk, _, _ = load_shards(None, files=files[i:i + args.stream])
            chunk = prepare_arrays(chunk, args)
            ct = to_tensors(chunk, pin=(device == "cuda"))
            del chunk
            yield from batches(np.arange(len(ct["z"])), shuffle=True, src=ct)
            del ct

    val_sub = val_idx[:min(len(val_idx), 20000)]
    curve_path = args.out + ".curve.jsonl"

    def run(indices, train):
        net.train(train)
        aux.train(train)
        tot = dict(p=0.0, v=0.0, a=0.0, acc=0.0, vo=0.0)
        n_pol, count = 0, 0
        source = stream_batches() if (stream and train) else batches(indices, shuffle=train)
        for batch in source:
            if str(batch["cards"].device) != device:
                batch = {k: v.to(device, non_blocking=True)
                         for k, v in batch.items()}
            logits, value, sv = net.forward_full(
                batch["cards"], batch["glob"], batch["actions"],
                batch["mask"])
            logp = torch.log_softmax(logits, dim=-1)
            logp = torch.where(batch["mask"], logp, torch.zeros_like(logp))
            hp = batch["has_policy"].float()
            n_p = hp.sum().clamp(min=1.0)
            pt = batch["policy"]
            if args.pol_smooth > 0:
                legal = batch["mask"].float()
                pt = (1.0 - args.pol_smooth) * pt + args.pol_smooth * legal / legal.sum(-1, keepdim=True).clamp(min=1.0)
            p_loss = (-(pt * logp).sum(-1) * hp).sum() / n_p
            v_loss = F.mse_loss(value, batch["vt"])
            wdl_logits, margin = aux(sv)
            ha = batch["has_aux"].float()
            n_a = ha.sum().clamp(min=1.0)
            a_loss = ((F.cross_entropy(wdl_logits, batch["wdl"],
                                       reduction="none") * ha).sum() / n_a
                      + ((margin - batch["margin"]) ** 2 * ha).sum() / n_a)
            loss = (p_loss + args.value_weight * v_loss
                    + args.aux_weight * a_loss)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
                if sched is not None:
                    sched.step()
                if ema is not None:
                    ema_update()
                if args.log_every:
                    curve["step"] += 1
                    curve["win_p"] += p_loss.item() * float(n_p)
                    curve["win_n"] += float(n_p)
                    if curve["step"] % args.log_every == 0:
                        vp_, vv_, va_, vacc_, vvo_ = run(val_sub, False)
                        net.train(True); aux.train(True)
                        with open(curve_path, "a") as cf:
                            cf.write(json.dumps(dict(
                                step=curve["step"], epoch=curve["epoch"],
                                train_p=curve["win_p"] / max(curve["win_n"], 1.0),
                                val_p=vp_, val_acc=vacc_, val_v_outcome=vvo_,
                                secs=round(time.time() - curve["t0"]))) + "\n")
                        curve["win_p"] = curve["win_n"] = 0.0
            bsz = len(batch["policy"])
            with torch.no_grad():
                pred = logits.argmax(-1)
                tgt = batch["policy"].argmax(-1)
                tot["acc"] += ((pred == tgt).float() * hp).sum().item()
                # value error in OUTCOME units (heuristic + 2*residual vs
                # the game result), comparable across projects; the raw
                # v-loss is in halved-residual units against a mostly-
                # heuristic target and reads ~10x smaller than it is
                vout = (batch["heur"] + 2.0 * value).clamp(-1, 1)
                tot["vo"] += ((vout - batch["z"]) ** 2).sum().item()
            tot["p"] += p_loss.item() * float(n_p)
            n_pol += float(n_p)
            tot["v"] += v_loss.item() * bsz
            tot["a"] += a_loss.item() * bsz
            count += bsz
        n_pol = max(n_pol, 1)
        return (tot["p"] / n_pol, tot["v"] / count, tot["a"] / count,
                tot["acc"] / n_pol, tot["vo"] / count)

    history = []

    def to_host():
        # out of memory on the device mid-training: move the dataset to
        # pinned host memory and continue (8 GB cards)
        nonlocal tdev
        for k in list(tensors):
            tensors[k] = tensors[k].to("cpu").pin_memory()
        tdev = "cpu"
        torch.cuda.empty_cache()
        print("device OOM during training: dataset moved to the host",
              flush=True)

    def run_safe(indices, train):
        try:
            return run(indices, train)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or tdev == "cpu":
                raise
            to_host()
            return run(indices, train)

    for epoch in range(args.epochs):
        curve["epoch"] = epoch
        t0 = time.time()
        tp, tv, ta, tacc, tvo = run_safe(train_idx, True)
        if ema is not None:
            swap_ema()
        vp, vv, va, vacc, vvo = run_safe(val_idx, False)
        if ema is not None:
            swap_ema()
        history.append(dict(epoch=epoch, train_p=tp, train_v=tv,
                            train_aux=ta, train_acc=tacc, val_p=vp,
                            val_v=vv, val_aux=va, val_acc=vacc,
                            val_v_outcome=vvo, secs=round(time.time() - t0)))
        print(f"epoch {epoch}: train p={tp:.3f} v={tv:.4f} aux={ta:.3f} "
              f"acc={tacc:.3f} | val p={vp:.3f} v={vv:.4f} aux={va:.3f} "
              f"acc={vacc:.3f} v_outcome={vvo:.3f} [{time.time()-t0:.0f}s]",
              flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model_sd = net.state_dict()
    raw_sd = None
    if ema is not None:
        raw_sd = {k: v.clone() for k, v in model_sd.items()}
        model_sd = ema.state_dict()
    torch.save({"model": model_sd, "model_raw": raw_sd, "aux": aux.state_dict(),
                "dim": args.dim, "layers": args.layers, "pointer": args.pointer,
                "action_tokens": args.action_tokens,
                "card_unembed": args.card_unembed,
                "strict_pointer": args.strict_pointer,
                "card_text": args.card_text, "card_text_residual": args.card_text_residual,
                "vocab_size": len(vocab), "masked": args.mask,
                "train_args": vars(args), "history": history,
                "n_samples": int(n), "n_policy_rows":
                int(data["has_policy"].sum()),
                "val": {"p": vp, "v": vv, "aux": va, "acc": vacc,
                        "v_outcome": vvo}},
               args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
