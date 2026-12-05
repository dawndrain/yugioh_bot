"""Top-1 agreement of a net's policy with human tournament moves.

Reads the shards written by dbook/reconstruct.py (one-hot policy on the
human's move over the search's candidate list) and reports, per prompt
type, how often the net's argmax is the human's move. Masked (honest)
nets get masked inputs, like at play time.

Usage: .venv/bin/python dbook/agreement.py models/v3ch.pt [more.pt ...]
       [--data data_dbook]
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from ygo.features import mask_hidden  # noqa: E402
from ygo.nnagent import NetWrapper  # noqa: E402

KIND = {11: "idle", 10: "battle", 16: "chain", 15: "select", 13: "yesno",
        12: "effect_yn", 19: "position", 26: "unselect", 20: "tribute",
        14: "option", 140: "race"}


def load(data_dir):
    keys = ["cards", "glob", "actions", "mask", "policy"]
    arrays = {k: [] for k in keys}
    for f in sorted(glob.glob(os.path.join(data_dir, "*.npz"))):
        with np.load(f) as z:
            for k in keys:
                arrays[k].append(z[k])
    return {k: np.concatenate(v) for k, v in arrays.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--data", default=os.path.join(ROOT, "data_dbook"))
    args = ap.parse_args()
    data = load(args.data)
    n = len(data["policy"])
    human = data["policy"].argmax(1)
    kinds = data["actions"][:, 0, 1]
    ncand = data["mask"].sum(1)
    print(f"{n} human decisions, mean candidates {ncand.mean():.2f}; "
          f"chance = {np.mean(1 / np.maximum(ncand, 1)):.3f}")
    for path in args.models:
        w = NetWrapper(path)
        cards = mask_hidden(data["cards"]) if w.masked else data["cards"]
        preds = []
        with torch.no_grad():
            for i in range(0, n, 512):
                sl = slice(i, i + 512)
                t = lambda a, dt: torch.as_tensor(a[sl], dtype=dt).to(w.device)
                logits, _ = w.net(t(cards, torch.long), t(data["glob"], torch.float32),
                                  t(data["actions"], torch.long),
                                  t(data["mask"], torch.bool))
                preds.append(logits.argmax(1).cpu().numpy())
        pred = np.concatenate(preds)
        hit = pred == human
        line = f"{os.path.basename(path):<24} all {hit.mean():.3f}"
        for k in sorted(set(kinds.tolist()), key=lambda k: -np.sum(kinds == k)):
            sel = kinds == k
            if sel.sum() >= 10:
                line += f"  {KIND.get(int(k), k)} {hit[sel].mean():.2f} (n={sel.sum()})"
        print(line)


if __name__ == "__main__":
    main()
