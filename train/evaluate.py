#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Evaluate a checkpoint on the validation set.

1. top-1 / top-3 move matching per mover-rating bucket (100 Elo)
2. rating-conditioning check:
   a) accuracy matrix: true rating bucket x rating fed to the model
      (should peak on/near the diagonal)
   b) same positions at 600 vs 1500: how often the top move differs,
      mean total-variation distance between the two move distributions
Prints a summary table and writes JSON next to it.

  python train/evaluate.py --ckpt /workspace/checkpoints/best.pt --val /workspace/data/val \
      --out /workspace/results/eval.json
Note: accuracies are computed over the full 4168-move output without
legal-move masking (the model puts ~all mass on legal moves anyway).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import iterate_eval, load_manifest, split_rows  # noqa: E402
from model import HumanNet, decode_batch  # noqa: E402


def load_model(path, device):
    ck = torch.load(path, map_location=device)
    m = HumanNet(**ck["config"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="max val positions for part 1")
    ap.add_argument("--cond-positions", type=int, default=300_000)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(args.ckpt, dev)
    paths = [p for p, _ in load_manifest(args.val)[0]]
    ac = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    lo, hi, w = 400, 1700, 100
    nb = (hi - lo) // w
    cnt = torch.zeros(nb, device=dev); t1 = torch.zeros(nb, device=dev); t3 = torch.zeros(nb, device=dev)
    for rows in iterate_eval(paths, 8192, dev, args.limit):
        d = split_rows(rows)
        planes = decode_batch(d["board"], d["flags"], d["ep"])
        with torch.autocast(**ac):
            pol, _ = model(planes, torch.stack([d["elo"], d["opp_elo"]], 1))
        top = pol.float().topk(3, 1).indices
        hit1 = top[:, 0] == d["move"]
        hit3 = (top == d["move"][:, None]).any(1)
        b = ((d["elo"].long() - lo) // w).clamp(0, nb - 1)
        cnt.index_add_(0, b, torch.ones_like(b, dtype=torch.float))
        t1.index_add_(0, b, hit1.float())
        t3.index_add_(0, b, hit3.float())
    per_bucket = {f"{lo + i * w}-{lo + (i + 1) * w - 1}": dict(
        n=int(cnt[i]), top1=float(t1[i] / cnt[i].clamp(min=1)), top3=float(t3[i] / cnt[i].clamp(min=1)))
        for i in range(nb)}
    overall = dict(n=int(cnt.sum()), top1=float(t1.sum() / cnt.sum()), top3=float(t3.sum() / cnt.sum()))

    # ---- conditioning
    grid = list(range(450, 1700, 100))  # model input ratings (bucket centres)
    mat_hit = torch.zeros(nb, len(grid), device=dev); mat_n = torch.zeros(nb, device=dev)
    diff_top = 0.0; tvd = 0.0; ncmp = 0
    # random sample across ALL val shards (shards are in stream order: early ones are
    # mostly high-rated, late ones only low-rated, so a prefix/suffix would be biased)
    allv = np.concatenate([np.load(p, mmap_mode="r").view(np.uint8).reshape(-1, 43) for p in paths])
    pick = np.sort(np.random.default_rng(11).permutation(len(allv))[:args.cond_positions])
    cond_rows = torch.from_numpy(allv[pick]).to(dev)
    del allv
    for i0 in range(0, len(cond_rows), 4096):
        rows = cond_rows[i0:i0 + 4096]
        d = split_rows(rows)
        planes = decode_batch(d["board"], d["flags"], d["ep"])
        b = ((d["elo"].long() - lo) // w).clamp(0, nb - 1)
        mat_n.index_add_(0, b, torch.ones_like(b, dtype=torch.float))
        gap = (d["opp_elo"] - d["elo"])
        probs = {}
        for j, r in enumerate(grid):
            ratings = torch.stack([torch.full_like(gap, r), r + gap], 1)
            with torch.autocast(**ac):
                pol, _ = model(planes, ratings)
            pol = pol.float()
            mat_hit[:, j].index_add_(0, b, (pol.argmax(1) == d["move"]).float())
            if r in (650, 1550):
                probs[r] = pol.softmax(1)
        diff_top += (probs[650].argmax(1) != probs[1550].argmax(1)).float().sum().item()
        tvd += 0.5 * (probs[650] - probs[1550]).abs().sum(1).sum().item()
        ncmp += len(rows)
    acc = (mat_hit / mat_n[:, None].clamp(min=1)).cpu()
    cond = dict(input_ratings=grid,
                accuracy_matrix={f"{lo + i * w}": [round(float(x), 4) for x in acc[i]] for i in range(nb)},
                argmax_input={f"{lo + i * w}": grid[int(acc[i].argmax())] for i in range(nb)},
                top_move_differs_650_vs_1550=diff_top / ncmp,
                mean_total_variation_650_vs_1550=tvd / ncmp, n=ncmp)

    res = dict(checkpoint=args.ckpt, step=ck.get("step"), config=ck["config"],
               params=sum(p.numel() for p in model.parameters()),
               overall=overall, per_bucket=per_bucket, conditioning=cond)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)

    lines = [f"Checkpoint step {res['step']}, {res['params'] / 1e6:.2f}M params",
             f"Overall: top1 {overall['top1']:.3f}  top3 {overall['top3']:.3f}  (n={overall['n']:,})", "",
             "Mover rating | positions |  top1 |  top3 | best rating input",
             "-------------|-----------|-------|-------|------------------"]
    for i, (k, v) in enumerate(per_bucket.items()):
        lines.append(f"{k:>12} | {v['n']:>9,} | {v['top1']:.3f} | {v['top3']:.3f} | "
                     f"{cond['argmax_input'][str(lo + i * w)]}")
    lines += ["", f"Same position at 650 vs 1550: top move differs in "
              f"{cond['top_move_differs_650_vs_1550']:.1%}, mean TV distance "
              f"{cond['mean_total_variation_650_vs_1550']:.3f}"]
    text = "\n".join(lines)
    open(os.path.splitext(args.out)[0] + ".txt", "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
