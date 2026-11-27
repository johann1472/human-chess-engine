#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Train HumanNet. Resumes automatically from <ckpt-dir>/last.pt.

  python train/train.py --train /workspace/data/train --val /workspace/data/val \
      --ckpt-dir /workspace/checkpoints --epochs 2 --batch 4096
Smoke test (a few hundred steps, separate checkpoint dir):
  python train/train.py ... --ckpt-dir /workspace/checkpoints_smoke --max-steps 300 --eval-every 100
"""
import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Loader, Plan, iterate_eval, load_manifest, split_rows  # noqa: E402
from model import HumanNet, decode_batch  # noqa: E402


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def lr_at(step, total, peak, warmup, floor):
    if step < warmup:
        return peak * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * t))


def batch_forward(model, rows):
    d = split_rows(rows)
    planes = decode_batch(d["board"], d["flags"], d["ep"])
    ratings = torch.stack([d["elo"], d["opp_elo"]], 1)
    pol, val = model(planes, ratings)
    return pol, val, d


@torch.no_grad()
def evaluate(model, val_paths, device, limit, batch=8192):
    model.eval()
    n = 0
    tot_pl = tot_vl = top1 = 0.0
    for rows in iterate_eval(val_paths, batch, device, limit):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pol, val, d = batch_forward(model, rows)
        pol, val = pol.float(), val.float()
        tot_pl += F.cross_entropy(pol, d["move"], reduction="sum").item()
        tot_vl += F.cross_entropy(val, d["result"], reduction="sum").item()
        top1 += (pol.argmax(1) == d["move"]).sum().item()
        n += len(rows)
    model.train()
    return dict(policy_loss=tot_pl / n, value_loss=tot_vl / n, top1=top1 / n, n=n)


def save(path, obj):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-floor", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--value-weight", type=float, default=0.25)
    ap.add_argument("--buffer-shards", type=int, default=96)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-positions", type=int, default=500_000)
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (smoke test)")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    last_path = os.path.join(args.ckpt_dir, "last.pt")
    best_path = os.path.join(args.ckpt_dir, "best.pt")

    shards, manifest = load_manifest(args.train)
    val_paths = [p for p, _ in load_manifest(args.val)[0]]
    plan = Plan(shards, args.batch, args.buffer_shards, args.epochs, args.seed)
    total = plan.total_steps
    log(f"train positions {manifest['positions']:,} in {len(shards)} shards; "
        f"{total:,} steps for {args.epochs} epoch(s) at batch {args.batch}; device {device} "
        f"{torch.cuda.get_device_name() if device.type == 'cuda' else ''}")

    model = HumanNet(args.blocks, args.channels).to(device).to(memory_format=torch.channels_last)
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (decay if p.ndim >= 2 and "emb" not in n_ else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.99), fused=device.type == "cuda")
    step, best = 0, float("inf")
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best", best)
        log(f"resumed from step {step:,} (best val policy loss {best:.4f})")
    log(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    fwd_model = torch.compile(model) if args.compile else model

    stop_at = min(total, args.max_steps) if args.max_steps else total

    def checkpoint(path_extra=None):
        obj = dict(model=model.state_dict(), opt=opt.state_dict(), step=step, best=best,
                   config=model.config, args=vars(args))
        save(last_path, obj)
        if path_extra:
            save(path_extra, dict(model=model.state_dict(), step=step, config=model.config))

    t0, seen, run_pl, run_vl, run_acc, k = time.time(), 0, 0.0, 0.0, 0.0, 0
    for step_i, rows in Loader(plan, step, device):
        if step_i >= stop_at:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step_i, total, args.lr, args.warmup, args.lr_floor)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pol, val, d = batch_forward(fwd_model, rows)
            pl = F.cross_entropy(pol.float(), d["move"])
            vl = F.cross_entropy(val.float(), d["result"])
            loss = pl + args.value_weight * vl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step = step_i + 1
        seen += len(rows)
        if step % 100 == 0:
            run_pl += pl.item(); run_vl += vl.item()
            run_acc += (pol.argmax(1) == d["move"]).float().mean().item(); k += 1
        if step % 1000 == 0:
            dt = time.time() - t0
            eta = (stop_at - step) * dt / max(1, seen / args.batch) / 3600
            log(f"step {step:,}/{stop_at:,} | policy {run_pl / k:.4f} value {run_vl / k:.4f} "
                f"top1 {run_acc / k:.3f} | lr {opt.param_groups[0]['lr']:.2e} | "
                f"{seen / dt:,.0f} pos/s | ETA {eta:.2f} h")
            t0, seen, run_pl, run_vl, run_acc, k = time.time(), 0, 0.0, 0.0, 0.0, 0
        if step % args.eval_every == 0 or step == stop_at:
            ev = evaluate(model, val_paths, device, args.eval_positions)
            improved = ev["policy_loss"] < best
            if improved:
                best = ev["policy_loss"]
            log(f"EVAL step {step:,}: policy {ev['policy_loss']:.4f} value {ev['value_loss']:.4f} "
                f"top1 {ev['top1']:.4f} (n={ev['n']:,}){' *best*' if improved else ''}")
            checkpoint(best_path if improved else None)
            t0, seen = time.time(), 0
        elif step % args.ckpt_every == 0:
            checkpoint()
    checkpoint()
    log(f"finished at step {step:,}")


if __name__ == "__main__":
    main()
