#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""All-in-GPU-memory trainer (no CPU data loader).

1. Reads every training shard once (parallel reads), draws a random subset balanced per
   mover-rating bucket (water-filling: rare buckets give everything, the rest share the
   remainder equally) and saves its global indices -> <ckpt-dir>/subset.npz.
   --use-complement trains on the positions NOT in a saved subset (continuation run).
2. Moves the compact 43-byte rows to the GPU once; each step samples indices from a
   GPU permutation, gathers rows, decodes planes on the GPU, forward/backward in bf16.
3. --smoke: times a few batch sizes first, prints pos/s and the ETA; continues with
   --batch unless the ETA exceeds --max-eta-min (exit code 3 then).

Checkpoint <ckpt-dir>/last.pt holds model, optimizer, step, total steps, LR-schedule
parameters, batch, seed and subset file, so --resume continues exactly and --init-from
starts a continuation run (fresh schedule) from its weights + optimizer state.

  python train/train_gpu.py --train /workspace/data/train --val /workspace/data/val \
      --ckpt-dir /workspace/checkpoints/run1 --subset-size 120000000 --batch 16384 \
      --compile --smoke --max-eta-min 20
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import REC, load_manifest, split_rows  # noqa: E402
from model import HumanNet, decode_batch  # noqa: E402

ELO_LO, BW, NB = 400, 100, 13


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def read_all(shards, threads=16):
    sizes = [n for _, n in shards]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    out = np.empty((offs[-1], REC), np.uint8)

    def rd(i):
        a = np.load(shards[i][0], mmap_mode="r")
        out[offs[i]:offs[i + 1]] = np.ascontiguousarray(a).view(np.uint8).reshape(-1, REC)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(rd, range(len(shards))))
    return out


def mover_bucket(rows):
    elo = rows[:, 36].astype(np.int64) | (rows[:, 37].astype(np.int64) << 8)
    return np.clip((elo - ELO_LO) // BW, 0, NB - 1)


def balanced_subset(rows, n, seed):
    b = mover_bucket(rows)
    counts = np.bincount(b, minlength=NB)
    take = np.zeros(NB, np.int64)
    remaining = min(n, len(rows))
    order = np.argsort(counts)
    for k, bi in enumerate(order):
        share = remaining // (NB - k)
        take[bi] = min(counts[bi], share)
        remaining -= take[bi]
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(b == i), take[i], replace=False) for i in range(NB) if take[i]])
    idx.sort()
    return idx.astype(np.uint32), counts, take


def lr_at(step, total, peak, warmup, floor_frac=0.01):
    if step < warmup:
        return peak * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (floor_frac + (1 - floor_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def make_model(args, dev):
    return HumanNet(args.blocks, args.channels).to(dev).to(memory_format=torch.channels_last)


def make_opt(model, lr, wd, dev):
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (decay if p.ndim >= 2 and "emb" not in n_ else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.99), fused=dev.type == "cuda")


def build_step(model, value_weight, compile_):
    def fwd(rows):
        d = split_rows(rows)
        planes = decode_batch(d["board"], d["flags"], d["ep"]).contiguous(memory_format=torch.channels_last)
        pol, val = model(planes, torch.stack([d["elo"], d["opp_elo"]], 1))
        pol, val = pol.float(), val.float()
        pl = F.cross_entropy(pol, d["move"])
        vl = F.cross_entropy(val, d["result"])
        acc = (pol.argmax(1) == d["move"]).float().mean()
        return pl + value_weight * vl, pl, vl, acc
    return torch.compile(fwd, dynamic=False) if compile_ else fwd


@torch.no_grad()
def evaluate(model, val_rows, dev, batch=32768):
    model.eval()
    n = 0
    s_pl = s_vl = s_t1 = s_t3 = 0.0
    for i in range(0, len(val_rows), batch):
        rows = val_rows[i:i + batch]
        d = split_rows(rows)
        planes = decode_batch(d["board"], d["flags"], d["ep"]).contiguous(memory_format=torch.channels_last)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pol, val = model(planes, torch.stack([d["elo"], d["opp_elo"]], 1))
        pol, val = pol.float(), val.float()
        s_pl += F.cross_entropy(pol, d["move"], reduction="sum").item()
        s_vl += F.cross_entropy(val, d["result"], reduction="sum").item()
        top = pol.topk(3, 1).indices
        s_t1 += (top[:, 0] == d["move"]).sum().item()
        s_t3 += (top == d["move"][:, None]).any(1).sum().item()
        n += len(rows)
    model.train()
    return dict(policy_loss=s_pl / n, value_loss=s_vl / n, top1=s_t1 / n, top3=s_t3 / n, n=n)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def bench(args, data, dev, batch):
    torch._dynamo.reset()
    model = make_model(args, dev)
    opt = make_opt(model, 1e-3, args.wd, dev)
    step = build_step(model, args.value_weight, args.compile)
    gen = torch.Generator(device=dev).manual_seed(0)
    t_compile = time.time()

    def one():
        idx = torch.randint(0, len(data), (batch,), device=dev, generator=gen)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss, *_ = step(data[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(args.bench_warmup):
        one()
    sync(dev)
    t_compile = time.time() - t_compile
    t0 = time.time()
    for _ in range(args.bench_steps):
        one()
    sync(dev)
    dt = time.time() - t0
    del model, opt, step
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return args.bench_steps * batch / dt, t_compile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--subset-size", type=float, default=120e6)
    ap.add_argument("--subset-file", default=None, help="reuse a saved subset.npz")
    ap.add_argument("--use-complement", action="store_true", help="train on positions NOT in --subset-file")
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--base-lr", type=float, default=2e-3, help="peak LR at --base-batch; sqrt-scaled to --batch")
    ap.add_argument("--base-batch", type=int, default=4096)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--value-weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--evals", type=int, default=8, help="validation passes during the run")
    ap.add_argument("--eval-positions", type=int, default=500_000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--resume", action="store_true", help="continue <ckpt-dir>/last.pt")
    ap.add_argument("--init-from", default=None, help="continuation: start from this checkpoint's weights+optimizer")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-batches", default="8192,16384,32768")
    ap.add_argument("--bench-warmup", type=int, default=15)
    ap.add_argument("--bench-steps", type=int, default=40)
    ap.add_argument("--max-eta-min", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    last_path = os.path.join(args.ckpt_dir, "last.pt")
    hist_path = os.path.join(args.ckpt_dir, "val_history.json")
    log(f"device {torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu'}, torch {torch.__version__}")

    # ---------------- data
    shards, _ = load_manifest(args.train)
    t0 = time.time()
    rows = read_all(shards)
    log(f"read {len(rows):,} train positions from {len(shards)} shards in {time.time() - t0:.0f}s")
    subset_path = args.subset_file or os.path.join(args.ckpt_dir, "subset.npz")
    if os.path.exists(subset_path):
        z = np.load(subset_path)
        assert int(z["total"]) == len(rows), "subset file does not match the current training set"
        idx = z["idx"]
        log(f"loaded subset {subset_path}: {len(idx):,} positions")
    else:
        idx, counts, take = balanced_subset(rows, int(args.subset_size), args.seed)
        np.savez(subset_path, idx=idx, total=len(rows), counts=counts, take=take,
                 shards=np.array([os.path.relpath(p, args.train) for p, _ in shards]))
        log("subset per mover bucket (available -> taken): " +
            ", ".join(f"{ELO_LO + i * BW}: {counts[i] / 1e6:.2f}M->{take[i] / 1e6:.2f}M" for i in range(NB)))
        log(f"saved subset indices -> {subset_path}")
    if args.use_complement:
        mask = np.ones(len(rows), bool)
        mask[idx] = False
        idx = np.flatnonzero(mask).astype(np.uint32)
        log(f"using the complement: {len(idx):,} unseen positions")
    data = torch.from_numpy(rows[idx]).to(dev)
    del rows
    val_shards, _ = load_manifest(args.val)
    val_all = read_all(val_shards)
    vsel = np.random.default_rng(7).permutation(len(val_all))[:args.eval_positions]
    val_rows = torch.from_numpy(val_all[np.sort(vsel)]).to(dev)
    del val_all
    N = len(data)
    log(f"on {dev}: train {N:,} rows ({N * REC / 1e9:.1f} GB), val {len(val_rows):,} rows")

    # ---------------- smoke test
    if args.smoke:
        res = {}
        for b in [int(x) for x in args.smoke_batches.split(",")]:
            pps, tc = bench(args, data, dev, b)
            res[b] = pps
            log(f"SMOKE batch {b:>6}: {pps:,.0f} pos/s (warmup/compile {tc:.0f}s) -> "
                f"{N * args.epochs / pps / 60:.1f} min for the run")
        eta = N * args.epochs / res.get(args.batch, max(res.values())) / 60
        log(f"SMOKE chosen batch {args.batch}: ETA {eta:.1f} min")
        json.dump(dict(pos_per_s={str(k): v for k, v in res.items()}, eta_min=eta),
                  open(os.path.join(args.ckpt_dir, "smoke.json"), "w"), indent=1)
        if args.max_eta_min and eta > args.max_eta_min:
            log(f"STOP: ETA {eta:.1f} min > {args.max_eta_min} min limit")
            sys.exit(3)
        torch._dynamo.reset()

    # ---------------- model / schedule
    B = args.batch
    steps_per_epoch = N // B
    total = int(steps_per_epoch * args.epochs)
    if args.max_steps:
        total = min(total, args.max_steps)
    peak = args.base_lr * math.sqrt(B / args.base_batch)
    warmup = max(50, int(args.warmup_frac * total))
    model = make_model(args, dev)
    opt = make_opt(model, peak, args.wd, dev)
    step, history = 0, []
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, total, peak, warmup, B = ck["step"], ck["total_steps"], ck["peak_lr"], ck["warmup"], ck["batch"]
        steps_per_epoch = N // B
        history = json.load(open(hist_path)) if os.path.exists(hist_path) else []
        log(f"resumed at step {step:,}/{total:,}")
    elif args.init_from:
        ck = torch.load(args.init_from, map_location=dev)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        log(f"continuation run from {args.init_from} (its step {ck.get('step')})")
    log(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | batch {B} | steps {total:,} | "
        f"peak lr {peak:.2e} | warmup {warmup}")
    fstep = build_step(model, args.value_weight, args.compile)
    eval_at = {int(total * k / args.evals) for k in range(1, args.evals + 1)}

    def checkpoint():
        obj = dict(model=model.state_dict(), opt=opt.state_dict(), step=step, total_steps=total,
                   peak_lr=peak, warmup=warmup, batch=B, seed=args.seed, subset_file=subset_path,
                   use_complement=args.use_complement, config=model.config, args=vars(args))
        tmp = last_path + ".tmp"
        torch.save(obj, tmp)
        os.replace(tmp, last_path)

    perm, perm_epoch = None, -1
    t_last, seen, acc_sum = time.time(), 0, torch.zeros(4, device=dev)
    t_start = time.time()
    while step < total:
        ep, i = divmod(step, steps_per_epoch)
        if ep != perm_epoch:
            g = torch.Generator(device=dev).manual_seed(args.seed + 1000 * ep)
            perm, perm_epoch = torch.randperm(N, device=dev, generator=g), ep
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step, total, peak, warmup)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss, pl, vl, acc = fstep(data[perm[i * B:(i + 1) * B]])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        seen += B
        acc_sum += torch.stack([pl.detach(), vl.detach(), acc.detach(), torch.ones((), device=dev)])
        if step % 200 == 0 or step == total:
            a = (acc_sum / acc_sum[3]).tolist()
            dt = time.time() - t_last
            rate = seen / dt
            log(f"step {step:,}/{total:,} | policy {a[0]:.4f} value {a[1]:.4f} top1 {a[2]:.3f} | "
                f"lr {opt.param_groups[0]['lr']:.2e} | {rate:,.0f} pos/s | ETA {(total - step) * B / rate / 60:.1f} min")
            t_last, seen, acc_sum = time.time(), 0, torch.zeros(4, device=dev)
        if step in eval_at:
            ev = evaluate(model, val_rows, dev)
            ev.update(step=step, positions_seen=step * B, minutes=(time.time() - t_start) / 60)
            history.append(ev)
            json.dump(history, open(hist_path, "w"), indent=1)
            log(f"VAL step {step:,} ({step * B / 1e6:.0f}M positions): top1 {ev['top1']:.4f} top3 {ev['top3']:.4f} "
                f"policy {ev['policy_loss']:.4f} value {ev['value_loss']:.4f}")
            t_last, seen = time.time(), 0
        if step % args.ckpt_every == 0:
            checkpoint()
    checkpoint()
    final = os.path.join(args.ckpt_dir, "final.pt")
    torch.save(dict(model=model.state_dict(), step=step, config=model.config), final)
    log(f"finished {step:,} steps in {(time.time() - t_start) / 60:.1f} min -> {final}")
    if len(history) >= 3:
        d1 = history[-1]["top1"] - history[-2]["top1"]
        d2 = history[-2]["top1"] - history[-3]["top1"]
        log(f"VAL TREND last two intervals: top1 +{d2:.4f}, +{d1:.4f} "
            f"({'still clearly rising' if d1 > 0.002 else 'flattening'})")


if __name__ == "__main__":
    main()
