# SPDX-License-Identifier: GPL-3.0-or-later
"""Shard-buffer loader: deterministic, resumable, keeps the GPU fed.

Each epoch the shards are permuted; groups of `buffer_shards` shards are loaded
fully into RAM (sequential reads, network-volume friendly), their rows are
permuted, and batches are drawn from them. The next group is loaded in a
background thread. Records travel to the GPU as raw 43-byte rows (one pinned
copy per batch) and are decoded there (model.decode_batch).

The whole plan is a pure function of (seed, shard list, batch size), so
resuming at global step s reproduces exactly the batches that would have come.
"""
import json
import os
import queue
import threading

import numpy as np
import torch

REC = 43


def load_manifest(data_dir):
    m = json.load(open(os.path.join(data_dir, "manifest.json")))
    return [(os.path.join(data_dir, s["file"]), s["n"]) for s in m["shards"]], m


def load_shards(paths):
    arrs = [np.load(p, mmap_mode="r") for p in paths]
    out = np.empty(sum(len(a) for a in arrs) * REC, np.uint8)
    o = 0
    for a in arrs:
        b = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
        out[o:o + len(b)] = b
        o += len(b)
    return out.reshape(-1, REC)


class Plan:
    def __init__(self, shards, batch, buffer_shards, epochs, seed):
        self.shards, self.batch, self.seed = shards, batch, seed
        self.groups = []  # (epoch, group_idx, [paths], n_rows, steps, first_step)
        step = 0
        for e in range(epochs):
            perm = np.random.default_rng(seed + 1000 * e).permutation(len(shards))
            for g in range(0, len(perm), buffer_shards):
                idx = perm[g:g + buffer_shards]
                n = sum(shards[i][1] for i in idx)
                st = n // batch
                self.groups.append((e, g // buffer_shards, [shards[i][0] for i in idx], n, st, step))
                step += st
        self.total_steps = step

    def locate(self, step):
        for gi, grp in enumerate(self.groups):
            if step < grp[5] + grp[4]:
                return gi, step - grp[5]
        return len(self.groups), 0


class Loader:
    """Iterates (global_step, uint8 cuda tensor [B,43]) from start_step."""

    def __init__(self, plan, start_step, device, prefetch_batches=8):
        self.plan, self.device = plan, device
        self.pin = torch.device(device).type == "cuda"
        self.gi, self.off = plan.locate(start_step)
        self.step = start_step
        self.q = queue.Queue(prefetch_batches)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _group(self, gi):
        e, g, paths, n, st, _ = self.plan.groups[gi]
        data = load_shards(paths)
        perm = np.random.default_rng((self.plan.seed, e, g)).permutation(n)
        return data, perm, st

    def _run(self):
        B = self.plan.batch
        nxt = None
        gi, off = self.gi, self.off
        loader_thread = None
        while gi < len(self.plan.groups):
            if nxt is None:
                cur = self._group(gi)
            else:
                loader_thread.join()
                cur = nxt[0]
            # prefetch next group
            nxt = None
            if gi + 1 < len(self.plan.groups):
                holder = []
                loader_thread = threading.Thread(target=lambda h=holder, i=gi + 1: h.append(self._group(i)))
                loader_thread.start()
                nxt = holder
            data, perm, st = cur
            for s in range(off, st):
                rows = torch.from_numpy(data[np.sort(perm[s * B:(s + 1) * B])])
                if self.pin:
                    rows = rows.pin_memory()
                self.q.put(rows)
            off = 0
            gi += 1
            del cur, data, perm
        self.q.put(None)

    def __iter__(self):
        while True:
            rows = self.q.get()
            if rows is None:
                return
            yield self.step, rows.to(self.device, non_blocking=True)
            self.step += 1


def split_rows(rows):
    """uint8 [B,43] (cuda) -> dict of tensors."""
    r = rows.long()
    u16 = lambda a: r[:, a] | (r[:, a + 1] << 8)  # noqa: E731
    return dict(board=rows[:, :32], flags=rows[:, 32], ep=rows[:, 33], move=u16(34),
                elo=u16(36).float(), opp_elo=u16(38).float(), result=r[:, 40], clock=u16(41))


def iterate_eval(paths, batch, device, limit=None):
    """Sequential pass over (a prefix of) the validation shards."""
    seen = 0
    for p in paths:
        a = np.load(p, mmap_mode="r")
        u = np.ascontiguousarray(a).view(np.uint8).reshape(-1, REC)
        for i in range(0, len(u), batch):
            if limit is not None and seen >= limit:
                return
            chunk = u[i:i + (batch if limit is None else min(batch, limit - seen))]
            seen += len(chunk)
            yield torch.from_numpy(np.array(chunk)).to(device)
