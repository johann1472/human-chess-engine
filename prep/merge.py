#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Merge the manifests of several prepare.py outputs (e.g. one per pod/month) into one.

  python prep/merge.py --out /workspace/data/train /workspace/data/train_2026-10 /workspace/data/train_2026-09 ...

Shards are not copied: the merged manifest references them by relative path.
"""
import argparse
import collections
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("parts", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    shards, games, pos = [], 0, 0
    buckets = collections.defaultdict(lambda: dict(games=0, positions=0))
    mover = collections.Counter()
    months = {}
    for part in args.parts:
        m = json.load(open(os.path.join(part, "manifest.json")))
        rel = os.path.relpath(part, args.out)
        shards += [dict(file=os.path.join(rel, s["file"]), n=s["n"]) for s in m["shards"]]
        games += m["games"]
        pos += m["positions"]
        for k, v in m["game_buckets"].items():
            buckets[k]["games"] += v["games"]
            buckets[k]["positions"] += v["positions"]
        mover.update({k: v for k, v in m["positions_by_mover_elo"].items()})
        months.update(m["months"])
        config = m["config"]
        rest = {k: m[k] for k in ("record_dtype", "bytes_per_position")}
    out = dict(positions=pos, games=games, config=config, **rest, shards=shards,
               game_buckets=dict(sorted(buckets.items(), key=lambda kv: int(kv[0]))),
               positions_by_mover_elo=dict(sorted(mover.items(), key=lambda kv: int(kv[0]))),
               months=months, parts=args.parts)
    json.dump(out, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
    print(f"{pos:,} positions, {games:,} games, {len(shards)} shards, "
          f"{pos * rest['bytes_per_position'] / 1e9:.1f} GB")
    for k, v in out["game_buckets"].items():
        print(f"  {k}: {v['games']:,} games, {v['positions']:,} positions")


if __name__ == "__main__":
    main()
