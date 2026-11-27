#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stream Lichess monthly dumps -> balanced, compact numpy shards.

  curl | zstd -dc  ->  main process cuts the text into ~32 MB chunks at game
  boundaries  ->  worker pool (one per core) filters headers, replays moves
  with python-chess and encodes positions  ->  main process enforces the
  per-bucket position cap (bucket = MOVER's rating) and writes shards of >= --shard-positions records.

Resumable: after every shard, state.json records the committed byte offset in
the decompressed stream of the current month plus bucket counts. A restart
re-streams the month and skips (without parsing) up to that offset.

Example:
  python prep/prepare.py --out /workspace/data/train_2026-10 --months 2026-10 \
      --positions-per-bucket 3400000
  python prep/prepare.py --out /workspace/data/val --months 2026-08 --positions-per-bucket 250000
Low ratings are rare on Lichess (400-499: only ~2M positions per month), so
low buckets usually end below the cap; run one month per pod and merge
the outputs with prep/merge.py.
"""
import argparse
import collections
import json
import multiprocessing as mp
import os
import re
import signal
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hce.encoding import RECORD_DTYPE  # noqa: E402

URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{}.pgn.zst"
GAME_SEP = b"\n\n[Event "
HEADER_RE = re.compile(rb'^\[(\w+) "([^"]*)"\]', re.M)
TOKEN_RE = re.compile(rb"\{[^}]*\}|[^\s{}]+")
CLK_RE = re.compile(rb"%clk (\d+):(\d+):(\d+)")
RESULTS = {b"1-0": 1.0, b"0-1": 0.0, b"1/2-1/2": 0.5}
BAD_TERMINATION = {b"Abandoned", b"Rules infraction", b"Unterminated"}

CFG = {}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ----------------------------------------------------------------------------- worker

def _init_worker(cfg):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    CFG.update(cfg)


def _encode_fast(board, chess):
    """Same as hce.encoding.encode_position but without numpy (hot loop)."""
    us = board.turn
    flip = 56 if us == chess.BLACK else 0
    codes = [0] * 64
    for sq, p in board.piece_map().items():
        codes[sq ^ flip] = p.piece_type + (0 if p.color == us else 6)
    packed = bytes(codes[i] | (codes[i + 1] << 4) for i in range(0, 64, 2))
    them = not us
    flags = (int(board.has_kingside_castling_rights(us))
             | int(board.has_queenside_castling_rights(us)) << 1
             | int(board.has_kingside_castling_rights(them)) << 2
             | int(board.has_queenside_castling_rights(them)) << 3
             | int(us == chess.BLACK) << 4)
    ep = 255
    if board.ep_square is not None and board.has_legal_en_passant():
        ep = board.ep_square & 7
    return packed, flags, ep


def _move_index(move, turn, chess):
    flip = 56 if turn == chess.BLACK else 0
    f = move.from_square ^ flip
    t = move.to_square ^ flip
    if move.promotion and move.promotion != chess.QUEEN:
        ff, tf = f & 7, t & 7
        return 4096 + (ff * 3 + (tf - ff + 1)) * 3 + {2: 0, 3: 1, 4: 2}[move.promotion]
    return f * 64 + t


def parse_game(text, full):
    """Return list_of_record_tuples or None if filtered. Skips movers whose bucket is full."""
    import chess
    cfg = CFG
    head_end = text.find(b"\n\n")
    if head_end < 0:
        return None
    h = dict(HEADER_RE.findall(text[:head_end]))
    if b"FEN" in h or h.get(b"Variant", b"Standard") != b"Standard":
        return None
    if not h.get(b"Event", b"").startswith(b"Rated"):
        return None
    if h.get(b"Termination", b"Normal") in BAD_TERMINATION:
        return None
    res = RESULTS.get(h.get(b"Result"))
    if res is None:
        return None
    tc = h.get(b"TimeControl", b"-")
    if tc == b"-":
        return None
    try:
        base = int(tc.split(b"+")[0])
        we, be = int(h[b"WhiteElo"]), int(h[b"BlackElo"])
    except (ValueError, KeyError):
        return None
    if base < cfg["min_base"]:
        return None
    lo, hi = cfg["elo_lo"], cfg["elo_hi"]
    if not (lo <= we <= hi and lo <= be <= hi):
        return None
    nb, bw = cfg["n_buckets"], cfg["bucket_width"]
    want = {True: min((we - lo) // bw, nb - 1) not in full, False: min((be - lo) // bw, nb - 1) not in full}
    if not (want[True] or want[False]):
        return None

    movetext = text[head_end + 2:]
    has_clk = b"%clk" in movetext
    clock = [base, base]  # indexed by chess.WHITE (True=1) / BLACK (0)
    board = chess.Board()
    recs = []
    ply = 0
    last_mover = None
    min_clock = cfg["min_clock"]
    for tok in TOKEN_RE.findall(movetext):
        c0 = tok[0]
        if c0 == 123:  # '{'
            if last_mover is not None:
                m = CLK_RE.search(tok)
                if m:
                    clock[last_mover] = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
            continue
        if 48 <= c0 <= 57 or c0 == 36 or c0 == 42:  # move numbers, results, $NAG, '*'
            continue
        try:
            move = board.parse_san(tok.decode())
        except ValueError:
            return None
        turn = board.turn
        clk = clock[turn] if has_clk else 65535
        if want[turn] and (not has_clk or clk >= min_clock):
            packed, flags, ep = _encode_fast(board, chess)
            white = turn == chess.WHITE
            score = res if white else 1.0 - res
            recs.append((packed, flags, ep, _move_index(move, turn, chess),
                         we if white else be, be if white else we,
                         int(score * 2), min(clk, 65535)))
        board.push(move)
        last_mover = turn
        ply += 1
    if ply < cfg["min_plies"] or not recs:
        return None
    return recs


def process_chunk(data, full):
    """-> (records ndarray, number of games that contributed)"""
    games = data.split(GAME_SEP)
    n_games, all_recs = 0, []
    for i, g in enumerate(games):
        if i > 0:
            g = b"[Event " + g
        r = parse_game(g, full)
        if r is None:
            continue
        n_games += 1
        all_recs.extend(r)
    arr = np.empty(len(all_recs), dtype=RECORD_DTYPE)
    if all_recs:
        boards, flags, ep, mv, elo, opp, res, clk = zip(*all_recs)
        arr["board"] = np.frombuffer(b"".join(boards), np.uint8).reshape(-1, 32)
        arr["flags"], arr["ep"], arr["move"] = flags, ep, mv
        arr["elo"], arr["opp_elo"], arr["result"], arr["clock"] = elo, opp, res, clk
    return arr, n_games


# ----------------------------------------------------------------------------- main

class Stream:
    def __init__(self, month, skip_bytes):
        url = URL.format(month)
        self.proc = subprocess.Popen(
            f"curl -sSfL --retry 10 --retry-delay 5 '{url}' | zstd -dc",
            shell=True, stdout=subprocess.PIPE, bufsize=0, start_new_session=True)
        self.f = self.proc.stdout
        self.offset = 0  # decompressed bytes handed out so far (game-aligned)
        self.buf = b""
        remaining = skip_bytes
        while remaining > 0:
            d = self.f.read(min(remaining, 64 << 20))
            if not d:
                raise RuntimeError("stream ended while skipping to resume offset")
            remaining -= len(d)
        self.offset = skip_bytes

    def chunks(self, size):
        while True:
            d = self._read(size)
            buf = self.buf + d
            if not d:
                if buf.strip():
                    self.offset += len(buf)
                    self.buf = b""
                    yield buf, self.offset
                return
            cut = buf.rfind(GAME_SEP)
            if cut <= 0:
                self.buf = buf
                continue
            out, self.buf = buf[:cut + 2], buf[cut + 2:]
            self.offset += len(out)
            yield out, self.offset

    def _read(self, size):
        parts, n = [], 0
        while n < size:
            d = self.f.read(size - n)
            if not d:
                break
            parts.append(d)
            n += len(d)
        return b"".join(parts)

    def close(self):
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        self.proc.wait()

    def check_ok(self):
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"curl|zstd exited with {rc}")


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--months", nargs="+", required=True, help="e.g. 2026-10 2026-09")
    ap.add_argument("--positions-per-bucket", type=int, default=3_400_000,
                    help="cap per 100-Elo bucket of the MOVER's rating")
    ap.add_argument("--max-positions", type=int, default=300_000_000)
    ap.add_argument("--only-below", type=int, default=None,
                    help="only collect movers rated below this (top-up runs for the rare low buckets)")
    ap.add_argument("--time-budget", type=float, default=0,
                    help="stop streaming after this many seconds and keep what we have (0 = no limit)")
    ap.add_argument("--elo-lo", type=int, default=400)
    ap.add_argument("--elo-hi", type=int, default=1700)
    ap.add_argument("--bucket-width", type=int, default=100)
    ap.add_argument("--min-base", type=int, default=180)
    ap.add_argument("--min-clock", type=int, default=30)
    ap.add_argument("--min-plies", type=int, default=10)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--chunk-mb", type=int, default=32)
    ap.add_argument("--shard-positions", type=int, default=1_000_000)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    n_buckets = (args.elo_hi - args.elo_lo) // args.bucket_width
    cfg = dict(min_base=args.min_base, elo_lo=args.elo_lo, elo_hi=args.elo_hi,
               bucket_width=args.bucket_width, n_buckets=n_buckets,
               min_clock=args.min_clock, min_plies=args.min_plies)
    state_path = os.path.join(args.out, "state.json")
    if os.path.exists(state_path):
        state = json.load(open(state_path))
        log(f"resuming: {state['positions']:,} positions in {len(state['shards'])} shards")
    else:
        state = dict(config=cfg, months={}, shards=[], positions=0, games=0,
                     bucket_positions=[0] * n_buckets,
                     mover_elo_positions={}, done=False)
    # drop shard files written after the last committed state (crash between write and state save)
    known = {s["file"] for s in state["shards"]}
    for fn in os.listdir(args.out):
        if fn.startswith("shard_") and fn not in known:
            os.remove(os.path.join(args.out, fn))

    cap = args.positions_per_bucket

    def full_set():
        return frozenset(b for b in range(n_buckets) if state["bucket_positions"][b] >= cap
                         or (args.only_below and args.elo_lo + b * args.bucket_width >= args.only_below))

    t_start = time.time()

    def out_of_time():
        return args.time_budget and time.time() - t_start > args.time_budget

    def finished():
        return (len(full_set()) == n_buckets or state["positions"] >= args.max_positions
                or out_of_time())

    pending_recs = []
    pending_n = 0
    mover_hist = collections.Counter({int(k): v for k, v in state["mover_elo_positions"].items()})

    def flush(month, offset):
        nonlocal pending_recs, pending_n
        if pending_n:
            arr = np.concatenate(pending_recs)
            name = f"shard_{len(state['shards']):05d}.npy"
            tmp = os.path.join(args.out, name + ".tmp")
            with open(tmp, "wb") as f:
                np.save(f, arr)
            os.replace(tmp, os.path.join(args.out, name))
            state["shards"].append(dict(file=name, n=int(len(arr))))
            pending_recs, pending_n = [], 0
        state["months"][month] = dict(offset=offset, done=False)
        state["mover_elo_positions"] = {str(k): v for k, v in sorted(mover_hist.items())}
        save_json(state_path, state)

    pool = mp.Pool(args.workers, initializer=_init_worker, initargs=(cfg,))
    t0 = time.time()
    try:
        for month in args.months:
            if finished():
                break
            mstate = state["months"].get(month, {})
            if mstate.get("done"):
                continue
            offset0 = mstate.get("offset", 0)
            log(f"month {month}: streaming (skip {offset0 / 1e9:.1f} GB)")
            stream = Stream(month, offset0)
            inflight = collections.deque()
            chunk_iter = stream.chunks(args.chunk_mb << 20)
            exhausted = False
            last_log = time.time()
            committed = offset0
            while True:
                while not exhausted and len(inflight) < 2 * args.workers:
                    try:
                        data, end = next(chunk_iter)
                    except StopIteration:
                        exhausted = True
                        break
                    inflight.append((pool.apply_async(process_chunk, (data, full_set())), end))
                if not inflight:
                    break
                res, end = inflight.popleft()
                arr, n_games = res.get()
                state["games"] += n_games
                # enforce caps per mover bucket, in stream order
                mb = np.minimum((arr["elo"].astype(np.int64) - args.elo_lo) // args.bucket_width, n_buckets - 1)
                keep = np.zeros(len(arr), bool)
                for b in range(n_buckets):
                    room = min(cap - state["bucket_positions"][b],
                               args.max_positions - state["positions"] - pending_n)
                    if room <= 0:
                        continue
                    idx = np.flatnonzero(mb == b)[:room]
                    keep[idx] = True
                    state["bucket_positions"][b] += len(idx)
                    pending_n += len(idx)
                if keep.any():
                    kept = arr[keep]
                    pending_recs.append(kept)
                    mover_hist.update(((kept["elo"] // 100) * 100).tolist())
                committed = end
                if pending_n >= args.shard_positions:
                    state["positions"] += pending_n
                    flush(month, committed)
                if time.time() - last_log > 20:
                    last_log = time.time()
                    rate = (committed - offset0) / (time.time() - t0) / 1e6
                    log(f"{month} @ {committed / 1e9:.1f} GB ({rate:.0f} MB/s) | "
                        f"{state['positions'] + pending_n:,} pos, {state['games']:,} games | "
                        f"buckets {state['bucket_positions']}")
                if finished():
                    break
            if finished():
                stream.close()
            else:
                stream.check_ok()
                state["months"][month] = dict(offset=committed, done=True)
            state["positions"] += pending_n
            flush(month, committed)
            if not finished():
                state["months"][month]["done"] = True
                save_json(state_path, state)
    finally:
        pool.terminate()

    state["done"] = True
    save_json(state_path, state)
    manifest = dict(
        positions=state["positions"], games=state["games"], config=cfg,
        record_dtype=str(RECORD_DTYPE.descr), bytes_per_position=RECORD_DTYPE.itemsize,
        shards=state["shards"],
        game_buckets={f"{cfg['elo_lo'] + i * cfg['bucket_width']}": dict(
            games=0, positions=state["bucket_positions"][i]) for i in range(n_buckets)},
        positions_by_mover_elo=state["mover_elo_positions"],
        months=state["months"],
    )
    save_json(os.path.join(args.out, "manifest.json"), manifest)
    log(f"done: {state['positions']:,} positions, {state['games']:,} games, "
        f"{state['positions'] * RECORD_DTYPE.itemsize / 1e9:.1f} GB, {time.time() - t0:.0f}s")
    short = [i for i in range(n_buckets) if state["bucket_positions"][i] < cap]
    if short and state["positions"] < args.max_positions:
        log(f"WARNING: buckets not full: {[cfg['elo_lo'] + i * cfg['bucket_width'] for i in short]}"
            " -> add more --months")


if __name__ == "__main__":
    main()
