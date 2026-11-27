#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check whether the bot's rating setting matches real playing strength.

Subcommands (all parallel over --workers processes):
  ladder    bot vs bot at different rating settings -> Elo per setting (relative scale)
  selfplay  bot vs itself at the same setting (R vs R), for the error profile
  humans    real Lichess games where both players are within +-window of R
  analyze   Stockfish over a PGN -> per-move accuracy / centipawn loss / error classes
  report    human error curve vs rating -> human-equivalent rating of every bot setting

Metrics only count "contested" moves (|eval before| <= --contested cp, mover's view),
because humans resign lost positions while the bot plays them out; human moves made
with < 30 s on the clock are skipped (same rule as the training data).
"""
import argparse
import collections
import io
import json
import math
import multiprocessing as mp
import os
import random
import re
import subprocess
import sys

import chess
import chess.engine
import chess.pgn
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hce.encoding import legal_policy, planes_from_board  # noqa: E402

URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{}.pgn.zst"
W = {}  # per-process state


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ bot

def _init_bot(model):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    W["sess"] = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])


def bot_move(board, rating, opp, temp, rng):
    pol, _ = W["sess"].run(None, {"planes": planes_from_board(board)[None].astype(np.float32),
                                  "ratings": np.array([[rating, opp]], np.float32)})
    lp = legal_policy(board)
    x = np.array([pol[0][i] for i, _ in lp], np.float64) / max(temp, 1e-3)
    p = np.exp(x - x.max())
    p /= p.sum()
    return lp[rng.choices(range(len(lp)), p)[0]][1]


def play_game(job):
    """job = (white_rating, white_temp, black_rating, black_temp, seed, max_plies)"""
    wr, wt, br, bt, seed, max_plies = job
    rng = random.Random(seed)
    b = chess.Board()
    while not b.is_game_over(claim_draw=True) and b.ply() < max_plies:
        if b.turn == chess.WHITE:
            b.push(bot_move(b, wr, br, wt, rng))
        else:
            b.push(bot_move(b, br, wr, bt, rng))
    res = b.result(claim_draw=True)
    res = "1/2-1/2" if res == "*" else res
    g = chess.pgn.Game.from_board(b)
    g.headers.update(Event="bot selfplay", White=f"bot{wr}@T{wt}", Black=f"bot{br}@T{bt}", Result=res,
                     WhiteElo=str(wr), BlackElo=str(br), WhiteTemp=str(wt), BlackTemp=str(bt))
    return wr, br, res, str(g)


def run_games(jobs, model, workers):
    with mp.Pool(workers, initializer=_init_bot, initargs=(model,)) as pool:
        for i, r in enumerate(pool.imap_unordered(play_game, jobs, chunksize=4)):
            if (i + 1) % 200 == 0:
                log(f"  {i + 1}/{len(jobs)} games")
            yield r


def cmd_ladder(a):
    rs = [int(x) for x in a.ratings.split(",")]
    pairs = [(rs[i], rs[i + 1], a.games) for i in range(len(rs) - 1)]
    pairs += [(rs[i], rs[i + 2], a.games // 2) for i in range(len(rs) - 2)]
    jobs, seed = [], 0
    for r1, r2, n in pairs:
        for k in range(n):
            seed += 1
            jobs.append((r1, a.temp, r2, a.temp, seed, a.max_plies) if k % 2 == 0
                        else (r2, a.temp, r1, a.temp, seed, a.max_plies))
    games = [(w, b, res) for w, b, res, _ in run_games(jobs, a.model, a.workers)]
    json.dump(dict(ratings=rs, temp=a.temp, games=games), open(a.out, "w"))
    log(f"wrote {len(games)} ladder games -> {a.out}")


def cmd_selfplay(a):
    rs = [int(x) for x in a.ratings.split(",")]
    ts = [float(x) for x in a.temps.split(",")]
    jobs = [(r, t, r, t, 10_000 * k + i, a.max_plies) for k, (r, t) in enumerate((r, t) for r in rs for t in ts)
            for i in range(a.games)]
    with open(a.out, "w") as f:
        for _, _, _, pgn in run_games(jobs, a.model, a.workers):
            f.write(pgn + "\n\n")
    log(f"wrote {len(jobs)} self-play games -> {a.out}")


# ------------------------------------------------------------------ humans

HDR = re.compile(rb'^\[(\w+) "([^"]*)"\]', re.M)


def cmd_humans(a):
    rs = [int(x) for x in a.ratings.split(",")]
    need = {r: a.games for r in rs}
    p = subprocess.Popen(f"curl -sSfL '{URL.format(a.month)}' | zstd -dc", shell=True,
                         stdout=subprocess.PIPE, start_new_session=True)
    out = open(a.out, "w")
    buf, scanned = [], 0
    for line in p.stdout:
        if line.startswith(b"[Event ") and buf:
            scanned += 1
            _take_human(b"".join(buf), need, a, out)
            buf = []
            if not any(need.values()):
                break
            if scanned % 500_000 == 0:
                log(f"  scanned {scanned:,} games, still needed {need}")
        buf.append(line)
    os.killpg(p.pid, 15)
    out.close()
    log(f"human games written -> {a.out}; missing: {need}")


def _take_human(text, need, a, out):
    head, _, body = text.partition(b"\n\n")
    h = dict(HDR.findall(head))
    if not h.get(b"Event", b"").startswith(b"Rated") or b"FEN" in h:
        return
    if h.get(b"Termination", b"Normal") in (b"Abandoned", b"Rules infraction", b"Unterminated"):
        return
    tc = h.get(b"TimeControl", b"-")
    try:
        base = int(tc.split(b"+")[0])
        we, be = int(h[b"WhiteElo"]), int(h[b"BlackElo"])
    except (ValueError, KeyError):
        return
    if base < 180 or b"%clk" not in body:
        return
    for r in need:
        if need[r] and abs(we - r) <= a.window and abs(be - r) <= a.window:
            g = chess.pgn.read_game(io.StringIO(text.decode()))
            if g is None or g.end().ply() < 10:
                return
            g.headers["Event"] = f"human {r}"
            out.write(str(g) + "\n\n")
            need[r] -= 1
            return


# ------------------------------------------------------------------ analysis

def _init_sf(path, depth):
    W["sf"] = chess.engine.SimpleEngine.popen_uci(path)
    W["sf"].configure({"Threads": 1, "Hash": 32})
    W["depth"] = depth


def _cp(score):
    return max(-1500, min(1500, score.score(mate_score=10000)))


def win_pct(cp):
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def analyze_game(args):
    pgn, max_plies, contested = args
    g = chess.pgn.read_game(io.StringIO(pgn))
    key = g.headers["Event"].replace("bot selfplay", "bot") + " " + (
        g.headers.get("White", "") if g.headers["Event"].startswith("bot") else "")
    if g.headers["Event"].startswith("bot"):
        key = g.headers["White"]  # e.g. bot1100@T1.0 (both sides share the setting)
    else:
        key = g.headers["Event"]  # e.g. human 1100
    b = g.board()
    nodes = list(g.mainline())[:max_plies]
    evals = []
    for node in [None] + nodes:
        if node is not None:
            b.push(node.move)
        if b.is_checkmate():
            evals.append(-1500)
        elif b.is_game_over(claim_draw=True):
            evals.append(0)
        else:
            evals.append(_cp(W["sf"].analyse(b, chess.engine.Limit(depth=W["depth"]))["score"].relative))
    moves = []
    for i, node in enumerate(nodes):
        clk = node.clock()
        if clk is not None and clk < 30:
            continue
        before, after = evals[i], -evals[i + 1]
        if abs(before) > contested:
            continue
        drop = win_pct(before) - win_pct(after)
        acc = max(0.0, min(100.0, 103.1668 * math.exp(-0.04354 * max(0.0, drop)) - 3.1669))
        moves.append((max(0, before - after), acc, drop))
    return key, moves


def cmd_analyze(a):
    games, cur = [], []
    for line in open(a.pgn):
        if line.startswith("[Event ") and cur:
            games.append("".join(cur))
            cur = []
        cur.append(line)
    if cur:
        games.append("".join(cur))
    per = collections.defaultdict(list)  # key -> list of per-game move lists
    with mp.Pool(a.workers, initializer=_init_sf, initargs=(a.stockfish, a.depth)) as pool:
        for i, (key, moves) in enumerate(pool.imap_unordered(
                analyze_game, [(g, a.max_plies, a.contested) for g in games], chunksize=2)):
            if moves:
                per[key].append(moves)
            if (i + 1) % 200 == 0:
                log(f"  analysed {i + 1}/{len(games)} games")
    json.dump(per, open(a.out, "w"))
    log(f"analysed {len(games)} games -> {a.out}: " + ", ".join(f"{k}: {len(v)}" for k, v in sorted(per.items())))


# ------------------------------------------------------------------ report

def metrics(games):
    m = np.array([x for g in games for x in g])
    if len(m) == 0:
        return None
    cpl, acc, drop = m[:, 0], m[:, 1], m[:, 2]
    per100 = lambda t: 100 * np.mean(drop >= t)  # noqa: E731
    return dict(moves=len(m), games=len(games), accuracy=float(acc.mean()), acpl=float(np.minimum(cpl, 1000).mean()),
                inaccuracy=float(per100(5) - per100(10)), mistake=float(per100(10) - per100(15)),
                blunder=float(per100(15)))


def fit_elo(games, anchor_rating, anchor_value):
    players = sorted({p for g in games for p in g[:2]})
    ix = {p: i for i, p in enumerate(players)}
    w = np.array([ix[g[0]] for g in games]); b = np.array([ix[g[1]] for g in games])
    s = np.array([{"1-0": 1.0, "0-1": 0.0}.get(g[2], 0.5) for g in games])
    e = np.zeros(len(players))
    for _ in range(4000):
        d = e[w] - e[b]
        exp_s = 1 / (1 + 10 ** (-d / 400))
        grad = np.zeros_like(e)
        np.add.at(grad, w, s - exp_s)
        np.add.at(grad, b, exp_s - s)
        e += 4.0 * grad / np.bincount(np.concatenate([w, b]), minlength=len(e))
    e += anchor_value - e[ix[anchor_rating]]
    return {p: float(e[ix[p]]) for p in players}


def isotonic(y, w):
    """Pool-adjacent-violators: non-decreasing fit of y (weights w)."""
    blocks = [[float(v), float(wt), 1] for v, wt in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            v1, w1, n1 = blocks[i]; v2, w2, n2 = blocks[i + 1]
            blocks[i] = [(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for v, _, n in blocks:
        out += [v] * n
    return np.array(out)


class HumanCurve:
    """Monotone map metric -> human rating (isotonic fit + piecewise-linear interpolation)."""

    def __init__(self, rows, key, sign):
        # rows: [(rating, metrics)] sorted by rating; sign=+1 if metric rises with rating
        self.r = np.array([r for r, _ in rows], float)
        y = np.array([m[key] for _, m in rows]) * sign
        self.y = isotonic(y, np.array([m["moves"] for _, m in rows], float))
        self.sign = sign

    def rating(self, value):
        v = value * self.sign
        ys, rs = self.y, self.r
        if v <= ys[0]:
            return float(rs[0]), "<" if v < ys[0] else ""
        if v >= ys[-1]:
            return float(rs[-1]), ">" if v > ys[-1] else ""
        # flat isotonic segments: interpolate over the unique values (rating = mean of the flat block)
        u, idx = np.unique(ys, return_inverse=True)
        ru = np.array([rs[idx == k].mean() for k in range(len(u))])
        return float(np.interp(v, u, ru)), ""


def _fmt(est):
    r, flag = est
    return f"{flag}{r:.0f}"


def cmd_report(a):
    hum = {}
    for f in a.human:
        hum.update(json.load(open(f)))
    bot = json.load(open(a.bot))
    rng = np.random.default_rng(0)
    H = sorted(((int(k.split()[1]), v) for k, v in hum.items()), key=lambda t: t[0])
    hm = [(r, metrics(g)) for r, g in H]
    curves = {k: HumanCurve(hm, k, s) for k, s in (("accuracy", 1), ("blunder", -1))}
    lines = ["# Bot rating calibration (monotone mapping)", "",
             f"Stockfish depth {a.depth}; contested moves only (|eval| <= {a.contested} cp); human moves with < 30 s "
             "on the clock skipped. Accuracy = Lichess move-accuracy formula; inaccuracy/mistake/blunder = drop in "
             "win% of >= 5 / 10 / 15 points.", "",
             "Human-equivalent rating: isotonic (monotone) fit of the human rows, piecewise-linear interpolation "
             "between them, no extrapolation ('<400' = weaker than the lowest human row). 90% bootstrap intervals "
             "resample both the human and the bot games.", "",
             "## Real Lichess games (2026-08, both players within ±75)", "",
             "| Human rating | games | moves | accuracy | ACPL | inacc/100 | mistakes/100 | blunders/100 |",
             "|---|---|---|---|---|---|---|---|"]
    for r, m in hm:
        lines.append(f"| {r} | {m['games']} | {m['moves']:,} | {m['accuracy']:.1f} | {m['acpl']:.0f} | "
                     f"{m['inaccuracy']:.1f} | {m['mistake']:.1f} | {m['blunder']:.1f} |")
    lines += ["", "Self-check (each human row mapped through the curve): " + ", ".join(
        f"{r}→{_fmt(curves['accuracy'].rating(m['accuracy']))}" for r, m in hm)]

    def boot(games, key):
        vals = []
        for _ in range(a.boots):
            hb = []
            for r, g in H:
                hb.append((r, metrics([g[i] for i in rng.integers(0, len(g), len(g))])))
            c = HumanCurve(hb, key, 1 if key == "accuracy" else -1)
            mm = metrics([games[i] for i in rng.integers(0, len(games), len(games))])
            vals.append(c.rating(mm[key])[0])
        return np.percentile(vals, [5, 95])

    lines += ["", "## Bot self-play (same setting on both sides)", "",
              "| Model input | temp | games | accuracy | blunders/100 | plays like (accuracy) | 90% CI | "
              "plays like (blunders) |", "|---|---|---|---|---|---|---|---|"]
    grid = []
    for k in sorted(bot, key=lambda k: (int(k[3:].split("@T")[0]), -float(k.split("@T")[1]))):
        r, t = int(k[3:].split("@T")[0]), float(k.split("@T")[1])
        m = metrics(bot[k])
        ea, eb = curves["accuracy"].rating(m["accuracy"]), curves["blunder"].rating(m["blunder"])
        ci = boot(bot[k], "accuracy")
        grid.append(dict(input=r, temp=t, est=ea[0], flag=ea[1]))
        lines.append(f"| {r} | {t} | {m['games']} | {m['accuracy']:.1f} | {m['blunder']:.1f} | **{_fmt(ea)}** | "
                     f"{ci[0]:.0f}–{ci[1]:.0f} | {_fmt(eb)} |")

    # calibration table: for each desired rating, per input interpolate the temperature that reaches it,
    # then pick the input whose temperature is closest to 1.0 (most human-like error mix).
    targets = list(range(a.table_lo, a.table_hi + 1, 50))
    table = []
    by_input = collections.defaultdict(list)
    for g in grid:
        if not g["flag"]:
            by_input[g["input"]].append((g["temp"], g["est"]))
    for d in targets:
        best = None
        for r, pts in by_input.items():
            pts = sorted(pts)  # by temp ascending -> est descending (lower temp = stronger)
            ts = np.array([p[0] for p in pts]); es = np.array([p[1] for p in pts])
            if len(pts) < 2 or not (es.min() <= d <= es.max()):
                continue
            order = np.argsort(es)
            t = float(np.interp(d, es[order], ts[order]))
            cand = (abs(1 - t), abs(r - d), r, round(t, 3))
            best = min(best, cand) if best else cand
        if best:
            table.append(dict(target=d, input=best[2], temp=best[3]))
    lines += ["", "## Calibration table (desired strength → model input + temperature)", "",
              "| Plays like | model input | temperature |", "|---|---|---|"]
    lines += [f"| {e['target']} | {e['input']} | {e['temp']:.2f} |" for e in table]
    missing = [d for d in targets if d not in {e['target'] for e in table}]
    if missing:
        lines.append(f"\nNot reachable within the measured grid: {missing}")
    json.dump(dict(note="desired human-equivalent rating -> model rating input + sampling temperature; "
                        "from scripts/calibrate.py report", table=table), open(a.table_out, "w"), indent=1)
    open(a.out, "w").write("\n".join(lines) + "\n")
    log("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("ladder"); c.add_argument("--model", required=True); c.add_argument("--out", required=True)
    c.add_argument("--ratings", default="500,700,900,1100,1300,1500,1700"); c.add_argument("--games", type=int, default=400)
    c.add_argument("--temp", type=float, default=1.0); c.add_argument("--max-plies", type=int, default=300)
    c.add_argument("--workers", type=int, default=os.cpu_count())
    c = sp.add_parser("selfplay"); c.add_argument("--model", required=True); c.add_argument("--out", required=True)
    c.add_argument("--ratings", default="600,900,1100,1300,1600"); c.add_argument("--temps", default="1.0,0.75")
    c.add_argument("--games", type=int, default=200); c.add_argument("--max-plies", type=int, default=160)
    c.add_argument("--workers", type=int, default=os.cpu_count())
    c = sp.add_parser("humans"); c.add_argument("--out", required=True); c.add_argument("--month", default="2026-08")
    c.add_argument("--ratings", default="600,900,1100,1300,1600"); c.add_argument("--window", type=int, default=75)
    c.add_argument("--games", type=int, default=200)
    c = sp.add_parser("analyze"); c.add_argument("--pgn", required=True); c.add_argument("--out", required=True)
    c.add_argument("--stockfish", default="stockfish"); c.add_argument("--depth", type=int, default=12)
    c.add_argument("--max-plies", type=int, default=160); c.add_argument("--contested", type=int, default=500)
    c.add_argument("--workers", type=int, default=os.cpu_count())
    c = sp.add_parser("report"); c.add_argument("--human", required=True, nargs="+"); c.add_argument("--bot", required=True)
    c.add_argument("--out", required=True); c.add_argument("--table-out", required=True)
    c.add_argument("--table-lo", type=int, default=400); c.add_argument("--table-hi", type=int, default=1600)
    c.add_argument("--boots", type=int, default=300)
    c.add_argument("--depth", type=int, default=12); c.add_argument("--contested", type=int, default=500)
    a = ap.parse_args()
    {"ladder": cmd_ladder, "selfplay": cmd_selfplay, "humans": cmd_humans, "analyze": cmd_analyze,
     "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
