#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Match: our ONNX bot vs Maia (lc0 + maia-XXXX.pb.gz, 1 node), alternating colours.

  python scripts/match_maia.py --model /workspace/export/model.onnx --lc0 /root/lc0/build/release/lc0 \
      --weights /root/maia-1100.pb.gz --rating 1100 --games 50 --out /workspace/results/match_maia1100.pgn
"""
import argparse
import os
import random
import sys

import chess
import chess.engine
import chess.pgn
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hce.encoding import legal_policy, planes_from_board  # noqa: E402


def bot_move(sess, board, rating, opp, temp, rng):
    pol, _ = sess.run(None, {"planes": planes_from_board(board)[None].astype(np.float32),
                             "ratings": np.array([[rating, opp]], np.float32)})
    lp = legal_policy(board)
    x = np.array([pol[0][i] for i, _ in lp]) / temp
    p = np.exp(x - x.max())
    p /= p.sum()
    return lp[rng.choices(range(len(lp)), p)[0]][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lc0", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--rating", type=int, default=1100)
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    maia = chess.engine.SimpleEngine.popen_uci([args.lc0, f"--weights={args.weights}", "--threads=1"])
    rng = random.Random(1)
    score = {"bot": 0.0, "maia": 0.0}
    wdl = {"win": 0, "draw": 0, "loss": 0}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for g in range(args.games):
            bot_white = g % 2 == 0
            board = chess.Board()
            while not board.is_game_over(claim_draw=True) and board.ply() < args.max_plies:
                if (board.turn == chess.WHITE) == bot_white:
                    mv = bot_move(sess, board, args.rating, args.rating, args.temp, rng)
                else:
                    mv = maia.play(board, chess.engine.Limit(nodes=1)).move
                board.push(mv)
            res = board.result(claim_draw=True)
            if res == "*":
                res = "1/2-1/2"
            pts = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[res]
            bot_pts = pts if bot_white else 1 - pts
            score["bot"] += bot_pts
            score["maia"] += 1 - bot_pts
            wdl["win" if bot_pts == 1 else "loss" if bot_pts == 0 else "draw"] += 1
            game = chess.pgn.Game.from_board(board)
            game.headers.update(Event=f"bot@{args.rating} vs maia{args.rating}", Round=str(g + 1), Result=res,
                                White=f"bot{args.rating}" if bot_white else f"maia{args.rating}",
                                Black=f"maia{args.rating}" if bot_white else f"bot{args.rating}")
            print(game, file=f, end="\n\n", flush=True)
            print(f"game {g + 1}: bot {'white' if bot_white else 'black'} {res} ({board.ply()} plies) | "
                  f"bot {wdl['win']}W {wdl['draw']}D {wdl['loss']}L = {score['bot']}/{g + 1}", flush=True)
    maia.quit()
    s = score["bot"] / args.games
    elo = -400 * np.log10(1 / s - 1) if 0 < s < 1 else float("inf") * (1 if s else -1)
    print(f"FINAL bot@{args.rating} vs maia{args.rating}: {wdl['win']}W {wdl['draw']}D {wdl['loss']}L, "
          f"score {score['bot']}/{args.games} ({s:.0%}), Elo diff {elo:+.0f}")


if __name__ == "__main__":
    main()
