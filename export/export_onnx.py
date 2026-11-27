#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Export best checkpoint -> ONNX, check parity, write test vectors, optional int8.

  python export/export_onnx.py --ckpt /workspace/checkpoints/best.pt \
      --val /workspace/data/val --out /workspace/export

Writes to --out:
  model.onnx            fp32, static shapes (batch 1), opset 17
                        inputs  planes [1,19,8,8] f32, ratings [1,2] f32 (mover, opponent Elo)
                        outputs policy [1,4168] f32 logits, value [1,3] f32 logits (L/D/W)
  model.int8.onnx       dynamic int8 quantisation (--int8)
  test_vectors.json     FEN + ratings -> top-5 legal moves/probs, value, nonzero plane indices
  export_report.json    parity + size + int8 accuracy
"""
import argparse
import json
import os
import random
import sys

import chess
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "train"))
from hce.encoding import NUM_PLANES, legal_policy, planes_from_board  # noqa: E402
from data import iterate_eval, load_manifest, split_rows  # noqa: E402
from model import HumanNet, decode_batch  # noqa: E402

SPECIAL_FENS = [
    chess.STARTING_FEN,
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",     # white ep capture
    "rnbqkbnr/pp1ppppp/8/8/2pPP3/8/PPP2PPP/RNBQKBNR b KQkq d3 0 3",      # black ep capture
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 4 8",
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R b Kq - 4 8",
    "8/2P5/8/8/8/k7/8/4K3 w - - 0 1",                                     # promotion
    "4k3/8/8/8/8/K7/2p5/1N6 b - - 0 1",                                   # black promo + capture
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",                              # back-rank mate
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",      # checkmated? (no moves)
]


def ort_session(path):
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def legal_probs(logits, board, temp=1.0):
    lp = legal_policy(board)
    if not lp:
        return []
    idx = np.array([i for i, _ in lp])
    x = logits[idx] / temp
    p = np.exp(x - x.max())
    p /= p.sum()
    order = np.argsort(-p)
    return [(lp[j][1].uci(), float(p[j])) for j in order]


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def selfplay_positions(sess, n, seed):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        r = [rng.choice(range(450, 1700, 50)), rng.choice(range(450, 1700, 50))]
        while not b.is_game_over() and b.ply() < 160:
            me, opp = (r[0], r[1]) if b.turn == chess.WHITE else (r[1], r[0])
            pol, _ = sess.run(None, {"planes": planes_from_board(b)[None].astype(np.float32),
                                     "ratings": np.array([[me, opp]], np.float32)})
            mv = legal_probs(pol[0], b)
            if rng.random() < 0.15:
                out.append(b.fen())
            moves, probs = zip(*mv)
            b.push_uci(rng.choices(moves, probs)[0])
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parity-positions", type=int, default=500)
    ap.add_argument("--vectors", type=int, default=60)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--int8-eval-positions", type=int, default=20000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu")
    model = HumanNet(**ck["config"])
    model.load_state_dict(ck["model"])
    model.eval()
    onnx_path = os.path.join(args.out, "model.onnx")
    ex_args = (torch.zeros(1, NUM_PLANES, 8, 8), torch.tensor([[650., 650.]]))
    try:
        torch.onnx.export(model, ex_args, onnx_path, input_names=["planes", "ratings"],
                          output_names=["policy", "value"], opset_version=17,
                          do_constant_folding=True, dynamo=False)
    except Exception as e:  # newer torch: fall back to the dynamo exporter
        print("legacy ONNX export failed, using dynamo exporter:", e, flush=True)
        prog = torch.onnx.export(model, ex_args, input_names=["planes", "ratings"],
                                 output_names=["policy", "value"], opset_version=18, dynamo=True)
        prog.save(onnx_path)
    report = dict(step=ck.get("step"), config=ck["config"],
                  onnx_bytes=os.path.getsize(onnx_path))
    sess = ort_session(onnx_path)

    # ---- parity on validation positions
    paths = [p for p, _ in load_manifest(args.val)[0]]
    rows = next(iterate_eval(paths, args.parity_positions, "cpu"))
    d = split_rows(rows)
    planes = decode_batch(d["board"], d["flags"], d["ep"])
    ratings = torch.stack([d["elo"], d["opp_elo"]], 1)
    with torch.no_grad():
        tp, tv = model(planes, ratings)
    maxdiff, argmax_same = 0.0, 0
    for i in range(len(rows)):
        op, ov = sess.run(None, {"planes": planes[i:i + 1].numpy(), "ratings": ratings[i:i + 1].numpy()})
        maxdiff = max(maxdiff, float(np.abs(op[0] - tp[i].numpy()).max()),
                      float(np.abs(ov[0] - tv[i].numpy()).max()))
        argmax_same += int(op[0].argmax() == tp[i].numpy().argmax())
    report["parity"] = dict(n=len(rows), max_abs_logit_diff=maxdiff, argmax_agree=argmax_same / len(rows))
    print("parity:", report["parity"], flush=True)

    # ---- test vectors
    fens = SPECIAL_FENS + selfplay_positions(sess, args.vectors, seed=7)
    rng = random.Random(3)
    vectors = []
    for fen in fens:
        b = chess.Board(fen)
        ratings_v = [rng.choice([450, 650, 800, 1000, 1250, 1500, 1700]), rng.choice([500, 900, 1400])]
        pl = planes_from_board(b)
        pol, val = sess.run(None, {"planes": pl[None].astype(np.float32),
                                   "ratings": np.array([ratings_v], np.float32)})
        mv = legal_probs(pol[0], b)
        vectors.append(dict(fen=fen, ratings=ratings_v,
                            planes_nonzero=[int(i) for i in np.flatnonzero(pl.reshape(-1))],
                            top=[[m, round(p, 6)] for m, p in mv[:5]],
                            legal_count=len(mv),
                            value=[round(float(x), 6) for x in softmax(val[0])]))
    json.dump(dict(policy_size=4168, num_planes=NUM_PLANES, vectors=vectors),
              open(os.path.join(args.out, "test_vectors.json"), "w"), indent=1)
    print(f"wrote {len(vectors)} test vectors", flush=True)

    # ---- int8
    if args.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q_path = os.path.join(args.out, "model.int8.onnx")
        quantize_dynamic(onnx_path, q_path, weight_type=QuantType.QInt8)
        qs = ort_session(q_path)
        n = hits_f = hits_q = agree = 0
        for rows in iterate_eval(paths, 1, "cpu", args.int8_eval_positions):
            d = split_rows(rows)
            feed = {"planes": decode_batch(d["board"], d["flags"], d["ep"]).numpy(),
                    "ratings": torch.stack([d["elo"], d["opp_elo"]], 1).numpy()}
            a = sess.run(None, feed)[0][0].argmax()
            b = qs.run(None, feed)[0][0].argmax()
            mv = int(d["move"][0])
            hits_f += a == mv; hits_q += b == mv; agree += a == b; n += 1
        report["int8"] = dict(bytes=os.path.getsize(q_path), n=n, top1_fp32=hits_f / n,
                              top1_int8=hits_q / n, argmax_agree=agree / n)
        print("int8:", report["int8"], flush=True)

    json.dump(report, open(os.path.join(args.out, "export_report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
