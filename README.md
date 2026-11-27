# human-chess-engine

A small neural network that plays chess **like a human of a given rating** (Maia-2 style, 400–1600 Lichess).
The rating is an input, so one model covers the whole range and the difficulty can change mid-game.
It runs on an Android phone (Node + `onnxruntime-web` WASM, no GPU) and plugs into a chat companion's chess script.

| Path | What it does |
|---|---|
| `hce/encoding.py` | Position/move encoding shared by everything (the JS port mirrors it) |
| `prep/prepare.py` | Lichess `.pgn.zst` stream → filtered, rating-balanced 43-byte/position numpy shards |
| `train/model.py` | Residual CNN (10×128 default) with FiLM rating conditioning, policy + WDL value heads |
| `train/train.py` | bf16 AdamW cosine training, shard-buffer loader, auto-resume |
| `train/evaluate.py` | top-1/top-3 per rating bucket, conditioning checks, summary table |
| `export/export_onnx.py` | ONNX (opset 17, static shapes), PyTorch↔ONNX parity, JS test vectors, int8 |
| `phone/` | `engine.mjs`, `sf.mjs`, `hce-commands.mjs`, `chess.mjs`, `check_vectors.mjs`, `SKILL.md` |
| `scripts/` | one-shot setup + `nohup` launch scripts for the CPU and GPU pods |

## Data format

One position = 43 bytes (`hce.encoding.RECORD_DTYPE`): 64 squares as 4-bit piece codes from the mover's view
(board mirrored when Black moves), castling bits, side-to-move bit, legal-en-passant file, played move as a
policy index (`from*64+to`, plus 72 under-promotion slots → 4168), mover and opponent Elo, result
(loss/draw/win from the mover's view) and remaining clock. ~250M positions ≈ 11 GB.

Filters: both players 400–1700, base time ≥ 180 s (no bullet, no correspondence), no abandoned games,
≥ 10 plies, positions where the mover had < 30 s left are dropped. Games are capped per 100-Elo bucket
(game average rating) so all levels are equally represented. Validation = a different month.

## Phase 1: data (CPU pod, EU-RO-1, volume `qlu1oicliv` at /workspace)

Create a CPU pod (16 vCPU / 32 GB, 20 GB container disk) in the volume's datacenter, then on the pod:

```bash
git clone https://github.com/johann1472/human-chess-engine.git /workspace/human-chess-engine
MONTH=2026-10 PPB=1700000 BUDGET=360 bash /workspace/human-chess-engine/scripts/prep_pod.sh
tail -f /workspace/logs/prep.log                                 # ends with PREP_DONE
cat /workspace/data/train/manifest.json | head -60               # per-bucket stats
```

Knobs: `MONTH`, `VAL=1`, `PPB` (positions per mover bucket), `BUDGET` (seconds of streaming). One pod per month, then `python prep/merge.py --out /workspace/data/train /workspace/data/train_20*`.
Balancing is per mover-rating bucket (positions), since 400-499 players are rare (~2M positions per month).

## Phase 2: training (GPU pod, CUDA ≥ 12.8)

RTX 5090 → RTX PRO 6000 → A100, RunPod PyTorch image, 30 GB container disk, volume at /workspace.

```bash
git clone https://github.com/johann1472/human-chess-engine.git /workspace/human-chess-engine
cd /workspace/human-chess-engine
SMOKE=1 bash scripts/train_pod.sh            # 300 steps, prints pos/s
bash scripts/train_pod.sh                     # nohup: train → evaluate → export; resumable
tail -f /workspace/logs/train.log             # ends with TRAIN_DONE
```

`COMPILE=1` enables `torch.compile`; `TRAIN_ARGS="--epochs 1 --blocks 8"` passes extra options.
Checkpoints: `/workspace/checkpoints/{last,best}.pt`; rerunning the script resumes from `last.pt`.
Results: `/workspace/results/eval.{json,txt}`.

## Phase 3: export

Runs automatically at the end of `train_pod.sh`; manual:

```bash
python export/export_onnx.py --ckpt /workspace/checkpoints/best.pt --val /workspace/data/val \
    --out /workspace/export --int8
```

Produces `model.onnx`, `model.int8.onnx`, `test_vectors.json`, `export_report.json` (parity, sizes, int8 accuracy).

## Phase 4: phone (RikkaHub workspace, Alpine, Node 24)

1. Get the files onto the phone (Termux):
   ```bash
   # on the pod
   cd /workspace/export && runpodctl send model.onnx      # prints a one-time code
   runpodctl send test_vectors.json
   # in Termux
   cd ~/storage/downloads && runpodctl receive <code>
   ```
2. In RikkaHub → workspace → Files tab, import into `/workspace/chess/`:
   `model.onnx`, `test_vectors.json`, and from this repo's `phone/`: `engine.mjs`, `sf.mjs`,
   `hce-commands.mjs`, `chess.mjs`, `check_vectors.mjs`, `package.json`.
3. In the workspace terminal:
   ```bash
   cd /workspace/chess && npm install          # chess.js, onnxruntime-web, stockfish
   node check_vectors.mjs                      # must say N/N vectors match + timing
   node chess.mjs new white && node chess.mjs move e4 && node chess.mjs bot
   ```
4. Replace the RikkaHub skill text with `phone/SKILL.md`.

Commands: `bot [rating] [temperature]` (default 650 / 1.0, picks and plays the move, prints top-5
candidates + material), `rating <n>` (`rating <n> me` sets your own rating), `explain [move]`.

Environment knobs: `HCE_MODEL` (model path), `HCE_THREADS` (WASM threads, default 1),
`HCE_SF_MS` (Stockfish time per search in `explain`, default 300), `CHESS_DIR` (where game.json lives).

## License

This repository uses a different license for each part:

| Part | License | File |
|---|---|---|
| Source code (Python, JavaScript, shell scripts) | GPL-3.0-or-later | [LICENSE](LICENSE) |
| Model weights (`model.onnx`, `model.int8.onnx`, `*.pt` checkpoints) | CC BY-SA 4.0 | [LICENSE-WEIGHTS](LICENSE-WEIGHTS) |
| Training data | CC0 (Lichess open database, [database.lichess.org](https://database.lichess.org)) | — |

- **Code:** you may use, modify and redistribute it under the GNU GPL v3 or any later version. Every
  source file carries an `SPDX-License-Identifier: GPL-3.0-or-later` header.
- **Weights:** you may use, share and adapt them, including commercially, as long as you give credit
  and share adapted weights (e.g. fine-tuned or quantised) under CC BY-SA 4.0. See LICENSE-WEIGHTS
  for the attribution text.
- **Data:** the games come from the Lichess open database, which Lichess releases under CC0
  (public domain dedication). No data files are included in this repository; `prep/prepare.py`
  downloads and processes them.
