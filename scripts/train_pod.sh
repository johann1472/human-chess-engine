#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Run on the GPU pod (RunPod PyTorch image with CUDA >= 12.8).
#   SMOKE=1 bash scripts/train_pod.sh   -> 300-step smoke test (foreground)
#   bash scripts/train_pod.sh           -> full training + eval + export with nohup (resumable)
set -euo pipefail
REPO=${REPO:-https://github.com/johann1472/human-chess-engine.git}
cd /workspace
[ -d human-chess-engine ] && git -C human-chess-engine pull -q || git clone -q "$REPO"
pip install -q chess onnx onnxruntime onnxscript 2>&1 | tail -1 || true
cd /workspace/human-chess-engine
mkdir -p /workspace/logs /workspace/results /workspace/export
COMMON="--train /workspace/data/train --val /workspace/data/val ${TRAIN_ARGS:-}"
if [ "${SMOKE:-0}" = 1 ]; then
  python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
  rm -rf /workspace/checkpoints_smoke
  python train/train.py $COMMON --ckpt-dir /workspace/checkpoints_smoke --max-steps 300 \
      --eval-every 300 --eval-positions 50000 --buffer-shards 8 ${COMPILE:+--compile}
  exit
fi
nohup bash -c "
  python train/train.py $COMMON --ckpt-dir /workspace/checkpoints ${COMPILE:+--compile} &&
  python train/evaluate.py --ckpt /workspace/checkpoints/best.pt --val /workspace/data/val \
      --out /workspace/results/eval.json &&
  python export/export_onnx.py --ckpt /workspace/checkpoints/best.pt --val /workspace/data/val \
      --out /workspace/export --int8 &&
  echo TRAIN_DONE" >> /workspace/logs/train.log 2>&1 &
echo "started; tail -f /workspace/logs/train.log"
