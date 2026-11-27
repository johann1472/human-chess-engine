#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# GPU job: balanced 120M subset -> in-GPU-memory training (smoke test first) -> eval -> export.
# Started as the pod's command; log: /workspace/logs/train_$RUN.log, ends with JOB_EXIT <code>.
set -o pipefail
RUN=${RUN:-run1}
L=/workspace/logs/train_$RUN.log
mkdir -p /workspace/logs /workspace/results /workspace/export
{
  date; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  pip install -q chess onnx onnxruntime onnxscript 2>&1 | tail -1
  rm -rf /root/hce && git clone -q https://github.com/johann1472/human-chess-engine /root/hce && cd /root/hce
  CK=/workspace/checkpoints/$RUN
  python -u train/train_gpu.py --train /workspace/data/train --val /workspace/data/val --ckpt-dir $CK \
      --subset-size ${SUBSET:-120000000} --batch ${BATCH:-16384} --compile --smoke \
      --max-eta-min ${MAX_ETA:-20} ${TRAIN_EXTRA:-} && \
  python -u train/evaluate.py --ckpt $CK/final.pt --val /workspace/data/val --out /workspace/results/eval_$RUN.json && \
  python -u export/export_onnx.py --ckpt $CK/final.pt --val /workspace/data/val --out /workspace/export --int8
  echo "JOB_EXIT $?"; date
} >> $L 2>&1
sleep infinity
