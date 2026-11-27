#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Run on a CPU pod. One pod per month, all writing to the shared volume:
#   MONTH=2026-10 bash scripts/prep_pod.sh            -> /workspace/data/train_2026-10
#   MONTH=2026-08 VAL=1 bash scripts/prep_pod.sh      -> /workspace/data/val
# Then (anywhere, once all are done):
#   python prep/merge.py --out /workspace/data/train /workspace/data/train_20*
# Env: PPB (positions per mover bucket per pod), BUDGET (seconds of streaming), WORKERS.
# Resumable: rerun the same command.
set -euo pipefail
: "${MONTH:?set MONTH=YYYY-MM}"
REPO=${REPO:-https://github.com/johann1472/human-chess-engine.git}
SRC=/root/hce   # code on container disk (each pod its own copy)
[ -d $SRC ] && git -C $SRC pull -q || git clone -q "$REPO" $SRC
command -v zstd >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd >/dev/null)
python3 -c "import chess, numpy" 2>/dev/null || pip install -q --break-system-packages chess numpy 2>/dev/null || pip install -q chess numpy
mkdir -p /workspace/logs
if [ "${VAL:-0}" = 1 ]; then OUT=/workspace/data/val; PPB=${PPB:-250000}; else OUT=/workspace/data/train_$MONTH; PPB=${PPB:-3400000}; fi
nohup python3 $SRC/prep/prepare.py --out $OUT --months $MONTH --positions-per-bucket $PPB \
    --time-budget ${BUDGET:-0} --workers ${WORKERS:-$(nproc)} > /workspace/logs/prep_$(basename $OUT).log 2>&1 &
echo "started -> /workspace/logs/prep_$(basename $OUT).log"
