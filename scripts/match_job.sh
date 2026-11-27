#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# CPU pod job: build lc0, fetch Maia weights, play the match. Log: /workspace/logs/match.log (ends with JOB_EXIT).
R=${RATING:-1100}
{
  date
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git meson ninja-build g++ libopenblas-dev zlib1g-dev python3-pip >/dev/null
  pip install -q --break-system-packages chess numpy onnxruntime 2>/dev/null || pip install -q chess numpy onnxruntime
  git clone -q --depth 1 -b release/0.31 --recurse-submodules https://github.com/LeelaChessZero/lc0 /root/lc0 && cd /root/lc0 && ./build.sh >/root/lc0_build.log 2>&1; tail -3 /root/lc0_build.log
  W=/root/maia-$R.pb.gz
  curl -sSfL -o $W https://github.com/CSSLab/maia-chess/releases/download/v1.0/maia-$R.pb.gz || \
    curl -sSfL -o $W https://raw.githubusercontent.com/CSSLab/maia-chess/master/model_files/$R/maia-$R.pb.gz
  ls -la $W /root/lc0/build/release/lc0
  python3 -u /root/hce0/scripts/match_maia.py --model /workspace/export/model.onnx --lc0 /root/lc0/build/release/lc0 \
      --weights $W --rating $R --games ${GAMES:-50} --out /workspace/results/match_maia$R.pgn
  echo "JOB_EXIT $?"; date
} >> /workspace/logs/match.log 2>&1
sleep infinity
