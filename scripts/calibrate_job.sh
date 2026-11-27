#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# CPU pod job: rating calibration. Log /workspace/logs/calibrate.log (ends with JOB_EXIT); results in /workspace/results/calibration/
O=/workspace/results/calibration; mkdir -p $O /workspace/logs
{
  date
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq stockfish zstd >/dev/null
  pip install -q --break-system-packages chess numpy onnxruntime 2>/dev/null || pip install -q chess numpy onnxruntime
  SF=$(command -v stockfish || echo /usr/games/stockfish); $SF quit </dev/null | head -1
  C="python3 -u /root/hce0/scripts/calibrate.py"; M=/workspace/export/model.onnx
  $C humans --out $O/humans.pgn --games ${GAMES:-200} &
  HP=$!
  $C ladder --model $M --out $O/ladder.json --games ${LADDER_GAMES:-400} && \
  $C selfplay --model $M --out $O/bot.pgn --games ${GAMES:-200} && \
  $C analyze --pgn $O/bot.pgn --out $O/bot.json --stockfish $SF --depth ${DEPTH:-12} && \
  wait $HP && \
  $C analyze --pgn $O/humans.pgn --out $O/humans.json --stockfish $SF --depth ${DEPTH:-12} && \
  $C report --human $O/humans.json --bot $O/bot.json --ladder $O/ladder.json --out $O/report.md --depth ${DEPTH:-12}
  echo "JOB_EXIT $?"; date
} >> /workspace/logs/calibrate.log 2>&1
sleep infinity
