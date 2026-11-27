#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Calibration v2: extra human rows (400/500/750/1450) + bot grid (inputs x temperatures) + monotone report.
# Needs v1 results (humans.json) in /workspace/results/calibration. Log: /workspace/logs/calibrate2.log (JOB_EXIT).
O=/workspace/results/calibration; mkdir -p $O /workspace/logs
{
  date
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq stockfish zstd >/dev/null
  pip install -q --break-system-packages chess numpy onnxruntime 2>/dev/null || pip install -q chess numpy onnxruntime
  SF=$(command -v stockfish || echo /usr/games/stockfish)
  C="python3 -u /root/hce0/scripts/calibrate.py"; M=/workspace/export/model.onnx; D=${DEPTH:-12}
  $C humans --out $O/humans_extra.pgn --ratings 400,500,750,1450 --games 200 &
  HP=$!
  $C selfplay --model $M --out $O/bot_grid.pgn --ratings 400,500,600,750,900,1100,1300,1600 \
      --temps 1.0,0.9,0.8,0.7 --games ${GAMES:-150} && \
  $C analyze --pgn $O/bot_grid.pgn --out $O/bot_grid.json --stockfish $SF --depth $D && \
  wait $HP && \
  $C analyze --pgn $O/humans_extra.pgn --out $O/humans_extra.json --stockfish $SF --depth $D && \
  $C report --human $O/humans.json $O/humans_extra.json --bot $O/bot_grid.json --out $O/report_v2.md \
      --table-out $O/calibration.json --depth $D
  echo "JOB_EXIT $?"; date
} >> /workspace/logs/calibrate2.log 2>&1
sleep infinity
