# Bot rating calibration

Stockfish depth 12; contested moves only (|eval| <= 500 cp); human moves with < 30 s on the clock skipped. Accuracy = Lichess move-accuracy formula; inaccuracy/mistake/blunder = drop in win% of >= 5 / 10 / 15 points.

## Real Lichess games (2026-08, both players within the window)

| Human rating | games | moves | accuracy | ACPL | inacc/100 | mistakes/100 | blunders/100 |
|---|---|---|---|---|---|---|---|
| 600 | 200 | 5,526 | 75.4 | 121 | 16.2 | 7.8 | 18.6 |
| 900 | 200 | 7,664 | 81.3 | 84 | 15.0 | 6.8 | 11.8 |
| 1100 | 200 | 7,958 | 82.7 | 73 | 14.5 | 6.4 | 9.8 |
| 1300 | 200 | 9,060 | 84.2 | 65 | 13.5 | 5.9 | 8.1 |
| 1600 | 200 | 10,159 | 85.6 | 56 | 13.2 | 5.3 | 6.6 |

## Bot self-play (same setting on both sides) vs the human curve

Human-equivalent rating = the rating at which real players show the same accuracy (linear fit through the human rows above), 90% bootstrap interval over games.

| Bot setting | temp | games | accuracy | ACPL | blunders/100 | human-equivalent (accuracy) | human-equivalent (blunders) |
|---|---|---|---|---|---|---|---|
| 600 | 1.0 | 200 | 74.9 | 130 | 19.4 | **394** (317–480) | 376 (284–485) |
| 600 | 0.75 | 200 | 80.0 | 99 | 14.4 | **917** (843–980) | 811 (729–882) |
| 900 | 0.75 | 200 | 83.6 | 74 | 9.6 | **1279** (1211–1345) | 1220 (1163–1281) |
| 900 | 1.0 | 200 | 79.9 | 95 | 13.5 | **901** (824–959) | 880 (796–947) |
| 1100 | 1.0 | 200 | 81.8 | 82 | 11.2 | **1097** (1036–1158) | 1079 (1016–1142) |
| 1100 | 0.75 | 200 | 84.9 | 67 | 8.6 | **1409** (1358–1462) | 1302 (1251–1355) |
| 1300 | 1.0 | 200 | 83.5 | 75 | 9.6 | **1263** (1221–1314) | 1216 (1171–1270) |
| 1600 | 1.0 | 200 | 83.8 | 70 | 9.3 | **1300** (1251–1351) | 1243 (1192–1296) |
| 1300 | 0.75 | 200 | 85.6 | 62 | 7.7 | **1478** (1437–1520) | 1378 (1330–1423) |
| 1600 | 0.75 | 200 | 86.0 | 58 | 7.2 | **1519** (1464–1574) | 1425 (1383–1470) |

## Ladder (bot vs bot, temp 1.0): relative strength of the settings

Elo fitted from all games, anchored at setting 1100 = 1100. A perfectly calibrated scale gives measured ≈ setting.

| Setting | measured Elo | Δ to setting |
|---|---|---|
| 500 | 744 | +244 |
| 700 | 863 | +163 |
| 900 | 987 | +87 |
| 1100 | 1100 | +0 |
| 1300 | 1149 | -151 |
| 1500 | 1150 | -350 |
| 1700 | 1205 | -495 |

| Pair | games | score of higher setting | Elo diff (95% CI) | nominal diff |
|---|---|---|---|---|
| 700 vs 500 | 400 | 70% | +143 (+107 to +182) | +200 |
| 900 vs 500 | 200 | 74% | +184 (+132 to +244) | +400 |
| 900 vs 700 | 400 | 70% | +147 (+111 to +186) | +200 |
| 1100 vs 700 | 200 | 80% | +241 (+186 to +309) | +400 |
| 1100 vs 900 | 400 | 65% | +106 (+71 to +143) | +200 |
| 1300 vs 900 | 200 | 74% | +177 (+126 to +237) | +400 |
| 1300 vs 1100 | 400 | 56% | +45 (+11 to +80) | +200 |
| 1500 vs 1100 | 200 | 56% | +45 (-3 to +95) | +400 |
| 1500 vs 1300 | 400 | 45% | -33 (-68 to +1) | +200 |
| 1700 vs 1300 | 200 | 69% | +137 (+87 to +192) | +400 |
| 1700 vs 1500 | 400 | 52% | +17 (-17 to +52) | +200 |
