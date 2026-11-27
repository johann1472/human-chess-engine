// SPDX-License-Identifier: GPL-3.0-or-later
// Verify the JS port against Python: node check_vectors.mjs [model.onnx] [test_vectors.json]
import { readFileSync } from 'node:fs';
import { Chess } from 'chess.js';
import { HumanEngine, encode } from './engine.mjs';

const modelPath = process.argv[2] || new URL('./model.onnx', import.meta.url).pathname;
const vecPath = process.argv[3] || new URL('./test_vectors.json', import.meta.url).pathname;
const { vectors } = JSON.parse(readFileSync(vecPath, 'utf8'));

let t0 = performance.now();
const eng = await HumanEngine.load(modelPath);
const loadMs = performance.now() - t0;

let fails = 0, maxP = 0, maxV = 0;
const times = [];
for (const v of vectors) {
  const c = new Chess(v.fen);
  const nz = [];
  encode(c).forEach((x, i) => { if (x) nz.push(i); });
  const planesOk = nz.length === v.planes_nonzero.length && nz.every((x, i) => x === v.planes_nonzero[i]);
  t0 = performance.now();
  const a = await eng.analyze(c, { rating: v.ratings[0], oppRating: v.ratings[1] });
  times.push(performance.now() - t0);
  let ok = planesOk && a.moves.length === v.legal_count;
  v.top.forEach(([uci, p], i) => {
    const m = a.moves.find((x) => x.uci === uci);
    const d = m ? Math.abs(m.p - p) : 1;
    maxP = Math.max(maxP, d);
    // order may legitimately swap only when probabilities are (near) tied
    if (d > 1e-3 || (a.moves[i].uci !== uci && Math.abs(a.moves[i].p - p) > 1e-4)) ok = false;
  });
  v.value.forEach((x, i) => { maxV = Math.max(maxV, Math.abs(x - a.wdl[i])); });
  if (maxV > 1e-3) ok = false;
  if (!ok) {
    fails++;
    console.log('MISMATCH', v.fen, { planesOk, legal: [a.moves.length, v.legal_count],
      py: v.top.slice(0, 3), js: a.moves.slice(0, 3).map((m) => [m.uci, +m.p.toFixed(6)]) });
  }
}
times.sort((a, b) => a - b);
console.log(`${vectors.length - fails}/${vectors.length} vectors match | max |dp| ${maxP.toExponential(2)} ` +
  `max |dv| ${maxV.toExponential(2)}`);
console.log(`model load ${loadMs.toFixed(0)} ms | inference median ${times[times.length >> 1].toFixed(1)} ms, ` +
  `p90 ${times[Math.floor(times.length * 0.9)].toFixed(1)} ms`);
process.exit(fails ? 1 : 0);
