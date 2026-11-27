// SPDX-License-Identifier: GPL-3.0-or-later
// Human-like move prediction with the exported ONNX model (onnxruntime-web / WASM).
// Encoding mirrors hce/encoding.py exactly - see that file for the layout.
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';

const HERE = dirname(fileURLToPath(import.meta.url));
export const NUM_PLANES = 19;
export const POLICY_SIZE = 4168;
const PIECE = { p: 1, n: 2, b: 3, r: 4, q: 5, k: 6 };
const UNDER = { n: 0, b: 1, r: 2 };

const sqIndex = (s) => (s.charCodeAt(1) - 49) * 8 + (s.charCodeAt(0) - 97);

/** chess.js instance -> Float32Array(19*64), mover's perspective. */
export function encode(chess, legal = chess.moves({ verbose: true })) {
  const x = new Float32Array(NUM_PLANES * 64);
  const us = chess.turn();
  const them = us === 'w' ? 'b' : 'w';
  const flip = us === 'b' ? 56 : 0;
  const rows = chess.board(); // rows[0] = rank 8
  for (let r = 0; r < 8; r++) {
    for (let f = 0; f < 8; f++) {
      const p = rows[r][f];
      if (!p) continue;
      const sq = ((7 - r) * 8 + f) ^ flip;
      const code = PIECE[p.type] + (p.color === us ? 0 : 6);
      x[(code - 1) * 64 + sq] = 1;
    }
  }
  const cu = chess.getCastlingRights(us);
  const ct = chess.getCastlingRights(them);
  [cu.k, cu.q, ct.k, ct.q].forEach((on, i) => { if (on) x.fill(1, (12 + i) * 64, (13 + i) * 64); });
  const ep = legal.find((m) => m.flags.includes('e'));
  if (ep) x[16 * 64 + 40 + (ep.to.charCodeAt(0) - 97)] = 1;
  if (us === 'b') x.fill(1, 17 * 64, 18 * 64);
  x.fill(1, 18 * 64, 19 * 64);
  return x;
}

/** chess.js verbose move -> policy index (mover's perspective). */
export function moveIndex(m, turn) {
  const flip = turn === 'b' ? 56 : 0;
  const f = sqIndex(m.from) ^ flip;
  const t = sqIndex(m.to) ^ flip;
  if (m.promotion && m.promotion !== 'q') {
    const ff = f & 7, tf = t & 7;
    return 4096 + (ff * 3 + (tf - ff + 1)) * 3 + UNDER[m.promotion];
  }
  return f * 64 + t;
}

function softmax(xs) {
  const mx = Math.max(...xs);
  const e = xs.map((v) => Math.exp(v - mx));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

// Deterministic stand-in for the ONNX session (HCE_MODEL=mock): pseudo-random logits from the planes.
class MockSession {
  async run({ planes, ratings }) {
    let h = 2166136261;
    for (let i = 0; i < planes.data.length; i++) if (planes.data[i]) h = Math.imul(h ^ i, 16777619);
    h ^= ratings.data[0] | 0;
    const policy = new Float32Array(POLICY_SIZE);
    for (let i = 0; i < POLICY_SIZE; i++) { h = Math.imul(h ^ (h >>> 13), 1274126177); policy[i] = ((h >>> 0) % 1000) / 250; }
    return { policy: { data: policy }, value: { data: Float32Array.from([0.2, 0.1, ((h >>> 0) % 100) / 50]) } };
  }
}

export class HumanEngine {
  static async load(modelPath = process.env.HCE_MODEL || join(HERE, 'model.onnx')) {
    ort.env.wasm.numThreads = Number(process.env.HCE_THREADS || 1);
    ort.env.logLevel = 'error';
    if (modelPath === 'mock') return new HumanEngine(new MockSession()); // for testing without a model
    const session = await ort.InferenceSession.create(readFileSync(modelPath), {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    return new HumanEngine(session);
  }

  constructor(session) { this.session = session; }

  /** Raw forward pass: -> { policy: Float32Array(4168), wdl: [loss, draw, win] } (mover's view) */
  async forward(chess, rating, oppRating, legal) {
    const planes = encode(chess, legal);
    const out = await this.session.run({
      planes: new ort.Tensor('float32', planes, [1, NUM_PLANES, 8, 8]),
      ratings: new ort.Tensor('float32', Float32Array.from([rating, oppRating]), [1, 2]),
    });
    return { policy: out.policy.data, wdl: softmax(Array.from(out.value.data)) };
  }

  /**
   * Legal moves with probabilities for the side to move.
   * -> { moves: [{san, uci, p}] sorted desc, wdl, win }  win = P(win) + P(draw)/2
   */
  async analyze(chess, { rating = 650, oppRating = 650, temperature = 1.0 } = {}) {
    const legal = chess.moves({ verbose: true });
    const { policy, wdl } = await this.forward(chess, rating, oppRating, legal);
    const t = Math.max(temperature, 1e-3);
    const turn = chess.turn();
    const probs = legal.length ? softmax(legal.map((m) => policy[moveIndex(m, turn)] / t)) : [];
    const moves = legal.map((m, i) => ({
      san: m.san, uci: m.from + m.to + (m.promotion || ''), p: probs[i],
    })).sort((a, b) => b.p - a.p);
    return { moves, wdl, win: wdl[2] + wdl[1] / 2 };
  }

  /** Sample a move. -> { move: {san, uci, p}, moves, wdl, win } */
  async pick(chess, opts = {}, rng = Math.random) {
    const a = await this.analyze(chess, opts);
    let r = rng();
    let move = a.moves[a.moves.length - 1];
    for (const m of a.moves) { r -= m.p; if (r <= 0) { move = m; break; } }
    return { move, ...a };
  }
}
