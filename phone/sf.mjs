// SPDX-License-Identifier: GPL-3.0-or-later
// Minimal UCI driver for the npm `stockfish` WASM build (spawned as a node child process).
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

export class Stockfish {
  constructor(flavor = process.env.HCE_SF_FLAVOR || 'lite-single') {
    const path = require('stockfish').findEngine(flavor);
    this.p = spawn(process.execPath, [path], { stdio: ['pipe', 'pipe', 'ignore'] });
    this.buf = '';
    this.waiters = [];
    this.lines = [];
    this.p.stdout.setEncoding('utf8');
    this.p.stdout.on('data', (d) => {
      this.buf += d;
      let i;
      while ((i = this.buf.indexOf('\n')) >= 0) {
        const line = this.buf.slice(0, i).trim();
        this.buf = this.buf.slice(i + 1);
        this.lines.push(line);
        for (const w of [...this.waiters]) {
          if (w.test(line)) {
            this.waiters.splice(this.waiters.indexOf(w), 1);
            w.resolve(this.lines.splice(0));
          }
        }
      }
    });
  }

  send(cmd) { this.p.stdin.write(cmd + '\n'); }

  until(prefix) {
    return new Promise((resolve) => this.waiters.push({ test: (l) => l.startsWith(prefix), resolve }));
  }

  async init(multipv = 3) {
    this.send('uci');
    await this.until('uciok');
    this.send(`setoption name MultiPV value ${multipv}`);
    this.send('isready');
    await this.until('readyok');
    this.lines = [];
  }

  /**
   * Search a FEN. -> { lines: [{uci, cp, mate, pv}], best } scores from side-to-move's view.
   * cp is always set (mate mapped to +-(10000 - plies)).
   */
  async analyse(fen, movetime = 300) {
    this.send(`position fen ${fen}`);
    this.send(`go movetime ${movetime}`);
    const out = await this.until('bestmove');
    const byPv = new Map();
    for (const l of out) {
      if (!l.startsWith('info') || !l.includes(' pv ')) continue;
      const mpv = Number((l.match(/ multipv (\d+)/) || [0, 1])[1]);
      const cpM = l.match(/ score cp (-?\d+)/);
      const mateM = l.match(/ score mate (-?\d+)/);
      const pv = l.split(' pv ')[1].trim().split(/\s+/);
      const mate = mateM ? Number(mateM[1]) : null;
      const cp = mate !== null ? Math.sign(mate || -1) * (10000 - Math.abs(mate)) : Number(cpM[1]);
      byPv.set(mpv, { uci: pv[0], cp, mate, pv });
    }
    const lines = [...byPv.entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1]);
    const best = out[out.length - 1].split(/\s+/)[1];
    return { lines, best };
  }

  quit() { try { this.send('quit'); } catch { /* ignore */ } setTimeout(() => this.p.kill(), 50).unref(); }
}

/** Lichess-style winning chances in [-1, 1] from centipawns. */
export const winningChances = (cp) => 2 / (1 + Math.exp(-0.00368208 * Math.max(-1000, Math.min(1000, cp)))) - 1;

export function fmtScore(l) {
  if (l.mate !== null) return l.mate > 0 ? `mate in ${l.mate}` : (l.mate === 0 ? 'mated' : `mated in ${-l.mate}`);
  return (l.cp >= 0 ? '+' : '') + (l.cp / 100).toFixed(2);
}
