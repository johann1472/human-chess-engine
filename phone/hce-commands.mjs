// SPDX-License-Identifier: GPL-3.0-or-later
// bot / rating / explain commands. Used by chess.mjs; kept separate so it can be
// dropped into an existing chess.mjs with a few lines (see README "Phone integration").
import { Chess } from 'chess.js';
import { HumanEngine } from './engine.mjs';
import { Stockfish, fmtScore, winningChances } from './sf.mjs';

export const DEFAULT_BOT_RATING = 650;
const VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
const NAME = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' };
const SIDE = { w: 'White', b: 'Black' };
const pct = (p) => (p >= 0.995 ? '>99%' : p < 0.005 ? '<1%' : `${Math.round(p * 100)}%`);

let enginePromise = null;
export const getEngine = () => (enginePromise ||= HumanEngine.load());

/** Material balance from White's view, e.g. "White +2" / "equal". */
export function material(chess) {
  let d = 0;
  for (const row of chess.board()) for (const p of row) if (p) d += (p.color === 'w' ? 1 : -1) * VAL[p.type];
  return d === 0 ? 'equal' : `${d > 0 ? 'White' : 'Black'} +${Math.abs(d)}`;
}

/** Pieces of `color` attacked by the opponent and not defended. */
export function hanging(chess, color) {
  const opp = color === 'w' ? 'b' : 'w';
  const out = [];
  for (const row of chess.board()) {
    for (const p of row) {
      if (!p || p.color !== color || p.type === 'k') continue;
      if (chess.isAttacked(p.square, opp) && !chess.isAttacked(p.square, color)) out.push(`${NAME[p.type]} ${p.square}`);
    }
  }
  return out;
}

function ratingsFor(state, moverColor) {
  const bot = state.botRating ?? DEFAULT_BOT_RATING;
  const user = state.userRating ?? bot;
  const moverIsBot = state.botColor ? state.botColor === moverColor : true;
  return moverIsBot ? [bot, user] : [user, bot];
}

/**
 * Pick the bot's move for the side to move. Does NOT play it; returns {san, text}.
 * state: game.json object ({botRating, userRating, botColor, ...}) - updated in place.
 */
export async function bot(chess, state, ratingArg, tempArg) {
  if (chess.isGameOver()) return { san: null, text: 'Game is over - no move to make.' };
  if (ratingArg !== undefined && ratingArg !== '') state.botRating = clampRating(ratingArg);
  state.botRating ??= DEFAULT_BOT_RATING;
  state.botColor ??= chess.turn();
  const temperature = tempArg !== undefined && tempArg !== '' ? Number(tempArg) : (state.botTemperature ?? 1.0);
  if (!(temperature >= 0)) throw new Error('temperature must be a number >= 0');
  state.botTemperature = temperature;
  const eng = await getEngine();
  const [rating, oppRating] = ratingsFor(state, chess.turn());
  const r = await eng.pick(chess, { rating, oppRating, temperature });
  const top = r.moves.slice(0, 5).map((m) => `${m.san} ${pct(m.p)}`).join(', ');
  const after = new Chess(chess.fen());
  after.move(r.move.san);
  // bot's win chance after its move (value head, from the user's side to move)
  let botWin;
  if (after.isCheckmate()) botWin = 1;
  else if (after.isDraw()) botWin = 0.5;
  else botWin = 1 - (await eng.analyze(after, { rating: oppRating, oppRating: rating })).win;
  const text = [
    `Bot (${rating}, temp ${temperature}) plays: ${r.move.san}  [${pct(r.move.p)} of ${rating}s would]`,
    `Top 5: ${top}`,
    `Material after move: ${material(after)}`,
    `Bot win chance: ${pct(botWin)} (user ${pct(1 - botWin)})`,
  ].join('\n');
  return { san: r.move.san, text };
}

export function clampRating(v) {
  const n = Math.round(Number(v));
  if (!Number.isFinite(n)) throw new Error(`bad rating: ${v}`);
  return Math.max(400, Math.min(1700, n));
}

export function setRating(state, v, who = 'bot') {
  const n = clampRating(v);
  if (who === 'me' || who === 'user') state.userRating = n; else state.botRating = n;
  return `${who === 'me' || who === 'user' ? 'Your' : 'Bot'} rating set to ${n}` +
    (Number(v) !== n ? ' (model range is 400-1700)' : '');
}

/**
 * Grounded facts about one move.
 * history: verbose move list of the game (chess.history({verbose:true}) or rebuilt);
 * moveArg: SAN/UCI of a move in the CURRENT position; if absent, explains the last move played.
 */
export async function explain(chess, state, moveArg, { movetime = Number(process.env.HCE_SF_MS || 300) } = {}) {
  const t0 = performance.now();
  let before;
  let move;
  if (moveArg) {
    before = new Chess(chess.fen());
    const probe = new Chess(chess.fen());
    try {
      move = probe.move(normalizeMove(moveArg));
    } catch {
      return `"${moveArg}" is not a legal move here. Legal: ${chess.moves().join(' ')}`;
    }
  } else {
    const hist = chess.history({ verbose: true });
    if (!hist.length) return 'No move has been played yet.';
    move = hist[hist.length - 1];
    before = new Chess(move.before);
  }
  const mover = before.turn();
  const after = new Chess(before.fen());
  after.move(move.san);

  // Stockfish runs in its own process -> start it first, in parallel with the network.
  const sf = new Stockfish();
  const sfBefore = sf.init(3).then(() => sf.analyse(before.fen(), movetime));

  const eng = await getEngine();
  const [rating, oppRating] = ratingsFor(state, mover);
  const a = await eng.analyze(before, { rating, oppRating });
  const mine = a.moves.find((m) => m.san === move.san);
  const myLevel = state.userRating ?? DEFAULT_BOT_RATING;
  const compare = [];
  for (const r of [myLevel, 1000, 1500]) {
    const x = await eng.analyze(before, { rating: r, oppRating: r });
    compare.push(`${r}: ${x.moves[0].san} (${pct(x.moves[0].p)})${x.moves[0].san === move.san ? ' =' : ''}`);
  }
  const winBefore = a.win;
  let winAfter;
  if (after.isCheckmate()) winAfter = 1;
  else if (after.isDraw() || after.isStalemate()) winAfter = 0.5;
  else winAfter = 1 - (await eng.analyze(after, { rating: oppRating, oppRating: rating })).win;

  // board facts
  const facts = [];
  if (move.captured) facts.push(`captures ${NAME[move.captured]} on ${move.to}`);
  if (move.promotion) facts.push(`promotes to ${NAME[move.promotion]}`);
  if (move.san.includes('O-O')) facts.push('castles');
  if (after.isCheckmate()) facts.push('CHECKMATE');
  else if (after.inCheck()) facts.push('gives check');
  const hangMine = hanging(after, mover);
  const hangTheirs = hanging(after, mover === 'w' ? 'b' : 'w');
  facts.push(`${SIDE[mover]} pieces hanging after: ${hangMine.join(', ') || 'none'}`);
  facts.push(`${SIDE[mover === 'w' ? 'b' : 'w']} pieces hanging after: ${hangTheirs.join(', ') || 'none'}`);
  facts.push(`material ${material(before)} -> ${material(after)}`);

  // stockfish
  let sfText;
  try {
    const sb = await sfBefore;
    const uci = move.from + move.to + (move.promotion || '');
    const best = sb.lines[0];
    let cpAfter;
    const same = sb.lines.find((l) => l.uci === uci);
    if (same) cpAfter = same.cp;
    else if (after.isCheckmate()) cpAfter = 10000;
    else if (after.isDraw() || after.isStalemate()) cpAfter = 0;
    else {
      const sa = await sf.analyse(after.fen(), movetime);
      cpAfter = -sa.lines[0].cp;
    }
    const loss = winningChances(best.cp) - winningChances(cpAfter);
    const label = uci === best.uci ? 'best' : loss >= 0.3 ? 'blunder' : loss >= 0.2 ? 'mistake'
      : loss >= 0.1 ? 'inaccuracy' : 'good';
    const top = sb.lines.map((l) => `${uciToSan(before, l.uci)} ${fmtScore(l)}`).join(', ');
    const cpTxt = (cp) => (Math.abs(cp) >= 9000 ? (cp > 0 ? 'winning (mate)' : 'losing (mate)')
      : (cp >= 0 ? '+' : '') + (cp / 100).toFixed(2));
    sfText = `Stockfish (${SIDE[mover]}'s view): top ${top} | eval before ${cpTxt(best.cp)} -> after ${cpTxt(cpAfter)} | label: ${label}`;
  } catch (e) {
    sfText = `Stockfish: unavailable (${e.message})`;
  } finally {
    sf.quit();
  }

  // name both sides explicitly; win values are from the mover's view
  const moverIsBot = (state.botColor ?? mover) === mover;
  const winLine = (w) => (moverIsBot ? `bot ${pct(w)} (user ${pct(1 - w)})` : `bot ${pct(1 - w)} (user ${pct(w)})`);
  const moveNo = `${Math.ceil(before.moveNumber())}${mover === 'w' ? '.' : '...'}`;
  return [
    `Explain ${moveNo} ${move.san} (${SIDE[mover]} = ${moverIsBot ? 'bot' : 'user'}, human model at ${rating} vs ${oppRating})`,
    `Human: ${a.moves.slice(0, 5).map((m) => `${m.san} ${pct(m.p)}`).join(', ')} | ${move.san} played by ~${pct(mine ? mine.p : 0)} of ${rating}s`,
    `Most likely move by rating: ${compare.join(' | ')}`,
    `Win chance before ${move.san}: ${winLine(winBefore)} | after: ${winLine(winAfter)}`,
    `Board: ${facts.join('; ')}`,
    sfText,
    `(${Math.round(performance.now() - t0)} ms)`,
  ].join('\n');
}

export function normalizeMove(s) {
  const m = /^([a-h][1-8])([a-h][1-8])([qrbn])?$/i.exec(s.trim());
  return m ? { from: m[1].toLowerCase(), to: m[2].toLowerCase(), promotion: m[3]?.toLowerCase() } : s.trim();
}

function uciToSan(chess, uci) {
  try {
    return new Chess(chess.fen()).move(normalizeMove(uci)).san;
  } catch {
    return uci;
  }
}
