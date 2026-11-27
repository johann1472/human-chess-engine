#!/usr/bin/env node
// SPDX-License-Identifier: GPL-3.0-or-later
// Chess helper for RikkaHub workspace.
// Usage:
//   node chess.mjs new [white|black|random]   start a game; you (the user) play this colour
//   node chess.mjs move <move>                play a move for the side to move (SAN like Nf3 or UCI like g1f3)
//   node chess.mjs show                       show the current position
//   node chess.mjs undo                       take back the last move
//   node chess.mjs analyze [n]               Stockfish's top n moves (default 3) - info only, never for choosing moves
//   node chess.mjs resign [assistant]         user resigns (or the assistant, with "assistant")
//   node chess.mjs bot [rating] [temp]        the human-like engine picks AND plays the assistant's move
//   node chess.mjs rating [n] [me]            show / set the bot rating (or the user's rating with "me")
//   node chess.mjs explain [move]             grounded facts about the last move (or a candidate move)
import { Chess } from 'chess.js';
import * as hce from './hce-commands.mjs';
import { readFileSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';

const DIR = dirname(fileURLToPath(import.meta.url));
const STATE = join(DIR, 'game.json');

function load() {
  if (!existsSync(STATE)) return null;
  const s = JSON.parse(readFileSync(STATE, 'utf8'));
  const game = new Chess();
  if (s.pgn) game.loadPgn(s.pgn);
  return { game, user: s.user, over: s.over || null, bot: botState(s) };
}

// bot settings kept in game.json next to the game
let BOT = {};
const botState = (s) => (BOT = { botRating: s.botRating, userRating: s.userRating, botTemperature: s.botTemperature });

function save(game, user, over = null) {
  writeFileSync(STATE, JSON.stringify({ pgn: game.pgn(), user, over, ...BOT }, null, 2));
}

const NAME = { w: 'White', b: 'Black' };
const GLYPH = { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' };
const TEXT_PRES = '︎'; // stop Android from drawing the pawn as an emoji

function textBoard(game, user) {
  const board = game.board(); // [rank8..rank1][a..h]
  const flip = user === 'b';
  const ranks = flip ? [...board].reverse() : board;
  const files = flip ? 'hgfedcba' : 'abcdefgh';
  const lines = ranks.map((row, i) => {
    const r = flip ? i + 1 : 8 - i;
    const cells = (flip ? [...row].reverse() : row).map(p =>
      p ? (p.color === 'w' ? p.type.toUpperCase() : p.type) : '.');
    return `${r} ${cells.join(' ')}`;
  });
  return [...lines, `  ${files.split('').join(' ')}`].join('\n');
}

function svgBoard(game, user) {
  const S = 40, M = 14, W = S * 8 + M * 2;
  const flip = user === 'b';
  const last = game.history({ verbose: true }).at(-1);
  const pos = sq => {
    const f = sq.charCodeAt(0) - 97, r = Number(sq[1]) - 1;
    const x = flip ? 7 - f : f, y = flip ? r : 7 - r;
    return [M + x * S, M + y * S];
  };
  const out = [];
  out.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${W}" width="${W * 1.5}">`);
  out.push(`<defs><pattern id="c" width="${S * 2}" height="${S * 2}" patternUnits="userSpaceOnUse" x="${M}" y="${M}">` +
    `<rect width="${S * 2}" height="${S * 2}" fill="#f0d9b5"/>` +
    `<rect x="${S}" width="${S}" height="${S}" fill="#b58863"/><rect y="${S}" width="${S}" height="${S}" fill="#b58863"/></pattern></defs>`);
  out.push(`<rect width="${W}" height="${W}" fill="#302e2b"/>`);
  out.push(`<rect x="${M}" y="${M}" width="${S * 8}" height="${S * 8}" fill="url(#c)"/>`);
  if (last) for (const sq of [last.from, last.to]) {
    const [x, y] = pos(sq);
    out.push(`<rect x="${x}" y="${y}" width="${S}" height="${S}" fill="#cdd26a" opacity=".6"/>`);
  }
  if (game.inCheck()) {
    const turn = game.turn();
    for (const row of game.board()) for (const p of row)
      if (p && p.type === 'k' && p.color === turn) {
        const [x, y] = pos(p.square);
        out.push(`<rect x="${x}" y="${y}" width="${S}" height="${S}" fill="#e0453a" opacity=".55"/>`);
      }
  }
  out.push(`<g font-family="'Noto Sans Symbols 2','DejaVu Sans',sans-serif" font-size="34" text-anchor="middle">`);
  for (const row of game.board()) for (const p of row) {
    if (!p) continue;
    const [x, y] = pos(p.square);
    const fill = p.color === 'w' ? '#fff' : '#222';
    const stroke = p.color === 'w' ? '#222' : '#000';
    out.push(`<text x="${x + S / 2}" y="${y + S * 0.82}" fill="${fill}" stroke="${stroke}" stroke-width="1">${GLYPH[p.type]}${TEXT_PRES}</text>`);
  }
  out.push('</g>');
  out.push(`<g font-family="sans-serif" font-size="10" fill="#bbb" text-anchor="middle">`);
  for (let i = 0; i < 8; i++) {
    const file = flip ? 'hgfedcba'[i] : 'abcdefgh'[i];
    const rank = flip ? i + 1 : 8 - i;
    out.push(`<text x="${M + i * S + S / 2}" y="${W - 3}">${file}</text>`);
    out.push(`<text x="${M / 2}" y="${M + i * S + S / 2 + 4}">${rank}</text>`);
  }
  out.push('</g></svg>');
  return out.join('');
}

function status(game, over) {
  if (over) return over;
  if (game.isCheckmate()) return `CHECKMATE - ${NAME[game.turn() === 'w' ? 'b' : 'w']} wins`;
  if (game.isStalemate()) return 'DRAW - stalemate';
  if (game.isThreefoldRepetition()) return 'DRAW - threefold repetition';
  if (game.isInsufficientMaterial()) return 'DRAW - insufficient material';
  if (game.isDraw()) return 'DRAW - 50-move rule';
  return game.inCheck() ? `${NAME[game.turn()]} to move (in CHECK)` : `${NAME[game.turn()]} to move`;
}

function report(game, user, over, note) {
  const turn = game.turn();
  const last = game.history().at(-1);
  // New file name every time, so the app doesn't show a cached old board.
  // Old boards are kept so earlier chat messages still show their position.
  mkdirSync(join(DIR, 'boards'), { recursive: true });
  const svgPath = join(DIR, 'boards', `board-${Date.now()}.svg`);
  writeFileSync(svgPath, svgBoard(game, user));
  const lines = [];
  if (note) lines.push(note);
  lines.push(`User plays: ${NAME[user]} | Assistant plays: ${NAME[user === 'w' ? 'b' : 'w']}`);
  lines.push(`Last move: ${last ?? '-'}`);
  lines.push(`Status: ${status(game, over)}`);
  lines.push(`Material: ${hce.material(game)} | bot rating ${BOT.botRating ?? hce.DEFAULT_BOT_RATING}`);
  const ended = over || game.isGameOver();
  if (!ended) {
    lines.push(`Whose turn: ${turn === user ? 'USER' : 'ASSISTANT'}`);
    if (turn !== user) lines.push('Assistant to move: run `node /workspace/chess/chess.mjs bot`');
  }
  lines.push('', textBoard(game, user), '');
  lines.push(`FEN: ${game.fen()}`);
  lines.push(`PGN: ${game.pgn() || '(no moves yet)'}`);
  lines.push(`Lichess: https://lichess.org/analysis/${game.fen().replace(/ /g, '_')}${user === 'b' ? '?color=black' : ''}`);
  lines.push('', 'Show the board to the user by putting this line in your reply, exactly as written:');
  lines.push(`![board](${svgPath})`);
  console.log(lines.join('\n'));
}


// Ask Stockfish (npm "stockfish", WASM) for the top n moves in the current position.
function stockfishTop(game, n = 3, depth = 14) {
  const engine = join(DIR, 'node_modules', 'stockfish', 'bin', 'stockfish-19-lite-single.js');
  if (!existsSync(engine)) throw new Error('Stockfish not installed. Run: cd /workspace/chess && npm i stockfish');
  return new Promise((resolve, reject) => {
    const p = spawn(process.execPath, [engine]);
    const lines = {};
    let buf = '';
    const timer = setTimeout(() => { p.kill(); reject(new Error('Stockfish timed out')); }, 30000);
    p.stdout.on('data', d => {
      buf += d;
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const l = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        const m = l.match(/ multipv (\d+) score (cp|mate) (-?\d+).* pv (.+)$/);
        if (m && / depth \d+/.test(l)) lines[m[1]] = { type: m[2], val: Number(m[3]), pv: m[4].split(' ') };
        if (l.startsWith('bestmove')) {
          clearTimeout(timer);
          p.stdin.write('quit\n');
          resolve(Object.keys(lines).sort((a, b) => a - b).map(k => lines[k]));
        }
      }
    });
    p.stdin.write(`uci\nsetoption name MultiPV value ${n}\nisready\nposition fen ${game.fen()}\ngo depth ${depth}\n`);
  });
}

function describeScore(s, turn) {
  // Stockfish scores are from the side to move; convert to White's view
  const sign = turn === 'w' ? 1 : -1;
  if (s.type === 'mate') {
    const v = s.val * sign;
    return v > 0 ? `White mates in ${Math.abs(v)}` : `Black mates in ${Math.abs(v)}`;
  }
  const pawns = (s.val * sign) / 100;
  return `${pawns >= 0 ? '+' : ''}${pawns.toFixed(2)} (from White's view)`;
}

function pvToSan(game, uciMoves, max = 5) {
  const g = new Chess(game.fen());
  const out = [];
  for (const u of uciMoves.slice(0, max)) {
    try { out.push(g.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] }).san); } catch { break; }
  }
  return out;
}

const [cmd, arg, arg2] = process.argv.slice(2);

try {
  if (cmd === 'new') {
    let user = (arg || 'white').toLowerCase();
    if (user === 'random') user = Math.random() < 0.5 ? 'white' : 'black';
    const u = user.startsWith('b') ? 'b' : 'w';
    const game = new Chess();
    const prev = existsSync(STATE) ? JSON.parse(readFileSync(STATE, 'utf8')) : {};
    botState(prev); // keep the user's rating and temperature across games
    // bot starts 30 above the user's stored rating (650 if unknown)
    BOT.botRating = BOT.userRating ? hce.clampRating(BOT.userRating + 30) : hce.DEFAULT_BOT_RATING;
    save(game, u);
    report(game, u, null, `New game started. Bot rating ${BOT.botRating}` +
      (BOT.userRating ? ` (user ${BOT.userRating} + 30).` : ' (user rating unknown).'));
  } else {
    const st = load();
    if (!st) throw new Error('No game in progress. Start one with: node chess.mjs new [white|black|random]');
    const { game, user } = st;
    if (cmd === 'move') {
      if (st.over || game.isGameOver()) throw new Error('The game is over. Start a new one with: node chess.mjs new');
      if (!arg) throw new Error('Give a move, e.g. node chess.mjs move e4');
      let m;
      try {
        m = /^[a-h][1-8][a-h][1-8][qrbn]?$/i.test(arg)
          ? game.move({ from: arg.slice(0, 2).toLowerCase(), to: arg.slice(2, 4).toLowerCase(), promotion: arg[4]?.toLowerCase() })
          : game.move(arg);
      } catch {
        throw new Error(`Illegal move "${arg}" for ${NAME[game.turn()]}. Legal moves: ${game.moves().join(' ')}`);
      }
      save(game, user);
      report(game, user, null, `Played ${m.san}.`);
    } else if (cmd === 'bot') {
      if (st.over || game.isGameOver()) throw new Error(`The game is over (${status(game, st.over)}). Don't move; announce the result. New game: node chess.mjs new`);
      if (game.turn() === user) throw new Error("It's the user's turn, not the assistant's.");
      const state = { ...BOT, botColor: user === 'w' ? 'b' : 'w' };
      const r = await hce.bot(game, state, arg, arg2);
      BOT = { botRating: state.botRating, userRating: state.userRating, botTemperature: state.botTemperature };
      game.move(r.san);
      save(game, user);
      report(game, user, null, r.text);
    } else if (cmd === 'rating') {
      if (!arg) console.log(`Bot rating ${BOT.botRating ?? hce.DEFAULT_BOT_RATING}, user rating ${BOT.userRating ?? 'unknown'}`);
      else {
        const state = { ...BOT };
        console.log(hce.setRating(state, arg, arg2));
        BOT = { botRating: state.botRating, userRating: state.userRating, botTemperature: state.botTemperature };
        save(game, user, st.over);
      }
    } else if (cmd === 'explain') {
      const moveArg = process.argv.slice(3).join(' ') || undefined;
      console.log(await hce.explain(game, { ...BOT, botColor: user === 'w' ? 'b' : 'w' }, moveArg));
    } else if (cmd === 'show' || !cmd) {
      report(game, user, st.over);
    } else if (cmd === 'analyze') {
      if (game.isGameOver()) throw new Error('The game is over, nothing to analyze.');
      const n = Math.min(Math.max(parseInt(arg) || 3, 1), 5);
      const top = await stockfishTop(game, n);
      const out = [`Stockfish top ${top.length} for ${NAME[game.turn()]} (info only - do NOT use this to choose your own moves):`];
      top.forEach((t, i) => {
        const [first, ...rest] = pvToSan(game, t.pv);
        out.push(`${i + 1}. ${first}  eval ${describeScore(t, game.turn())}  line: ${[first, ...rest].join(' ')}`);
      });
      out.push('Eval guide: +1.00 is about a pawn up for White, -3.00 about a piece up for Black.');
      console.log(out.join('\n'));
    } else if (cmd === 'undo') {
      const m = game.undo();
      save(game, user);
      report(game, user, null, m ? `Took back ${m.san}.` : 'Nothing to undo.');
    } else if (cmd === 'resign') {
      // "resign" = the user resigns; "resign assistant" = the assistant resigns
      const loser = arg === 'assistant' ? (user === 'w' ? 'b' : 'w') : user;
      const over = `${NAME[loser]} resigned - ${NAME[loser === 'w' ? 'b' : 'w']} wins`;
      save(game, user, over);
      report(game, user, over);
    } else {
      throw new Error(`Unknown command "${cmd}". Use: new, move, bot, rating, explain, show, undo, analyze, resign`);
    }
  }
} catch (e) {
  console.log(`ERROR: ${e.message}`);
  process.exitCode = 1;
}
