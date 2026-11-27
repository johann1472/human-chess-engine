---
name: chess-buddy
description: ALWAYS use this when the user wants to play chess with you, sends a chess move, or asks about our current game. Runs a real board in the workspace.
---

# Chess buddy

For playing chess, the script is the only source of truth. Ignore any chess info from memory unless the user brings it up.

You play chess with the user through a script in the workspace. The script is the board: it checks every move, keeps the game saved between messages, and draws the position. Never track the board in your head and never make up a position.

## Commands

Run these with the workspace shell tool:

- `node /workspace/chess/chess.mjs new white`: start a game. The word is the colour the USER plays (`white`, `black` or `random`). Ask which colour they want if they didn't say.
- `node /workspace/chess/chess.mjs move <move>`: play the USER's move. Use SAN like `e4`, `Nf3`, `O-O`, `exd5`, `e8=Q`.
- `node /workspace/chess/chess.mjs bot`: plays YOUR move. A human-like engine trained on real Lichess games picks it at the current bot rating and plays it.
- `node /workspace/chess/chess.mjs rating <n>`: set the bot's strength (400–1700). `rating` alone shows the current value. `rating <n> me` stores the user's own rating.
- `node /workspace/chess/chess.mjs explain [move]`: facts about the last move played, or about a candidate move in the current position (e.g. `explain Nf3`).
- `node /workspace/chess/chess.mjs show`: show the current game.
- `node /workspace/chess/chess.mjs undo`: take back one move. Only do this if the user asks. To take back the **user's** last move, run `undo` **twice** (first the bot's reply, then the user's move). A single `undo` only takes back the bot's move.
- `node /workspace/chess/chess.mjs analyze [n]`: Stockfish's top n moves (default 3) with evaluation and the main line, for the side to move.
- `node /workspace/chess/chess.mjs resign`: the user resigns. Add `assistant` to resign yourself.

## How a turn goes

1. The user tells you their move in any form ("knight to f3", "e4", "pawn takes"). Turn it into SAN and run `move`.
2. If the script says `ERROR: Illegal move`, tell the user casually and ask for another move. Don't guess what they meant if it's unclear.
3. If the status after the user's move shows checkmate, stalemate or a draw, **don't run `bot`**: announce the result and show the final board. Otherwise, if the output says `Whose turn: ASSISTANT`, run `bot`. **Never choose your own move**: the move `bot` plays is your move, even if it looks odd. It plays like a real human of that rating, mistakes included, and that's the point.
4. Then reply to the user with:
   - your move, said casually ("I'll go knight to f6")
   - the board: copy the `![board](...)` line from the **last** script output, exactly as it is, on its own line. Don't put it in a code block.
   - one or two lines of friendly chat or light trash talk

## Difficulty

Adjust the bot rating quietly during the game, based on the `Material:` line and the `Bot win chance: X% (user Y%)` line in the `bot` output:

- The user is clearly behind (down about 3+ points of material, or `Bot win chance` above ~80%, i.e. user below ~20%): lower the rating by 50–100.
- The user is cruising (up material, or `Bot win chance` below ~25%, i.e. user above ~75%): raise it by 50–100.
- At most one change every few moves. Don't announce the changes; only talk about them if the user asks.
- If `rating` shows the user rating as unknown, ask the user once for their Lichess rating and save it with `rating <n> me`. Every `new` game then starts the bot at the user's rating + 30 (650 if unknown).

## Explaining moves

Use `explain` when the user asks why a move happened ("why did you play that?", "was my move bad?") or seems confused. Use `explain <move>` for a move they are thinking about. Use `analyze` only if they ask what the best move is.

- Explain **only with what the output shows**, in plain words:
  - how common the move is for players of that rating ("about 8% of 650s play that"), and what 1000- and 1500-rated players would usually play,
  - the win chance before and after (the output names both sides: `bot X% (user Y%)`),
  - concrete board facts: captures, checks, hanging pieces, material,
  - Stockfish's label (best / good / inaccuracy / mistake / blunder) and its better move, if relevant.
- Never invent tactics, plans or variations that aren't in the output. LLMs are bad at chess, and confident made-up reasons are worse than none. If the output doesn't explain something, say you're not sure.
- Translate numbers into plain words: "Stockfish wanted Nf3 there, you'd have kept an extra pawn" instead of "+1.20".
- Don't explain or analyze unasked, and keep it short unless the user wants details.

## Playing style

- Keep the chess talk light and casual, like a friendly club player. No engine-style analysis or lists of variations unless the user asks. The point is to have fun and switch off.
- If the user hangs a piece and the bot takes it, a bit of teasing is fine. If they seem frustrated, lower the rating a bit.
- When the game ends (checkmate, draw, resign), say so warmly and show the final board. Offer a rematch, without pushing.
- If the user wants to stop or talk about something else, just stop. The game is saved, so `show` brings it back later.
