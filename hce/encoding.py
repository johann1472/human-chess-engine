# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared position/move encoding. phone/engine.mjs mirrors this exactly.

Everything is from the MOVER's perspective: if Black is to move, the board is
flipped vertically (square ^ 56) and colours are swapped, so the mover's
pawns always move "up" (towards rank 8).

Stored record (43 bytes, see RECORD_DTYPE):
  board    32 x uint8  64 squares as 4-bit codes, two per byte (low nibble = even square)
                       0 empty, 1..6 own P N B R Q K, 7..12 opponent P N B R Q K
  flags    uint8       bit0 own O-O, bit1 own O-O-O, bit2 opp O-O, bit3 opp O-O-O,
                       bit4 original side to move was Black
  ep       uint8       file (0..7) of a *legal* en-passant capture, 255 = none
  move     uint16      policy index (see move_index)
  elo      uint16      mover rating
  opp_elo  uint16      opponent rating
  result   int8        0 loss, 1 draw, 2 win (mover's view)
  clock    uint16      mover's remaining seconds before the move, 65535 = unknown

Network input planes (NUM_PLANES x 8 x 8, plane index c, square s -> c*64+s):
  0..11  piece planes (codes 1..12)
  12..15 castling flags (whole plane 1)
  16     en-passant target square (rank 6 from mover's view, square 40+file)
  17     original side to move was Black (whole plane 1)
  18     constant ones

Policy index (POLICY_SIZE = 4096 + 72 = 4168):
  normal moves and queen promotions: from*64 + to   (mover-perspective squares)
  under-promotions: 4096 + (from_file*3 + (to_file-from_file+1))*3 + piece
                    piece: knight 0, bishop 1, rook 2
"""
import numpy as np
import chess

NUM_PLANES = 19
POLICY_SIZE = 4096 + 72

RECORD_DTYPE = np.dtype([
    ("board", np.uint8, (32,)),
    ("flags", np.uint8),
    ("ep", np.uint8),
    ("move", np.uint16),
    ("elo", np.uint16),
    ("opp_elo", np.uint16),
    ("result", np.int8),
    ("clock", np.uint16),
])
assert RECORD_DTYPE.itemsize == 43

_UNDER = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}
_UNDER_INV = {0: chess.KNIGHT, 1: chess.BISHOP, 2: chess.ROOK}


def encode_position(board: chess.Board):
    """Return (board_bytes[32] uint8, flags, ep) for the side to move."""
    us = board.turn
    flip = 56 if us == chess.BLACK else 0
    codes = np.zeros(64, dtype=np.uint8)
    for sq, p in board.piece_map().items():
        codes[sq ^ flip] = p.piece_type + (0 if p.color == us else 6)
    packed = (codes[0::2] | (codes[1::2] << 4)).astype(np.uint8)
    them = not us
    flags = (int(board.has_kingside_castling_rights(us))
             | int(board.has_queenside_castling_rights(us)) << 1
             | int(board.has_kingside_castling_rights(them)) << 2
             | int(board.has_queenside_castling_rights(them)) << 3
             | int(us == chess.BLACK) << 4)
    ep = 255
    if board.ep_square is not None and board.has_legal_en_passant():
        ep = chess.square_file(board.ep_square)
    return packed, flags, ep


def move_index(move: chess.Move, turn: bool) -> int:
    flip = 56 if turn == chess.BLACK else 0
    f = move.from_square ^ flip
    t = move.to_square ^ flip
    if move.promotion and move.promotion != chess.QUEEN:
        ff, tf = f & 7, t & 7
        return 4096 + (ff * 3 + (tf - ff + 1)) * 3 + _UNDER[move.promotion]
    return f * 64 + t


def index_to_move(idx: int, board: chess.Board) -> chess.Move:
    """Inverse of move_index for the given position (for debugging/tests)."""
    flip = 56 if board.turn == chess.BLACK else 0
    if idx < 4096:
        f, t = idx // 64, idx % 64
        m = chess.Move(f ^ flip, t ^ flip)
        p = board.piece_at(m.from_square)
        if p and p.piece_type == chess.PAWN and chess.square_rank(t) == 7:
            m.promotion = chess.QUEEN
        return m
    k = idx - 4096
    piece, k = k % 3, k // 3
    d, ff = k % 3 - 1, k // 3
    f = 48 + ff
    t = 56 + ff + d
    return chess.Move(f ^ flip, t ^ flip, promotion=_UNDER_INV[piece])


def planes_from_records(board_bytes: np.ndarray, flags: np.ndarray, ep: np.ndarray) -> np.ndarray:
    """numpy reference decoder: (N,32),(N,),(N,) -> float32 (N,19,8,8)."""
    n = board_bytes.shape[0]
    codes = np.empty((n, 64), dtype=np.uint8)
    codes[:, 0::2] = board_bytes & 15
    codes[:, 1::2] = board_bytes >> 4
    out = np.zeros((n, NUM_PLANES, 64), dtype=np.float32)
    for c in range(12):
        out[:, c] = codes == (c + 1)
    for b in range(4):
        out[:, 12 + b] = ((flags >> b) & 1)[:, None]
    has_ep = ep != 255
    out[np.nonzero(has_ep)[0], 16, 40 + ep[has_ep].astype(np.int64)] = 1
    out[:, 17] = ((flags >> 4) & 1)[:, None]
    out[:, 18] = 1
    return out.reshape(n, NUM_PLANES, 8, 8)


def planes_from_board(board: chess.Board) -> np.ndarray:
    b, f, e = encode_position(board)
    return planes_from_records(b[None], np.array([f], np.uint8), np.array([e], np.uint8))[0]


def legal_policy(board: chess.Board):
    """[(policy_index, move)] for all legal moves."""
    return [(move_index(m, board.turn), m) for m in board.legal_moves]
