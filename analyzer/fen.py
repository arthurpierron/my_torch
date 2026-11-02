import numpy as np

PIECES = "PNBRQKpnbrqk"
CASTLING = "KQkq"
SQUARES = 64
BOARD_SIZE = len(PIECES) * SQUARES
INPUT_SIZE = BOARD_SIZE + 1 + len(CASTLING)
FEN_FIELDS = 6


def parse_board(board):
    ranks = board.split("/")
    if len(ranks) != 8:
        raise ValueError(f"invalid FEN board: expected 8 ranks, got {len(ranks)}")
    squares = []
    for rank in ranks:
        row = []
        for char in rank:
            if char in "12345678":
                row.extend([None] * int(char))
            elif char in PIECES:
                row.append(char)
            else:
                raise ValueError(f"invalid FEN board: unknown character '{char}'")
        if len(row) != 8:
            raise ValueError(f"invalid FEN board: rank '{rank}' has {len(row)} squares")
        squares.extend(row)
    for king in "Kk":
        if squares.count(king) != 1:
            raise ValueError(f"invalid FEN board: expected one '{king}'")
    return squares


def parse_castling(castling):
    if castling == "-":
        return ""
    if not castling or any(castling.count(c) > 1 for c in castling) \
            or any(c not in CASTLING for c in castling):
        raise ValueError(f"invalid FEN castling: '{castling}'")
    return castling


def parse_en_passant(en_passant):
    if en_passant == "-":
        return None
    if len(en_passant) != 2 or en_passant[0] not in "abcdefgh" or en_passant[1] not in "36":
        raise ValueError(f"invalid FEN en passant: '{en_passant}'")
    return en_passant


def parse_counter(value, minimum):
    if not value.isdigit() or int(value) < minimum:
        raise ValueError(f"invalid FEN counter: '{value}'")
    return int(value)


def parse_fen(fen):
    fields = fen.split()
    if len(fields) != FEN_FIELDS:
        raise ValueError(f"invalid FEN: expected {FEN_FIELDS} fields, got {len(fields)}")
    board, side, castling, en_passant, halfmove, fullmove = fields
    if side not in ("w", "b"):
        raise ValueError(f"invalid FEN side to move: '{side}'")
    return {
        "squares": parse_board(board),
        "white_to_move": side == "w",
        "castling": parse_castling(castling),
        "en_passant": parse_en_passant(en_passant),
        "halfmove": parse_counter(halfmove, 0),
        "fullmove": parse_counter(fullmove, 1),
    }


def split_line(line):
    fields = line.split()
    if len(fields) < FEN_FIELDS:
        raise ValueError(f"invalid line: '{line.strip()}'")
    fen = " ".join(fields[:FEN_FIELDS])
    label = " ".join(fields[FEN_FIELDS:]) or None
    return fen, label


def encode_into(fen, out):
    position = parse_fen(fen)
    for square, piece in enumerate(position["squares"]):
        if piece is not None:
            out[PIECES.index(piece) * SQUARES + square] = 1
    out[BOARD_SIZE] = position["white_to_move"]
    for i, right in enumerate(CASTLING):
        out[BOARD_SIZE + 1 + i] = right in position["castling"]
    return out


def encode(fen):
    return encode_into(fen, np.zeros(INPUT_SIZE, dtype=np.uint8))


def encode_many(fens):
    inputs = np.zeros((len(fens), INPUT_SIZE), dtype=np.uint8)
    for row, fen in zip(inputs, fens):
        encode_into(fen, row)
    return inputs
