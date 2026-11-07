KNIGHT_STEPS = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]
KING_STEPS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
ROOK_DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
BISHOP_DIRECTIONS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
FILES = "abcdefgh"


def own(piece, white):
    return piece is not None and piece.isupper() == white


def target(square, step):
    row, col = square // 8 + step[0], square % 8 + step[1]
    if 0 <= row < 8 and 0 <= col < 8:
        return row * 8 + col
    return None


def ray(squares, square, direction):
    current = target(square, direction)
    while current is not None:
        yield current
        if squares[current] is not None:
            return
        current = target(current, direction)


def is_attacked(squares, square, by_white):
    def piece(letter):
        return letter.upper() if by_white else letter

    for step in KNIGHT_STEPS:
        other = target(square, step)
        if other is not None and squares[other] == piece("n"):
            return True
    for step in KING_STEPS:
        other = target(square, step)
        if other is not None and squares[other] == piece("k"):
            return True
    for directions, sliders in ((ROOK_DIRECTIONS, "rq"), (BISHOP_DIRECTIONS, "bq")):
        for direction in directions:
            for other in ray(squares, square, direction):
                if squares[other] in (piece(sliders[0]), piece(sliders[1])):
                    return True
    pawn_row = 1 if by_white else -1
    for col in (-1, 1):
        other = target(square, (pawn_row, col))
        if other is not None and squares[other] == piece("p"):
            return True
    return False


def in_check(squares, white):
    return is_attacked(squares, squares.index("K" if white else "k"), not white)


def en_passant_square(name):
    if name is None:
        return None
    return (8 - int(name[1])) * 8 + FILES.index(name[0])


def pawn_moves(squares, square, white, en_passant):
    forward = -1 if white else 1
    start_row = 6 if white else 1
    one = target(square, (forward, 0))
    if one is not None and squares[one] is None:
        yield one, None
        two = target(one, (forward, 0))
        if square // 8 == start_row and squares[two] is None:
            yield two, None
    for col in (-1, 1):
        other = target(square, (forward, col))
        if other is None:
            continue
        if squares[other] is not None and not own(squares[other], white):
            yield other, None
        elif other == en_passant:
            yield other, other - forward * 8


def piece_moves(squares, square, white, en_passant):
    kind = squares[square].lower()
    if kind == "p":
        yield from pawn_moves(squares, square, white, en_passant)
        return
    if kind in "nk":
        for step in KNIGHT_STEPS if kind == "n" else KING_STEPS:
            other = target(square, step)
            if other is not None and not own(squares[other], white):
                yield other, None
        return
    directions = {"r": ROOK_DIRECTIONS, "b": BISHOP_DIRECTIONS, "q": ROOK_DIRECTIONS + BISHOP_DIRECTIONS}[kind]
    for direction in directions:
        for other in ray(squares, square, direction):
            if not own(squares[other], white):
                yield other, None


def has_legal_move(position):
    squares = position["squares"]
    white = position["white_to_move"]
    en_passant = en_passant_square(position["en_passant"])
    for square, piece in enumerate(squares):
        if not own(piece, white):
            continue
        for destination, captured in piece_moves(squares, square, white, en_passant):
            after = list(squares)
            after[destination], after[square] = piece, None
            if captured is not None:
                after[captured] = None
            if not in_check(after, white):
                return True
    return False


def state(position):
    white = position["white_to_move"]
    attacker = "Black" if white else "White"
    check = in_check(position["squares"], white)
    if has_legal_move(position):
        return f"Check {attacker}" if check else "Nothing"
    return f"Checkmate {attacker}" if check else "Stalemate"
