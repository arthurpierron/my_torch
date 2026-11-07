#!/usr/bin/env python3
import argparse
import multiprocessing
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bonus import chess_rules
from my_torch import config

BACK_RANKS = (0, 7)


def to_fen(squares, white):
    ranks = []
    for row in range(8):
        rank, empty = "", 0
        for piece in squares[row * 8:row * 8 + 8]:
            if piece is None:
                empty += 1
                continue
            rank += (str(empty) if empty else "") + piece
            empty = 0
        ranks.append(rank + (str(empty) if empty else ""))
    return f"{'/'.join(ranks)} {'w' if white else 'b'} - - 0 1"


def is_legal(squares, white):
    king, other = squares.index("K"), squares.index("k")
    if abs(king // 8 - other // 8) <= 1 and abs(king % 8 - other % 8) <= 1:
        return False
    return not chess_rules.in_check(squares, not white)


def label(squares, white):
    return chess_rules.state({"squares": squares, "white_to_move": white, "en_passant": None})


def can_add(squares, piece, conf):
    side = [other for other in squares if other is not None and other.isupper() == piece.isupper()]
    if len(side) >= conf["max_pieces_per_side"]:
        return False
    return piece.lower() != "p" or side.count(piece) < conf["max_pawns_per_side"]


def place(squares, piece, rng):
    free = [square for square in range(64) if squares[square] is None
            and not (piece.lower() == "p" and square // 8 in BACK_RANKS)]
    trial = list(squares)
    trial[rng.choice(free)] = piece
    return trial


def random_piece(white, conf, rng):
    letter = rng.choice(conf["piece_pool"])
    attacker = rng.random() < conf["attacker_share"]
    return letter if attacker != white else letter.lower()


def random_base(white, conf, rng):
    edge = [square for square in range(64) if square // 8 in BACK_RANKS or square % 8 in BACK_RANKS]
    while True:
        squares = [None] * 64
        own_king = rng.choice(edge) if rng.random() < conf["king_on_edge"] else rng.randrange(64)
        squares[own_king] = "K" if white else "k"
        squares = place(squares, "k" if white else "K", rng)
        for _ in range(rng.choice(conf["base_pieces"]) - 2):
            squares = place(squares, random_piece(white, conf, rng), rng)
        if is_legal(squares, white) and label(squares, white) == "Stalemate":
            return squares


def grow(squares, white, size, conf, rng):
    for _ in range(conf["grow_attempts"]):
        if sum(piece is not None for piece in squares) >= size:
            return squares
        piece = random_piece(white, conf, rng)
        if not can_add(squares, piece, conf):
            continue
        trial = place(squares, piece, rng)
        if is_legal(trial, white) and label(trial, white) == "Stalemate":
            squares = trial
    return None


def near_miss(squares, white, conf, rng):
    pieces = [square for square, piece in enumerate(squares) if piece is not None and piece not in "Kk"]
    for _ in range(conf["grow_attempts"]):
        source = rng.choice(pieces)
        trial = place(squares, squares[source], rng)
        trial[source] = None
        if is_legal(trial, white) and label(trial, white) != "Stalemate":
            return f"{to_fen(trial, white)} {label(trial, white)}"
    return None


def generate(job):
    conf, seed, bounds, count = job
    rng = random.Random(seed)
    seen, stalemates, negatives = set(), [], []
    while len(stalemates) < count:
        white = rng.random() < 0.5
        size = rng.randint(*bounds)
        squares = grow(random_base(white, conf, rng), white, size, conf, rng)
        if squares is None or len([p for p in squares if p is not None]) < bounds[0]:
            continue
        fen = to_fen(squares, white)
        if fen in seen or len(squares) - squares.count(None) > bounds[1]:
            continue
        negative = near_miss(squares, white, conf, rng)
        if negative is None:
            continue
        seen.add(fen)
        stalemates.append(f"{fen} Stalemate")
        negatives.append(negative)
    return stalemates, negatives


def main():
    parser = argparse.ArgumentParser(description="Generate labelled stalemates and near misses.")
    parser.add_argument("config", nargs="?", default="bonus/configs/stalemate.conf")
    args = parser.parse_args()
    conf = config.load(args.config)
    workers = conf["workers"]
    start = time.perf_counter()
    with multiprocessing.Pool(workers) as pool:
        for index, (group, bounds) in enumerate(conf["groups"].items()):
            share = -(-conf["per_group"] // workers)
            jobs = [(conf, conf["seed"] + index * workers + worker, bounds, share) for worker in range(workers)]
            stalemates, negatives = [], []
            for part, near in pool.map(generate, jobs):
                stalemates += part
                negatives += near
            for kind, lines in (("stalemate", stalemates), ("near_stalemate", negatives)):
                directory = os.path.join(conf["output_dir"], kind)
                os.makedirs(directory, exist_ok=True)
                with open(os.path.join(directory, f"{group}.txt"), "w") as file:
                    file.write("\n".join(lines[:conf["per_group"]]) + "\n")
            print(f"{group}: {min(len(stalemates), conf['per_group'])} stalemates and near misses "
                  f"({time.perf_counter() - start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
