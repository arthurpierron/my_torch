import os
import unittest

from analyzer import fen
from bonus import chess_rules, generate_stalemates
from my_torch import config

CONF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "stalemate.conf")


def state(position):
    return chess_rules.state(fen.parse_fen(position))


class TestRules(unittest.TestCase):
    def test_states(self):
        self.assertEqual(state("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), "Nothing")
        self.assertEqual(state("8/8/R2k4/4r1p1/8/5K2/5P2/8 b - - 7 59"), "Check White")
        self.assertEqual(state("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1"), "Checkmate White")
        self.assertEqual(state("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), "Stalemate")

    def test_en_passant_escapes_stalemate(self):
        self.assertEqual(state("k7/2Q5/8/8/2Pp4/3K4/8/8 b - - 0 1"), "Stalemate")
        self.assertEqual(state("k7/2Q5/8/8/2Pp4/3K4/8/8 b - c3 0 1"), "Nothing")

    def test_pinned_piece_cannot_move(self):
        self.assertEqual(state("k7/b7/8/8/8/8/8/Q1K5 b - - 0 1"), "Nothing")
        self.assertEqual(state("k7/b7/8/8/8/8/1R6/Q1K5 b - - 0 1"), "Stalemate")


class TestGenerator(unittest.TestCase):
    def test_generates_valid_stalemates_and_near_misses(self):
        conf = config.load(CONF)
        stalemates, negatives = generate_stalemates.generate((conf, 0, [5, 8], 3))
        for line in stalemates:
            position, label = fen.split_line(line)
            self.assertEqual(label, "Stalemate")
            self.assertEqual(state(position), "Stalemate")
            self.assertTrue(5 <= sum(char.isalpha() for char in position.split()[0]) <= 8)
        for line in negatives:
            position, label = fen.split_line(line)
            self.assertNotEqual(label, "Stalemate")
            self.assertEqual(state(position), label)

    def test_fen_round_trip(self):
        position = fen.parse_fen("8/n7/3p4/2p5/2q3b1/4b1kp/8/7K w - - 0 1")
        line = generate_stalemates.to_fen(position["squares"], position["white_to_move"])
        self.assertEqual(line, "8/n7/3p4/2p5/2q3b1/4b1kp/8/7K w - - 0 1")
        self.assertTrue(generate_stalemates.is_legal(position["squares"], True))


if __name__ == "__main__":
    unittest.main()
