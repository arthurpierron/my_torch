import unittest

import numpy as np

from analyzer import fen

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
KINGS_ONLY = "8/8/8/8/8/8/8/k1K5 b - - 0 1"


def plane(piece):
    return fen.PIECES.index(piece) * fen.SQUARES


class TestParse(unittest.TestCase):
    def test_start_position(self):
        position = fen.parse_fen(START)
        self.assertEqual(position["squares"][0], "r")
        self.assertEqual(position["squares"][63], "R")
        self.assertTrue(position["white_to_move"])
        self.assertEqual(position["castling"], "KQkq")

    def test_split_line_with_label(self):
        line = "8/8/R2k4/4r1p1/8/5K2/5P2/8 b - - 7 59 Check White\n"
        self.assertEqual(
            fen.split_line(line),
            ("8/8/R2k4/4r1p1/8/5K2/5P2/8 b - - 7 59", "Check White"),
        )

    def test_split_line_without_label(self):
        self.assertEqual(fen.split_line(START), (START, None))

    def test_rejects_invalid(self):
        invalid = [
            "",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1",
            "rnbqkbnr/pppppppp/9/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/ppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNX w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ1BNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkk - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e5 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - -1 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 0",
        ]
        for line in invalid:
            with self.subTest(line=line), self.assertRaises(ValueError):
                fen.parse_fen(line)


class TestEncode(unittest.TestCase):
    def test_start_position(self):
        encoded = fen.encode(START)
        self.assertEqual(encoded.shape, (fen.INPUT_SIZE,))
        self.assertEqual(encoded.dtype, np.uint8)
        self.assertEqual(encoded[:fen.BOARD_SIZE].sum(), 32)
        self.assertEqual(encoded[plane("r") + 0], 1)
        self.assertEqual(encoded[plane("K") + 60], 1)
        self.assertEqual(encoded[fen.BOARD_SIZE], 1)
        np.testing.assert_array_equal(encoded[fen.BOARD_SIZE + 1:], [1, 1, 1, 1])

    def test_kings_only_black_to_move(self):
        encoded = fen.encode(KINGS_ONLY)
        self.assertEqual(encoded.sum(), 2)
        self.assertEqual(encoded[plane("k") + 56], 1)
        self.assertEqual(encoded[plane("K") + 58], 1)
        self.assertEqual(encoded[fen.BOARD_SIZE], 0)

    def test_partial_castling(self):
        encoded = fen.encode("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1")
        np.testing.assert_array_equal(encoded[fen.BOARD_SIZE + 1:], [1, 0, 0, 1])

    def test_encode_many_matches_encode(self):
        encoded = fen.encode_many([START, KINGS_ONLY])
        np.testing.assert_array_equal(encoded[0], fen.encode(START))
        np.testing.assert_array_equal(encoded[1], fen.encode(KINGS_ONLY))


if __name__ == "__main__":
    unittest.main()
