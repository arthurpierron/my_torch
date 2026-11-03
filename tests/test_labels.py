import unittest

import numpy as np

from analyzer import labels


class TestLabels(unittest.TestCase):
    def test_round_trip(self):
        for index, label in enumerate(labels.CLASSES):
            self.assertEqual(labels.to_index(label), index)
            self.assertEqual(labels.to_label(index), label)

    def test_to_indices(self):
        np.testing.assert_array_equal(
            labels.to_indices(["Nothing", "Checkmate Black", "Check White"]),
            [0, 4, 1],
        )

    def test_rejects_unknown(self):
        for label in ["Check", "check white", "Stalemate", ""]:
            with self.subTest(label=label), self.assertRaises(ValueError):
                labels.to_index(label)

    def test_to_medium(self):
        self.assertEqual(labels.to_medium("Nothing"), "Nothing")
        self.assertEqual(labels.to_medium("Check White"), "Check")
        self.assertEqual(labels.to_medium("Checkmate Black"), "Checkmate")


if __name__ == "__main__":
    unittest.main()
