import unittest

import numpy as np

from my_torch import metrics

CLASSES = ["a", "b", "c"]
TARGETS = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
PREDICTIONS = np.array([0, 0, 0, 1, 1, 1, 0, 2, 2, 1])


class TestMetrics(unittest.TestCase):
    def test_confusion_matrix(self):
        np.testing.assert_array_equal(
            metrics.confusion_matrix(TARGETS, PREDICTIONS, 3),
            [[3, 1, 0], [1, 2, 0], [0, 1, 2]],
        )

    def test_scores(self):
        result = metrics.report(TARGETS, PREDICTIONS, CLASSES)
        self.assertAlmostEqual(result["accuracy"], 0.7)
        a = result["classes"]["a"]
        self.assertAlmostEqual(a["precision"], 3 / 4)
        self.assertAlmostEqual(a["recall"], 3 / 4)
        self.assertAlmostEqual(a["f1"], 3 / 4)
        self.assertEqual(a["support"], 4)
        b = result["classes"]["b"]
        self.assertAlmostEqual(b["precision"], 2 / 4)
        self.assertAlmostEqual(b["recall"], 2 / 3)
        self.assertAlmostEqual(b["f1"], 2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
        c = result["classes"]["c"]
        self.assertAlmostEqual(c["precision"], 1.0)
        self.assertAlmostEqual(c["recall"], 2 / 3)
        expected_macro = np.mean([a["f1"], b["f1"], c["f1"]])
        self.assertAlmostEqual(result["macro_f1"], expected_macro)

    def test_perfect(self):
        result = metrics.report(TARGETS, TARGETS, CLASSES)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 1.0)

    def test_class_never_predicted(self):
        result = metrics.report(np.array([0, 1, 2]), np.array([0, 0, 0]), CLASSES)
        self.assertEqual(result["classes"]["b"]["precision"], 0.0)
        self.assertEqual(result["classes"]["b"]["f1"], 0.0)

    def test_always_majority_class(self):
        targets = np.array([0] * 8 + [1, 2])
        result = metrics.report(targets, np.zeros(10, dtype=int), CLASSES)
        self.assertAlmostEqual(result["accuracy"], 0.8)
        self.assertLess(result["macro_f1"], 0.4)


if __name__ == "__main__":
    unittest.main()
