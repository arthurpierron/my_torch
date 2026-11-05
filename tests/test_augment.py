import unittest

import numpy as np

from analyzer import augment, fen, labels
from my_torch import losses
from my_torch.layers import Dense
from my_torch.network import Network

SEED = 0

POSITION = "rnbqkbnr/pppp2pp/8/4pp1Q/3P4/4P3/PPP2PPP/RNB1KBNR b Kq - 1 3"
FLIPPED = "rnb1kbnr/ppp2ppp/4p3/3p4/4PP1q/8/PPPP2PP/RNBQKBNR w Qk - 1 3"


class TestFlipColors(unittest.TestCase):
    def test_matches_flipped_fen(self):
        inputs, targets = augment.flip_colors(fen.encode_many([POSITION]), labels.to_indices(["Check White"]))
        np.testing.assert_array_equal(inputs, fen.encode_many([FLIPPED]))
        self.assertEqual(labels.to_label(targets[0]), "Check Black")

    def test_twice_is_identity(self):
        inputs = fen.encode_many([POSITION, FLIPPED])
        targets = np.arange(len(labels.CLASSES))
        flipped = augment.flip_colors(*augment.flip_colors(inputs, targets[:2]))
        np.testing.assert_array_equal(flipped[0], inputs)
        np.testing.assert_array_equal(flipped[1], targets[:2])

    def test_labels_swap_colors(self):
        targets = np.arange(len(labels.CLASSES))
        _, flipped = augment.flip_colors(fen.encode_many([POSITION] * len(targets)), targets)
        self.assertEqual([labels.to_label(index) for index in flipped],
                         ["Nothing", "Check Black", "Check White", "Checkmate Black", "Checkmate White"])

    def test_colorless_classes_keep_order(self):
        np.testing.assert_array_equal(augment.color_order(["Nothing", "Check", "Checkmate"]), [0, 1, 2])


class TestPredict(unittest.TestCase):
    def test_averages_both_colors(self):
        rng = np.random.default_rng(SEED)
        network = Network([Dense.create(fen.INPUT_SIZE, len(labels.CLASSES), "he_normal", rng)], losses.CrossEntropy())
        inputs = fen.encode_many([POSITION, FLIPPED, POSITION])
        plain = network.predict_proba(inputs.astype(np.float32))
        flipped = network.predict_proba(augment.flip_inputs(inputs).astype(np.float32))[:, augment.LABEL_ORDER]
        np.testing.assert_array_equal(augment.predict(network, inputs, labels.CLASSES, 2), (plain + flipped).argmax(axis=1))


if __name__ == "__main__":
    unittest.main()
