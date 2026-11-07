import unittest

import numpy as np

from bonus.parallel import ParallelNetwork
from my_torch import activations, losses, optimizers
from my_torch.layers import Dense
from my_torch.network import Network

SEED = 0
FEATURES = 12
CLASSES = 4
SAMPLES = 300
BATCH = 64


def network():
    rng = np.random.default_rng(SEED)
    layers = [Dense.create(FEATURES, 16, "he_normal", rng), activations.ReLU(), Dense.create(16, CLASSES, "he_normal", rng)]
    return Network(layers, losses.CrossEntropy())


def data():
    rng = np.random.default_rng(SEED)
    return rng.random((SAMPLES, FEATURES)).astype(np.float32), rng.integers(0, CLASSES, SAMPLES)


def sgd():
    return optimizers.SGD(0.1, momentum=0.0, weight_decay=0.0)


class TestParallel(unittest.TestCase):
    def test_same_updates_as_one_process(self):
        inputs, targets = data()
        plain = network()
        expected = plain.train_epoch(inputs, targets, sgd(), BATCH, np.random.default_rng(SEED))
        with ParallelNetwork(network(), 3, BATCH, SEED) as parallel:
            result = parallel.train_epoch(inputs, targets, sgd(), BATCH, np.random.default_rng(SEED))
        np.testing.assert_allclose(result, expected, rtol=1e-5)
        for (mine, _), (theirs, _) in zip(parallel.parameters(), plain.parameters()):
            np.testing.assert_allclose(mine, theirs, rtol=1e-4, atol=1e-6)

    def test_fit_with_more_workers_than_rows(self):
        inputs, targets = data()
        settings = {"batch_size": BATCH, "epochs": 2, "patience": 5, "schedule": {"name": "constant"}}
        with ParallelNetwork(network(), 4, BATCH, SEED) as parallel:
            history = parallel.fit((inputs[:66], targets[:66]), (inputs, targets), sgd(), settings,
                                   np.random.default_rng(SEED))
        self.assertEqual(len(history), 2)
        self.assertTrue(np.isfinite(history[-1]["train_loss"]))


if __name__ == "__main__":
    unittest.main()
