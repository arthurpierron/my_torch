import unittest

import numpy as np

from my_torch import activations, losses, optimizers
from my_torch.layers import Dense
from my_torch.network import Network

SEED = 0
HIDDEN_SIZE = 8
LEARNING_RATE = 0.5
STEPS = 2000


class TestXor(unittest.TestCase):
    def test_learns_xor(self):
        rng = np.random.default_rng(SEED)
        inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
        targets = np.array([0, 1, 1, 0])
        layers = [
            Dense.create(2, HIDDEN_SIZE, "xavier_normal", rng),
            activations.Tanh(),
            Dense.create(HIDDEN_SIZE, 2, "xavier_normal", rng),
        ]
        network = Network(layers, losses.CrossEntropy())
        optimizer = optimizers.SGD(LEARNING_RATE, momentum=0.0, weight_decay=0.0)
        first_loss = network.compute_loss(inputs, targets)
        for _ in range(STEPS):
            network.compute_loss(inputs, targets)
            network.backward()
            optimizer.step(network.parameters())
        self.assertLess(network.compute_loss(inputs, targets), first_loss)
        np.testing.assert_array_equal(network.predict(inputs), targets)


if __name__ == "__main__":
    unittest.main()
