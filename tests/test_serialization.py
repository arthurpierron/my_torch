import os
import tempfile
import unittest

import numpy as np

from my_torch import activations, losses, serialization
from my_torch.layers import Dense, Dropout
from my_torch.network import Network

SEED = 0


class TestSerialization(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.directory.name, "my_torch_network_test.nn")

    def tearDown(self):
        self.directory.cleanup()

    def test_round_trip_keeps_predictions(self):
        rng = np.random.default_rng(SEED)
        layers = [
            Dense.create(6, 8, "he_normal", rng),
            activations.LeakyReLU(0.05),
            Dropout(0.3, rng),
            Dense.create(8, 8, "xavier_uniform", rng),
            activations.Tanh(),
            Dense.create(8, 8, "lecun_normal", rng),
            activations.Sigmoid(),
            Dense.create(8, 5, "he_uniform", rng),
            activations.ReLU(),
        ]
        metadata = {"classes": ["a", "b", "c", "d", "e"], "input_size": 6}
        network = Network(layers, losses.CrossEntropy([1.0, 2.0, 1.0, 3.0, 1.0]), metadata)
        inputs = rng.normal(size=(10, 6)).astype(np.float32)
        serialization.save(network, self.path)
        loaded = serialization.load(self.path)
        self.assertTrue(os.path.exists(self.path))
        np.testing.assert_array_equal(loaded.predict_proba(inputs), network.predict_proba(inputs))
        self.assertEqual(loaded.metadata, metadata)
        self.assertEqual([type(layer) for layer in loaded.layers], [type(layer) for layer in layers])
        self.assertEqual(loaded.layers[1].alpha, 0.05)
        self.assertEqual(loaded.layers[2].rate, 0.3)
        np.testing.assert_array_equal(loaded.loss.class_weights, network.loss.class_weights)
        self.assertEqual(loaded.layers[0].weights.dtype, np.float32)

    def test_round_trip_mse(self):
        rng = np.random.default_rng(SEED)
        network = Network([Dense.create(3, 2, "he_normal", rng)], losses.MSE())
        serialization.save(network, self.path)
        self.assertIsInstance(serialization.load(self.path).loss, losses.MSE)

    def test_loaded_network_can_train(self):
        rng = np.random.default_rng(SEED)
        network = Network([Dense.create(3, 2, "he_normal", rng)], losses.CrossEntropy())
        serialization.save(network, self.path)
        loaded = serialization.load(self.path, rng)
        loaded.compute_loss(np.ones((4, 3), dtype=np.float32), np.array([0, 1, 0, 1]))
        loaded.backward()
        self.assertEqual(len(loaded.parameters()), 2)

    def test_invalid_files(self):
        with open(self.path, "w") as file:
            file.write("not a network\n")
        with self.assertRaises(ValueError):
            serialization.load(self.path)
        with self.assertRaises(ValueError):
            serialization.load(os.path.join(self.directory.name, "missing.nn"))


if __name__ == "__main__":
    unittest.main()
