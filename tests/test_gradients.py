import unittest

import numpy as np

from my_torch import activations, losses
from my_torch.layers import Dense
from my_torch.network import Network

SEED = 0
STEP = 1e-6
TOLERANCE = 1e-6


def numeric_grad(compute, values):
    grad = np.zeros_like(values)
    for index in np.ndindex(values.shape):
        old = values[index]
        values[index] = old + STEP
        plus = compute()
        values[index] = old - STEP
        minus = compute()
        values[index] = old
        grad[index] = (plus - minus) / (2 * STEP)
    return grad


def relative_error(a, b):
    return np.max(np.abs(a - b) / np.maximum(1e-12, np.abs(a) + np.abs(b)))


def dense(input_size, output_size, rng):
    layer = Dense.create(input_size, output_size, "xavier_normal", rng)
    layer.weights = layer.weights.astype(np.float64)
    layer.biases = rng.normal(size=output_size)
    return layer


class TestActivations(unittest.TestCase):
    def test_backward_matches_numeric(self):
        rng = np.random.default_rng(SEED)
        params = {"leaky_relu": {"alpha": 0.1}}
        for name in activations.ACTIVATIONS:
            with self.subTest(activation=name):
                act = activations.get(name, **params.get(name, {}))
                inputs = rng.normal(size=(4, 5))
                inputs[np.abs(inputs) < 1e-2] = 0.5
                weights = rng.normal(size=(4, 5))

                def compute():
                    return float((act.forward(inputs) * weights).sum())

                act.forward(inputs)
                analytic = act.backward(weights)
                numeric = numeric_grad(compute, inputs)
                self.assertLess(relative_error(analytic, numeric), TOLERANCE)


class TestNetwork(unittest.TestCase):
    def check_network(self, network, inputs, targets):
        def compute():
            return network.compute_loss(inputs, targets)

        compute()
        grad_inputs = network.backward()
        self.assertLess(relative_error(grad_inputs, numeric_grad(compute, inputs)), TOLERANCE)
        for i, layer in enumerate(network.layers):
            if not isinstance(layer, Dense):
                continue
            for name in ("weights", "biases"):
                with self.subTest(layer=i, param=name):
                    compute()
                    network.backward()
                    analytic = getattr(layer, f"grad_{name}").copy()
                    numeric = numeric_grad(compute, getattr(layer, name))
                    self.assertLess(relative_error(analytic, numeric), TOLERANCE)

    def test_cross_entropy(self):
        rng = np.random.default_rng(SEED)
        layers = [dense(6, 8, rng), activations.ReLU(), dense(8, 7, rng), activations.Tanh(), dense(7, 5, rng)]
        network = Network(layers, losses.CrossEntropy())
        inputs = rng.normal(size=(10, 6))
        targets = rng.integers(0, 5, size=10)
        self.check_network(network, inputs, targets)

    def test_weighted_cross_entropy(self):
        rng = np.random.default_rng(SEED)
        class_weights = rng.uniform(0.5, 2.0, size=5)
        network = Network([dense(6, 5, rng)], losses.CrossEntropy(class_weights))
        inputs = rng.normal(size=(10, 6))
        targets = rng.integers(0, 5, size=10)
        self.check_network(network, inputs, targets)

    def test_mse(self):
        rng = np.random.default_rng(SEED)
        layers = [dense(4, 6, rng), activations.Sigmoid(), dense(6, 3, rng)]
        network = Network(layers, losses.MSE())
        inputs = rng.normal(size=(8, 4))
        targets = rng.normal(size=(8, 3))
        self.check_network(network, inputs, targets)

    def test_predict_proba_sums_to_one(self):
        rng = np.random.default_rng(SEED)
        network = Network([dense(6, 5, rng)], losses.CrossEntropy())
        probs = network.predict_proba(rng.normal(size=(10, 6)))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()
