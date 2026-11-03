import os
import unittest

import numpy as np

from my_torch import activations, config, losses, optimizers
from my_torch.layers import Dense, Dropout
from my_torch.network import Network

SEED = 0
CLASSES = 3
FEATURES = 4
SAMPLES = 600
TRAIN_CONF = os.path.join(os.path.dirname(__file__), "..", "configs", "train.conf")
SETTINGS = {"batch_size": 32, "epochs": 20, "patience": 3, "schedule": {"name": "constant"}}


def blobs(rng):
    centers = rng.normal(scale=4.0, size=(CLASSES, FEATURES))
    targets = rng.integers(0, CLASSES, size=SAMPLES)
    inputs = centers[targets] + rng.normal(size=(SAMPLES, FEATURES))
    return inputs.astype(np.float32), targets


def network(rng, dropout=0.0):
    layers = [
        Dense.create(FEATURES, 16, "he_normal", rng),
        activations.ReLU(),
        Dropout(dropout, rng),
        Dense.create(16, CLASSES, "he_normal", rng),
    ]
    return Network(layers, losses.CrossEntropy())


def adam():
    return optimizers.Adam(0.01, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0)


class TestDropout(unittest.TestCase):
    def test_inactive_outside_training(self):
        layer = Dropout(0.5, np.random.default_rng(SEED))
        inputs = np.ones((4, 5))
        np.testing.assert_array_equal(layer.forward(inputs), inputs)
        np.testing.assert_array_equal(layer.backward(inputs), inputs)

    def test_training_drops_and_rescales(self):
        layer = Dropout(0.25, np.random.default_rng(SEED))
        layer.training = True
        outputs = layer.forward(np.ones((1000, 100)))
        self.assertAlmostEqual((outputs == 0).mean(), 0.25, delta=0.01)
        self.assertAlmostEqual(outputs.mean(), 1.0, delta=0.01)
        np.testing.assert_array_equal(layer.backward(np.ones((1000, 100))), outputs)

    def test_invalid_rate(self):
        with self.assertRaises(ValueError):
            Dropout(1.0, np.random.default_rng(SEED))

    def test_network_toggles_training(self):
        net = network(np.random.default_rng(SEED), dropout=0.5)
        net.set_training(True)
        self.assertTrue(net.layers[2].training)
        net.set_training(False)
        self.assertFalse(net.layers[2].training)


class TestFit(unittest.TestCase):
    def test_learns_blobs(self):
        rng = np.random.default_rng(SEED)
        inputs, targets = blobs(rng)
        net = network(rng, dropout=0.2)
        history = net.fit((inputs[:500], targets[:500]), (inputs[500:], targets[500:]), adam(), SETTINGS, rng)
        self.assertGreater(history[-1]["val_accuracy"], 0.9)
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
        self.assertFalse(net.layers[2].training)
        for key in ("epoch", "learning_rate", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds"):
            self.assertIn(key, history[0])

    def test_early_stopping_restores_best(self):
        rng = np.random.default_rng(SEED)
        inputs, targets = blobs(rng)
        noise = rng.integers(0, CLASSES, size=100)
        settings = dict(SETTINGS, epochs=50)
        net = network(rng)
        history = net.fit((inputs[:500], targets[:500]), (inputs[500:], noise), adam(), settings, rng)
        self.assertLess(len(history), settings["epochs"])
        best = min(record["val_loss"] for record in history)
        self.assertAlmostEqual(net.evaluate(inputs[500:], noise, settings["batch_size"])[0], best, places=5)

    def test_without_validation(self):
        rng = np.random.default_rng(SEED)
        inputs, targets = blobs(rng)
        history = network(rng).fit((inputs, targets), None, adam(), dict(SETTINGS, epochs=3), rng)
        self.assertEqual(len(history), 3)
        self.assertNotIn("val_loss", history[0])

    def test_reproducible(self):
        runs = []
        for _ in range(2):
            rng = np.random.default_rng(SEED)
            inputs, targets = blobs(rng)
            history = network(rng, dropout=0.2).fit((inputs, targets), None, adam(), dict(SETTINGS, epochs=3), rng)
            runs.append([record["train_loss"] for record in history])
        self.assertEqual(runs[0], runs[1])

    def test_on_batch_reports_progress(self):
        rng = np.random.default_rng(SEED)
        inputs, targets = blobs(rng)
        calls = []
        network(rng).fit((inputs, targets), None, adam(), dict(SETTINGS, epochs=2), rng,
                         on_batch=lambda done, total, loss: calls.append((done, total)))
        batches = -(-SAMPLES // SETTINGS["batch_size"])
        self.assertEqual(len(calls), 2 * batches)
        self.assertEqual(calls[batches - 1], (SAMPLES, SAMPLES))
        self.assertEqual(calls[0], (SETTINGS["batch_size"], SAMPLES))

    def test_mse_accepts_class_indices(self):
        rng = np.random.default_rng(SEED)
        outputs = rng.normal(size=(6, CLASSES))
        targets = rng.integers(0, CLASSES, size=6)
        loss = losses.MSE()
        self.assertAlmostEqual(loss.forward(outputs, targets), loss.forward(outputs, np.eye(CLASSES)[targets]))
        inputs, labels = blobs(rng)
        net = Network(network(rng).layers, losses.MSE())
        history = net.fit((inputs[:500], labels[:500]), (inputs[500:], labels[500:]), adam(), SETTINGS, rng)
        self.assertGreater(history[-1]["val_accuracy"], 0.9)

    def test_schedule_applied(self):
        rng = np.random.default_rng(SEED)
        inputs, targets = blobs(rng)
        settings = dict(SETTINGS, epochs=4, schedule={"name": "step_decay", "step_size": 2, "factor": 0.5})
        optimizer = adam()
        history = network(rng).fit((inputs, targets), None, optimizer, settings, rng)
        self.assertEqual([record["learning_rate"] for record in history], [0.01, 0.01, 0.005, 0.005])
        self.assertEqual(optimizer.learning_rate, 0.01)


class TestTrainConfig(unittest.TestCase):
    def test_train_conf_is_usable(self):
        settings = config.load(TRAIN_CONF)
        optimizers.get(**settings["optimizer"])
        optimizers.get_schedule(settings["schedule"]["name"])
        for key in ("seed", "batch_size", "epochs", "patience"):
            self.assertIn(key, settings)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            config.load("missing.conf")


if __name__ == "__main__":
    unittest.main()
