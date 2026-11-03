import unittest

import numpy as np

from my_torch import optimizers

LEARNING_RATE = 0.1


def adam(weight_decay=0.0):
    return optimizers.Adam(LEARNING_RATE, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=weight_decay)


class TestSGD(unittest.TestCase):
    def test_plain_step(self):
        param = np.array([1.0, -2.0])
        grad = np.array([0.5, -1.0])
        optimizers.SGD(LEARNING_RATE, momentum=0.0, weight_decay=0.0).step([(param, grad)])
        np.testing.assert_allclose(param, [0.95, -1.9])

    def test_momentum_accelerates(self):
        param = np.array([0.0])
        grad = np.array([1.0])
        optimizer = optimizers.SGD(LEARNING_RATE, momentum=0.9, weight_decay=0.0)
        optimizer.step([(param, grad)])
        first_move = -param[0]
        optimizer.step([(param, grad)])
        self.assertGreater(-param[0] - first_move, first_move)

    def test_weight_decay_shrinks(self):
        param = np.array([2.0, -2.0])
        optimizers.SGD(LEARNING_RATE, momentum=0.0, weight_decay=0.5).step([(param, np.zeros(2))])
        np.testing.assert_allclose(param, [1.9, -1.9])


class TestAdam(unittest.TestCase):
    def test_first_step_size_is_learning_rate(self):
        param = np.array([1.0, 1.0])
        grad = np.array([100.0, -0.01])
        adam().step([(param, grad)])
        np.testing.assert_allclose(param, [1.0 - LEARNING_RATE, 1.0 + LEARNING_RATE], rtol=1e-5)

    def test_minimizes_quadratic(self):
        param = np.array([5.0, -3.0])
        optimizer = adam()
        for _ in range(500):
            optimizer.step([(param, 2 * param)])
        np.testing.assert_allclose(param, [0.0, 0.0], atol=1e-2)

    def test_weight_decay_shrinks(self):
        param = np.array([2.0])
        adam(weight_decay=0.5).step([(param, np.zeros(1))])
        self.assertLess(param[0], 2.0)

    def test_keeps_float32(self):
        param = np.ones(3, dtype=np.float32)
        adam().step([(param, np.ones(3, dtype=np.float32))])
        self.assertEqual(param.dtype, np.float32)


class TestSchedules(unittest.TestCase):
    def test_constant(self):
        self.assertEqual(optimizers.constant(LEARNING_RATE, 7, 10), LEARNING_RATE)

    def test_step_decay(self):
        rates = [optimizers.step_decay(1.0, epoch, 10, step_size=2, factor=0.5) for epoch in range(5)]
        self.assertEqual(rates, [1.0, 1.0, 0.5, 0.5, 0.25])

    def test_cosine(self):
        self.assertAlmostEqual(optimizers.cosine(1.0, 0, 10), 1.0)
        self.assertAlmostEqual(optimizers.cosine(1.0, 5, 10), 0.5)
        self.assertLess(optimizers.cosine(1.0, 9, 10), 0.1)

    def test_unknown_names(self):
        with self.assertRaises(ValueError):
            optimizers.get("nope")
        with self.assertRaises(ValueError):
            optimizers.get_schedule("nope")


if __name__ == "__main__":
    unittest.main()
