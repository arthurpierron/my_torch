import numpy as np

from my_torch import initializers


class Dense:
    def __init__(self, weights, biases):
        self.weights = weights
        self.biases = biases
        self.grad_weights = np.zeros_like(weights)
        self.grad_biases = np.zeros_like(biases)
        self.inputs = None

    @classmethod
    def create(cls, input_size, output_size, initializer, rng, **params):
        init = initializers.get(initializer)
        weights = init((input_size, output_size), rng, **params)
        biases = np.zeros(output_size, dtype=np.float32)
        return cls(weights, biases)

    def forward(self, inputs):
        self.inputs = inputs
        return inputs @ self.weights + self.biases

    def backward(self, grad_output):
        self.grad_weights = self.inputs.T @ grad_output
        self.grad_biases = grad_output.sum(axis=0)
        return grad_output @ self.weights.T

    def parameters(self):
        return [(self.weights, self.grad_weights), (self.biases, self.grad_biases)]


class Dropout:
    def __init__(self, rate, rng):
        if not 0 <= rate < 1:
            raise ValueError(f"dropout rate must be in [0, 1), got {rate}")
        self.rate = rate
        self.rng = rng
        self.training = False

    def forward(self, inputs):
        if not self.training:
            return inputs
        keep = 1.0 - self.rate
        self.mask = (self.rng.random(inputs.shape) < keep).astype(inputs.dtype) / keep
        return inputs * self.mask

    def backward(self, grad_output):
        if not self.training:
            return grad_output
        return grad_output * self.mask
