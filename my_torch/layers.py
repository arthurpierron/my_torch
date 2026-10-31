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
