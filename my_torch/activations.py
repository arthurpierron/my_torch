import numpy as np


class ReLU:
    def forward(self, inputs):
        self.mask = inputs > 0
        return inputs * self.mask

    def backward(self, grad_output):
        return grad_output * self.mask


class LeakyReLU:
    def __init__(self, alpha):
        self.alpha = alpha

    def forward(self, inputs):
        self.slopes = np.where(inputs > 0, 1.0, self.alpha).astype(inputs.dtype)
        return inputs * self.slopes

    def backward(self, grad_output):
        return grad_output * self.slopes


class Sigmoid:
    def forward(self, inputs):
        self.outputs = 0.5 * (1.0 + np.tanh(0.5 * inputs))
        return self.outputs

    def backward(self, grad_output):
        return grad_output * self.outputs * (1.0 - self.outputs)


class Tanh:
    def forward(self, inputs):
        self.outputs = np.tanh(inputs)
        return self.outputs

    def backward(self, grad_output):
        return grad_output * (1.0 - self.outputs ** 2)


class Softmax:
    def forward(self, inputs):
        exps = np.exp(inputs - inputs.max(axis=1, keepdims=True))
        self.outputs = exps / exps.sum(axis=1, keepdims=True)
        return self.outputs

    def backward(self, grad_output):
        dot = (grad_output * self.outputs).sum(axis=1, keepdims=True)
        return self.outputs * (grad_output - dot)


ACTIVATIONS = {
    "relu": ReLU,
    "leaky_relu": LeakyReLU,
    "sigmoid": Sigmoid,
    "tanh": Tanh,
    "softmax": Softmax,
}


def get(name, **params):
    if name not in ACTIVATIONS:
        raise ValueError(f"unknown activation: {name}")
    return ACTIVATIONS[name](**params)
