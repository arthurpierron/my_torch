import numpy as np


class SGD:
    def __init__(self, learning_rate, momentum, weight_decay):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities = None

    def step(self, parameters):
        if self.velocities is None:
            self.velocities = [np.zeros_like(param) for param, _ in parameters]
        for (param, grad), velocity in zip(parameters, self.velocities):
            grad = grad + self.weight_decay * param
            velocity *= self.momentum
            velocity -= self.learning_rate * grad
            param += velocity


class Adam:
    def __init__(self, learning_rate, beta1, beta2, epsilon, weight_decay):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.means = None
        self.squares = None
        self.steps = 0

    def step(self, parameters):
        if self.means is None:
            self.means = [np.zeros_like(param) for param, _ in parameters]
            self.squares = [np.zeros_like(param) for param, _ in parameters]
        self.steps += 1
        mean_correction = 1 - self.beta1 ** self.steps
        square_correction = 1 - self.beta2 ** self.steps
        for (param, grad), mean, square in zip(parameters, self.means, self.squares):
            grad = grad + self.weight_decay * param
            mean *= self.beta1
            mean += (1 - self.beta1) * grad
            square *= self.beta2
            square += (1 - self.beta2) * grad ** 2
            param -= self.learning_rate * (mean / mean_correction) \
                / (np.sqrt(square / square_correction) + self.epsilon)


def constant(learning_rate, epoch, epochs):
    return learning_rate


def step_decay(learning_rate, epoch, epochs, step_size, factor):
    return learning_rate * factor ** (epoch // step_size)


def cosine(learning_rate, epoch, epochs):
    return learning_rate * 0.5 * (1 + np.cos(np.pi * epoch / epochs))


OPTIMIZERS = {
    "sgd": SGD,
    "adam": Adam,
}

SCHEDULES = {
    "constant": constant,
    "step_decay": step_decay,
    "cosine": cosine,
}


def get(name, **params):
    if name not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer: {name}")
    return OPTIMIZERS[name](**params)


def get_schedule(name):
    if name not in SCHEDULES:
        raise ValueError(f"unknown schedule: {name}")
    return SCHEDULES[name]
