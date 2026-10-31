import numpy as np


def he_normal(shape, rng):
    std = np.sqrt(2.0 / shape[0])
    return rng.normal(0.0, std, shape).astype(np.float32)


def he_uniform(shape, rng):
    limit = np.sqrt(6.0 / shape[0])
    return rng.uniform(-limit, limit, shape).astype(np.float32)


def xavier_normal(shape, rng):
    std = np.sqrt(2.0 / (shape[0] + shape[1]))
    return rng.normal(0.0, std, shape).astype(np.float32)


def xavier_uniform(shape, rng):
    limit = np.sqrt(6.0 / (shape[0] + shape[1]))
    return rng.uniform(-limit, limit, shape).astype(np.float32)


def lecun_normal(shape, rng):
    std = np.sqrt(1.0 / shape[0])
    return rng.normal(0.0, std, shape).astype(np.float32)


def lecun_uniform(shape, rng):
    limit = np.sqrt(3.0 / shape[0])
    return rng.uniform(-limit, limit, shape).astype(np.float32)


def uniform(shape, rng, limit):
    return rng.uniform(-limit, limit, shape).astype(np.float32)


INITIALIZERS = {
    "he_normal": he_normal,
    "he_uniform": he_uniform,
    "xavier_normal": xavier_normal,
    "xavier_uniform": xavier_uniform,
    "lecun_normal": lecun_normal,
    "lecun_uniform": lecun_uniform,
    "uniform": uniform,
}


def get(name):
    if name not in INITIALIZERS:
        raise ValueError(f"unknown initializer: {name}")
    return INITIALIZERS[name]
