import os

import numpy as np

from my_torch import activations, config, losses, serialization
from my_torch.layers import Dense, Dropout
from my_torch.network import Network


def build_layers(specs, input_size, rng):
    layers = []
    size = input_size
    for spec in specs:
        params = dict(spec)
        kind = params.pop("type")
        if kind == "dense":
            output_size = params.pop("size")
            if not isinstance(output_size, int) or output_size <= 0:
                raise ValueError(f"dense size must be a positive integer, got {output_size}")
            layers.append(Dense.create(size, output_size, params.pop("initializer"), rng, **params))
            size = output_size
        elif kind == "dropout":
            layers.append(Dropout(params["rate"], rng))
        else:
            layers.append(activations.get(kind, **params))
    if not any(isinstance(layer, Dense) for layer in layers):
        raise ValueError("a network needs at least one dense layer")
    return layers


def build(spec, training, seed):
    rng = np.random.default_rng(seed)
    layers = build_layers(spec["layers"], spec["input_size"], rng)
    metadata = {
        "classes": spec["classes"],
        "input_size": spec["input_size"],
        "seed": seed,
        "training": training,
    }
    return Network(layers, losses.get(**spec["loss"]), metadata)


def generate(path, count, output_dir):
    spec = config.load(path)
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        training_path = os.path.join(os.path.dirname(path), spec["training"])
        training = config.load(training_path)
        networks = [build(spec, training, spec["seed"] + index) for index in range(1, count + 1)]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid config '{path}': {error}") from error
    paths = []
    for index, network in enumerate(networks, start=1):
        output = os.path.join(output_dir, f"{name}_{index}.nn")
        serialization.save(network, output)
        paths.append(output)
    return paths
