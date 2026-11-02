import json
import zipfile

import numpy as np

from my_torch import activations, losses
from my_torch.layers import Dense, Dropout
from my_torch.network import Network


def describe_layer(layer):
    if isinstance(layer, Dense):
        return {"type": "dense"}
    if isinstance(layer, Dropout):
        return {"type": "dropout", "rate": layer.rate}
    if isinstance(layer, activations.LeakyReLU):
        return {"type": "leaky_relu", "alpha": layer.alpha}
    for name, cls in activations.ACTIVATIONS.items():
        if type(layer) is cls:
            return {"type": name}
    raise ValueError(f"cannot save layer: {type(layer).__name__}")


def describe_loss(loss):
    for name, cls in losses.LOSSES.items():
        if type(loss) is cls:
            spec = {"name": name}
            if getattr(loss, "class_weights", None) is not None:
                spec["class_weights"] = loss.class_weights.tolist()
            return spec
    raise ValueError(f"cannot save loss: {type(loss).__name__}")


def build_layer(spec, index, arrays, rng):
    params = dict(spec)
    kind = params.pop("type")
    if kind == "dense":
        return Dense(arrays[f"weights_{index}"], arrays[f"biases_{index}"])
    if kind == "dropout":
        return Dropout(params["rate"], rng)
    return activations.get(kind, **params)


def save(network, path):
    architecture = {
        "layers": [describe_layer(layer) for layer in network.layers],
        "loss": describe_loss(network.loss),
        "metadata": network.metadata,
    }
    arrays = {"architecture": np.array(json.dumps(architecture))}
    for index, layer in enumerate(network.layers):
        if isinstance(layer, Dense):
            arrays[f"weights_{index}"] = layer.weights
            arrays[f"biases_{index}"] = layer.biases
    with open(path, "wb") as file:
        np.savez_compressed(file, **arrays)


def load(path, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        architecture = json.loads(str(arrays["architecture"]))
        layers = [build_layer(spec, i, arrays, rng) for i, spec in enumerate(architecture["layers"])]
        loss = losses.get(**architecture["loss"])
        metadata = architecture["metadata"]
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        raise ValueError(f"cannot load network '{path}': {error}") from error
    return Network(layers, loss, metadata)
