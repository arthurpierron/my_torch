import os
import sys
import time

import numpy as np

from analyzer import chessfile, fen, labels
from my_torch import config, optimizers, serialization
from my_torch.layers import Dropout

PREDICT_BATCH = 4096
DEFAULT_TRAIN_CONF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "train.conf")
TRAIN_KEYS = ("seed", "batch_size", "epochs", "patience", "val_ratio", "optimizer", "schedule")


def load_network(path):
    network = serialization.load(path)
    dense = [layer for layer in network.layers if hasattr(layer, "weights")]
    if not dense:
        raise ValueError(f"cannot load network '{path}': no dense layer")
    input_size = network.metadata.get("input_size", dense[0].weights.shape[0])
    if input_size != fen.INPUT_SIZE or dense[0].weights.shape[0] != fen.INPUT_SIZE:
        raise ValueError(f"network '{path}' expects {input_size} inputs, the analyzer produces {fen.INPUT_SIZE}")
    classes = network.metadata.get("classes", labels.CLASSES)
    if len(classes) != dense[-1].weights.shape[1]:
        raise ValueError(f"network '{path}' has {dense[-1].weights.shape[1]} outputs for {len(classes)} classes")
    return network, classes


def predict(args):
    network, classes = load_network(args["loadfile"])
    positions, _ = chessfile.read(args["chessfile"], with_labels=False)
    inputs = fen.encode_many(positions)
    network.set_training(False)
    for start in range(0, len(inputs), PREDICT_BATCH):
        batch = inputs[start:start + PREDICT_BATCH].astype(np.float32)
        for index in network.predict(batch):
            print(classes[index])


def training_settings(network):
    settings = network.metadata.get("training")
    if settings is None:
        settings = config.load(DEFAULT_TRAIN_CONF)
    missing = [key for key in TRAIN_KEYS if key not in settings]
    if missing:
        raise ValueError(f"training settings missing: {', '.join(missing)}")
    if not 0 <= settings["val_ratio"] < 1:
        raise ValueError(f"val_ratio must be in [0, 1), got {settings['val_ratio']}")
    return settings


def seed_dropout(network, rng):
    for layer in network.layers:
        if isinstance(layer, Dropout):
            layer.rng = rng


def split(inputs, targets, ratio, rng):
    order = rng.permutation(len(inputs))
    n_val = int(len(inputs) * ratio)
    train, val = order[n_val:], order[:n_val]
    if n_val == 0:
        return (inputs, targets), None
    return (inputs[train], targets[train]), (inputs[val], targets[val])


def print_epoch(record):
    line = f"epoch {record['epoch']}: train_loss={record['train_loss']:.4f}"
    if "val_loss" in record:
        line += f" val_loss={record['val_loss']:.4f} val_accuracy={record['val_accuracy']:.4f}"
    print(line + f" ({record['seconds']:.1f}s)", flush=True)


class Progress:
    def __init__(self, stream=sys.stderr):
        self.stream = stream
        self.done = None

    def __call__(self, done, total, loss):
        if self.done is None or done < self.done:
            self.start = time.perf_counter()
            self.shown = None
        self.done = done
        line = ""
        percent = done * 100 // total
        if done < total:
            if percent == self.shown:
                return
            remaining = (time.perf_counter() - self.start) * (total - done) / done
            line = f"  {percent:3d}% {done}/{total} loss={loss:.4f} remaining {remaining:.0f}s"
        self.shown = percent
        print(f"\r\033[K{line}", end="", file=self.stream, flush=True)


def progress():
    return Progress() if sys.stderr.isatty() else None


def train(args):
    network, classes = load_network(args["loadfile"])
    settings = training_settings(network)
    positions, names = chessfile.read(args["chessfile"], with_labels=True)
    targets = labels.to_indices(names, list(classes))
    inputs = fen.encode_many(positions)
    rng = np.random.default_rng(settings["seed"])
    seed_dropout(network, rng)
    train_set, val_set = split(inputs, targets, settings["val_ratio"], rng)
    optimizer = optimizers.get(**settings["optimizer"])
    network.fit(train_set, val_set, optimizer, settings, rng, on_epoch=print_epoch, on_batch=progress())
    network.metadata.setdefault("classes", list(classes))
    network.metadata.setdefault("input_size", fen.INPUT_SIZE)
    serialization.save(network, args["savefile"])
    print(f"network saved to {args['savefile']}")
