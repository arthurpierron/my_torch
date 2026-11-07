#!/usr/bin/env python3
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from analyzer import augment, modes
from my_torch import optimizers, serialization


class HistoryLog:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self.started = False

    def __call__(self, record):
        with open(self.path, "a" if self.started else "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(record))
            if not self.started:
                writer.writeheader()
            writer.writerow(record)
        self.started = True


def main():
    parser = argparse.ArgumentParser(description="Train a network on the prepared dataset.")
    parser.add_argument("network")
    parser.add_argument("--data", default="data/dataset.npz")
    parser.add_argument("--save", required=True, metavar="NN")
    parser.add_argument("--history", metavar="CSV")
    parser.add_argument("--augment", action="store_true", help="add the color-flipped train positions")
    args = parser.parse_args()

    network, classes = modes.load_network(args.network)
    settings = modes.training_settings(network)
    rng = np.random.default_rng(settings["seed"])
    modes.seed_dropout(network, rng)
    data = np.load(args.data)
    train = (data["X_train"], data["y_train"])
    if args.augment:
        flipped = augment.flip_colors(*train, classes)
        train = tuple(np.concatenate(pair) for pair in zip(train, flipped))
    val = (data["X_val"], data["y_val"])
    log = HistoryLog(args.history) if args.history else None

    def on_epoch(record):
        modes.print_epoch(record)
        if log is not None:
            log(record)

    optimizer = optimizers.get(**settings["optimizer"])
    network.fit(train, val, optimizer, settings, rng, on_epoch=on_epoch, on_batch=modes.progress())
    serialization.save(network, args.save)
    print(f"network saved to {args.save}")


if __name__ == "__main__":
    main()
