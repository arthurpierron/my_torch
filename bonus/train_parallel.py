#!/usr/bin/env python3
import argparse
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from analyzer import augment, modes
from bonus.parallel import ParallelNetwork
from my_torch import optimizers, serialization
from train import HistoryLog


def main():
    parser = argparse.ArgumentParser(description="Train a network on the prepared dataset with several processes.")
    parser.add_argument("network")
    parser.add_argument("--data", default="data/dataset.npz")
    parser.add_argument("--save", required=True, metavar="NN")
    parser.add_argument("--history", metavar="CSV")
    parser.add_argument("--augment", action="store_true", help="add the color-flipped train positions")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True, help="BLAS threads per worker")
    args = parser.parse_args()

    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    network, classes = modes.load_network(args.network)
    settings = modes.training_settings(network)
    rng = np.random.default_rng(settings["seed"])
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
    with ParallelNetwork(network, args.workers, settings["batch_size"], settings["seed"]) as parallel:
        parallel.fit(train, val, optimizer, settings, rng, on_epoch=on_epoch, on_batch=modes.progress())
    serialization.save(parallel, args.save)
    print(f"network saved to {args.save}")


if __name__ == "__main__":
    main()
