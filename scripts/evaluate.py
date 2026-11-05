#!/usr/bin/env python3
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from analyzer import augment, modes
from my_torch import metrics

BATCH = 4096


def predict(network, inputs):
    network.set_training(False)
    return np.concatenate([
        network.predict(inputs[start:start + BATCH].astype(np.float32))
        for start in range(0, len(inputs), BATCH)
    ])


def print_report(title, result, classes):
    print(f"\n{title}: accuracy={result['accuracy']:.4f} macro_f1={result['macro_f1']:.4f}")
    print(f"{'class':<16}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for name in classes:
        scores = result["classes"][name]
        print(f"{name:<16}{scores['precision']:>10.4f}{scores['recall']:>10.4f}"
              f"{scores['f1']:>10.4f}{int(scores['support']):>10}")


def print_confusion(matrix, classes):
    short = [name.replace("Checkmate", "Mate").replace("White", "W").replace("Black", "B") for name in classes]
    print("\nconfusion matrix (rows = expected, columns = predicted)")
    print(f"{'':<16}" + "".join(f"{name:>10}" for name in short))
    for name, row in zip(classes, matrix):
        print(f"{name:<16}" + "".join(f"{count:>10}" for count in row))


def main():
    parser = argparse.ArgumentParser(description="Evaluate a network on the prepared dataset.")
    parser.add_argument("network")
    parser.add_argument("--data", default="data/dataset.npz")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--output", metavar="JSON")
    parser.add_argument("--plain", action="store_true", help="predict without averaging over the color flip")
    args = parser.parse_args()

    network, classes = modes.load_network(args.network)
    classes = list(classes)
    data = np.load(args.data)
    targets = data[f"y_{args.split}"]
    inputs = data[f"X_{args.split}"]
    predictions = predict(network, inputs) if args.plain else augment.predict(network, inputs, classes, BATCH)
    pieces = np.array([os.path.basename(name) for name in data["source_names"]])[data[f"source_{args.split}"]]

    result = metrics.report(targets, predictions, classes)
    result["by_source"] = {
        source: metrics.report(targets[pieces == source], predictions[pieces == source], classes)
        for source in sorted(set(pieces))
    }
    print(f"{args.network} on {args.split} ({len(targets)} positions)")
    print_report("overall", result, classes)
    print_confusion(result["confusion_matrix"], classes)
    for source, sub in result["by_source"].items():
        print_report(source, sub, classes)
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as file:
            json.dump(dict(result, network=args.network, split=args.split, symmetric=not args.plain), file, indent=2)
        print(f"\nreport saved to {args.output}")


if __name__ == "__main__":
    main()
