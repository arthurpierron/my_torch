#!/usr/bin/env python3
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from analyzer import fen, labels

SPLITS = ["train", "val", "test"]


def read_dataset(dataset_dirs, classes):
    positions, targets, sources, source_names = [], [], [], []
    seen = set()
    duplicates = 0
    paths = [(path, directory) for directory in dataset_dirs
             for path in sorted(glob.glob(os.path.join(directory, "*", "*.txt")))]
    for path, directory in paths:
        name = os.path.relpath(os.path.splitext(path)[0], directory)
        source_names.append(name)
        with open(path) as file:
            for line in file:
                if not line.strip():
                    continue
                position, label = fen.split_line(line)
                key = " ".join(position.split()[:3])
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                positions.append(position)
                targets.append(labels.to_index(label, classes))
                sources.append(len(source_names) - 1)
    return positions, np.array(targets), np.array(sources), source_names, duplicates


def stratified_split(targets, sources, ratios, rng):
    indices = {split: [] for split in SPLITS}
    groups = targets * (sources.max() + 1) + sources
    for group in np.unique(groups):
        members = rng.permutation(np.flatnonzero(groups == group))
        n_train = round(len(members) * ratios["train"])
        n_val = round(len(members) * ratios["val"])
        indices["train"].append(members[:n_train])
        indices["val"].append(members[n_train:n_train + n_val])
        indices["test"].append(members[n_train + n_val:])
    return {split: rng.permutation(np.concatenate(parts)) for split, parts in indices.items()}


def main():
    parser = argparse.ArgumentParser(description="Deduplicate, encode and split the dataset.")
    parser.add_argument("config", nargs="?", default="configs/data.conf")
    args = parser.parse_args()
    with open(args.config) as file:
        config = json.load(file)
    if abs(sum(config["ratios"][split] for split in SPLITS) - 1) > 1e-9:
        sys.exit("ratios must sum to 1")

    dataset_dirs = config["dataset_dir"]
    if isinstance(dataset_dirs, str):
        dataset_dirs = [dataset_dirs]
    classes = config.get("classes", labels.CLASSES)
    positions, targets, sources, source_names, duplicates = read_dataset(dataset_dirs, classes)
    print(f"positions: {len(positions)} kept, {duplicates} duplicates removed")
    inputs = fen.encode_many(positions)
    rng = np.random.default_rng(config["seed"])
    splits = stratified_split(targets, sources, config["ratios"], rng)

    arrays = {"classes": np.array(classes), "source_names": np.array(source_names)}
    for split, index in splits.items():
        arrays[f"X_{split}"] = inputs[index]
        arrays[f"y_{split}"] = targets[index]
        arrays[f"source_{split}"] = sources[index]
        print(f"{split}: {len(index)}")
    os.makedirs(os.path.dirname(config["output"]) or ".", exist_ok=True)
    np.savez_compressed(config["output"], **arrays)
    print(f"saved to {config['output']}")


if __name__ == "__main__":
    main()
