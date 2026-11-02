#!/usr/bin/env python3
import argparse
import glob
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from analyzer import fen, labels


def read_dataset(dataset_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(dataset_dir, "*", "*.txt"))):
        source = os.path.splitext(os.path.basename(path))[0]
        with open(path) as file:
            for line in file:
                if line.strip():
                    position, label = fen.split_line(line)
                    rows.append((position, label, source))
    return rows


def print_stats(rows):
    by_class = Counter(label for _, label, _ in rows)
    by_source = Counter((source, label) for _, label, source in rows)
    sources = sorted({source for _, _, source in rows})
    encoded = {" ".join(position.split()[:3]) for position, _, _ in rows}
    duplicates = len(rows) - len(encoded)
    print(f"positions: {len(rows)}")
    print(f"duplicates (same board, side and castling): {duplicates}")
    print(f"{'class':<16}{'total':>9}{'share':>8}" + "".join(f"{s:>13}" for s in sources))
    for label in labels.CLASSES:
        counts = "".join(f"{by_source[(s, label)]:>13}" for s in sources)
        print(f"{label:<16}{by_class[label]:>9}{by_class[label] / len(rows):>8.1%}{counts}")
    return by_source, sources


def print_split_stats(path):
    import numpy as np

    data = np.load(path)
    classes = list(data["classes"])
    pieces = np.array([os.path.basename(name) for name in data["source_names"]])
    sources = sorted(set(pieces))
    for split in ["train", "val", "test"]:
        targets, origins = data[f"y_{split}"], pieces[data[f"source_{split}"]]
        print(f"\n{split}: {len(targets)} positions")
        print(f"{'class':<16}{'total':>9}{'share':>8}" + "".join(f"{s:>13}" for s in sources))
        for index, label in enumerate(classes):
            counts = "".join(
                f"{np.sum((targets == index) & (origins == s)):>13}" for s in sources
            )
            total = np.sum(targets == index)
            print(f"{label:<16}{total:>9}{total / len(targets):>8.1%}{counts}")


def plot(by_source, sources, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = [0] * len(labels.CLASSES)
    for source in sources:
        counts = [by_source[(source, label)] for label in labels.CLASSES]
        ax.bar(labels.CLASSES, counts, bottom=bottom, label=source)
        bottom = [b + c for b, c in zip(bottom, counts)]
    for x, total in enumerate(bottom):
        ax.text(x, total, f"{total:,}".replace(",", " "), ha="center", va="bottom")
    ax.set_title("Répartition du dataset par classe et par fichier source")
    ax.set_ylabel("Nombre de positions")
    ax.legend(title="Fichier source")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(f"plot saved to {output}")


def main():
    parser = argparse.ArgumentParser(description="Class and source distribution of the dataset.")
    parser.add_argument("dataset_dir")
    parser.add_argument("--plot", metavar="PNG")
    parser.add_argument("--splits", metavar="NPZ", help="dataset prepared by prepare_data.py")
    args = parser.parse_args()
    by_source, sources = print_stats(read_dataset(args.dataset_dir))
    if args.plot:
        plot(by_source, sources, args.plot)
    if args.splits:
        print_split_stats(args.splits)


if __name__ == "__main__":
    main()
