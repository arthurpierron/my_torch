#!/usr/bin/env python3
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def speedups(path):
    with open(path, newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["threads"] == "1"]
    base = next(float(row["seconds"]) for row in rows if row["workers"] == "0")
    points = sorted((max(int(row["workers"]), 1), base / float(row["seconds"])) for row in rows)
    return [x for x, _ in points], [y for _, y in points]


def main():
    parser = argparse.ArgumentParser(description="Plot the speedup of parallel training against one process.")
    parser.add_argument("results", nargs="+", metavar="LABEL=CSV")
    parser.add_argument("--output", required=True, metavar="PNG")
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(8, 5))
    top = 1
    for item in args.results:
        label, path = item.split("=", 1)
        workers, gains = speedups(path)
        ax.plot(workers, gains, "o-", label=label)
        top = max(top, max(workers))
    ax.plot([1, top], [1, top], "--", color="grey", label="idéal")
    ax.set_xlabel("Processus (1 thread de calcul chacun)")
    ax.set_ylabel("Accélération par rapport à 1 processus")
    ax.set_title("Entraînement d'un réseau réparti sur plusieurs processus")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"plot saved to {args.output}")


if __name__ == "__main__":
    main()
