#!/usr/bin/env python3
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HISTORY_COLUMNS = ["epoch", "learning_rate", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds"]


def write_history(history, path):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=HISTORY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(history)


def read_history(path):
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    return {column: np.array([float(row[column]) if row.get(column) else np.nan for row in rows])
            for column in HISTORY_COLUMNS}


def read_json(path):
    with open(path) as file:
        return json.load(file)


def model_name(path):
    return os.path.splitext(os.path.basename(path))[0]


def save(fig, output):
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"plot saved to {output}")


def plot_curves(args):
    fig, ax = plt.subplots(figsize=(9, 5))
    for index, path in enumerate(args.histories):
        history = read_history(path)
        color = f"C{index}"
        ax.plot(history["epoch"], history[f"train_{args.metric}"], color=color, linestyle="--",
                label=f"{model_name(path)} (train)")
        if not np.all(np.isnan(history[f"val_{args.metric}"])):
            ax.plot(history["epoch"], history[f"val_{args.metric}"], color=color,
                    label=f"{model_name(path)} (validation)")
            values = history[f"val_{args.metric}"]
            best = np.nanargmin(values) if args.metric == "loss" else np.nanargmax(values)
            ax.plot(history["epoch"][best], values[best], "o", color=color)
    ax.set_xlabel("Époque")
    ax.set_ylabel(args.metric)
    ax.set_title(args.title or f"Courbes d'apprentissage ({args.metric})")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, args.output)


def plot_confusion(args):
    report = read_json(args.report)
    classes = list(report["classes"])
    matrix = np.array(report["confusion_matrix"])
    rates = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for row in range(len(classes)):
        for col in range(len(classes)):
            ax.text(col, row, f"{matrix[row, col]}\n{rates[row, col]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if rates[row, col] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Réponse prédite")
    ax.set_ylabel("Vraie réponse")
    ax.set_title(args.title or f"Matrice de confusion ({model_name(args.report)})")
    fig.colorbar(image, ax=ax, label="part de la vraie classe")
    save(fig, args.output)


def plot_classes(args):
    reports = [read_json(path) for path in args.reports]
    classes = list(reports[0]["classes"])
    width = 0.8 / len(reports)
    fig, ax = plt.subplots(figsize=(10, 5))
    for index, (path, report) in enumerate(zip(args.reports, reports)):
        values = [report["classes"][name][args.metric] for name in classes]
        x = np.arange(len(classes)) + (index - (len(reports) - 1) / 2) * width
        bars = ax.bar(x, values, width, label=f"{model_name(path)} (macro F1 {report['macro_f1']:.3f})")
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(args.metric)
    ax.set_title(args.title or f"{args.metric} par classe")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    save(fig, args.output)


def main():
    parser = argparse.ArgumentParser(description="Benchmark plots.")
    commands = parser.add_subparsers(dest="command", required=True)

    curves = commands.add_parser("curves", help="learning curves of one or more training histories (CSV)")
    curves.add_argument("histories", nargs="+")
    curves.add_argument("--metric", default="loss", choices=["loss", "accuracy"])
    curves.set_defaults(run=plot_curves)

    confusion = commands.add_parser("confusion", help="confusion matrix of an evaluation report (JSON)")
    confusion.add_argument("report")
    confusion.set_defaults(run=plot_confusion)

    classes = commands.add_parser("classes", help="per-class scores of one or more evaluation reports (JSON)")
    classes.add_argument("reports", nargs="+")
    classes.add_argument("--metric", default="f1", choices=["precision", "recall", "f1"])
    classes.set_defaults(run=plot_classes)

    for command in (curves, confusion, classes):
        command.add_argument("--output", required=True, metavar="PNG")
        command.add_argument("--title")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
