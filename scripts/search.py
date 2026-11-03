#!/usr/bin/env python3
import argparse
import csv
import json
import multiprocessing
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from my_torch import config, generator, metrics, optimizers
from train import HistoryLog

ARRAYS = ("X_train", "y_train", "X_val", "y_val")
RESULT_KEYS = ("epochs_run", "best_epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "seconds")


def sample(space, rng):
    params = {}
    for key, values in space.items():
        if isinstance(values, dict):
            low, high = values["log_uniform"]
            params[key] = float(np.exp(rng.uniform(np.log(low), np.log(high))))
        else:
            params[key] = values[rng.integers(len(values))]
    if "hidden_layers" in params:
        params["hidden"] = [params.pop("neurons")] * params.pop("hidden_layers")
    return params


def make_trials(conf, experiment, rng):
    if experiment == "random":
        space = conf["random"]["space"]
        return [dict(conf["base"], name=f"trial_{index:02d}", seed=conf["seed"] + index, **sample(space, rng))
                for index in range(1, conf["random"]["trials"] + 1)]
    if experiment not in conf["experiments"]:
        names = ", ".join(["random", *conf["experiments"]])
        raise ValueError(f"unknown experiment '{experiment}', expected one of: {names}")
    return [{**conf["base"], "seed": conf["seed"], **variant} for variant in conf["experiments"][experiment]]


def network_spec(template, params, class_weights):
    layers = []
    for size in params["hidden"]:
        layers.append({"type": "dense", "size": size, "initializer": params["initializer"]})
        activation = {"type": params["activation"]}
        if params["activation"] == "leaky_relu":
            activation["alpha"] = params["alpha"]
        layers.append(activation)
        if params["dropout"] > 0:
            layers.append({"type": "dropout", "rate": params["dropout"]})
    layers.append({"type": "dense", "size": len(template["classes"]), "initializer": params["initializer"]})
    loss = {"name": params["loss"]}
    if params["loss"] == "balanced_cross_entropy":
        loss = {"name": "cross_entropy", "class_weights": class_weights}
    return dict(template, layers=layers, loss=loss)


def training_settings(base, params):
    optimizer = dict(base["optimizer"], learning_rate=params["learning_rate"], weight_decay=params["weight_decay"])
    return dict(
        base,
        epochs=params["epochs"],
        batch_size=params["batch_size"],
        patience=params.get("patience", base["patience"]),
        schedule=params.get("schedule", base["schedule"]),
        optimizer=optimizer,
    )


def run_trial(job):
    params, spec, training, data_dir, history_path = job
    data = {name: np.load(os.path.join(data_dir, f"{name}.npy"), mmap_mode="r") for name in ARRAYS}
    network = generator.build(spec, training, params["seed"])
    rng = np.random.default_rng(params["seed"])
    log = HistoryLog(history_path)

    def on_epoch(record):
        log(record)
        print(f"{params['name']} epoch {record['epoch']}: val_loss={record['val_loss']:.4f} "
              f"val_accuracy={record['val_accuracy']:.4f} ({record['seconds']:.1f}s)", flush=True)

    start = time.perf_counter()
    optimizer = optimizers.get(**training["optimizer"])
    history = network.fit((data["X_train"], data["y_train"]), (data["X_val"], data["y_val"]),
                          optimizer, training, rng, on_epoch=on_epoch)
    seconds = time.perf_counter() - start
    batch = training["batch_size"]
    predictions = np.concatenate([network.predict(data["X_val"][i:i + batch].astype(np.float32))
                                  for i in range(0, len(data["X_val"]), batch)])
    report = metrics.report(np.asarray(data["y_val"]), predictions, spec["classes"])
    best = min(history, key=lambda record: record["val_loss"])
    row = {key: value for key, value in params.items() if key != "schedule"}
    row["hidden"] = "-".join(str(size) for size in params["hidden"])
    row["schedule"] = training["schedule"]["name"]
    row["patience"] = training["patience"]
    row.update(epochs_run=len(history), best_epoch=best["epoch"], train_loss=best["train_loss"],
               val_loss=best["val_loss"], val_accuracy=report["accuracy"],
               val_macro_f1=report["macro_f1"], seconds=seconds)
    return row


def prepare_data(path, fraction, rng, directory):
    data = np.load(path)
    for split in ("train", "val"):
        targets = data[f"y_{split}"]
        keep = rng.choice(len(targets), size=int(len(targets) * fraction), replace=False)
        np.save(os.path.join(directory, f"X_{split}.npy"), data[f"X_{split}"][keep])
        np.save(os.path.join(directory, f"y_{split}.npy"), targets[keep])
    targets = np.load(os.path.join(directory, "y_train.npy"))
    counts = np.bincount(targets)
    return (len(targets) / (len(counts) * counts)).tolist()


def write_results(rows, path):
    keys = dict.fromkeys(key for row in rows for key in row)
    columns = ["name"] + [key for key in keys if key != "name" and key not in RESULT_KEYS] + list(RESULT_KEYS)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Run a random search or a fixed comparison, in parallel.")
    parser.add_argument("experiment", help="'random' or a key of 'experiments' in the config")
    parser.add_argument("--config", default="configs/search.conf")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--subset", type=float)
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    conf = config.load(args.config)
    workers = args.workers or conf["workers"]
    threads = args.threads or conf["threads"]
    subset = args.subset or conf["subset"]
    network_path = os.path.join(os.path.dirname(args.config), conf["network"])
    template = config.load(network_path)
    base_training = config.load(os.path.join(os.path.dirname(network_path), template["training"]))
    trials = make_trials(conf, args.experiment, np.random.default_rng(conf["seed"]))
    output_dir = os.path.join(args.output_dir or conf["output_dir"], args.experiment)
    os.makedirs(os.path.join(output_dir, "histories"), exist_ok=True)

    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    with tempfile.TemporaryDirectory() as data_dir:
        class_weights = prepare_data(conf["data"], subset, np.random.default_rng(conf["seed"]), data_dir)
        jobs = [(params, network_spec(template, params, class_weights), training_settings(base_training, params),
                 data_dir, os.path.join(output_dir, "histories", f"{params['name']}.csv")) for params in trials]
        print(f"{args.experiment}: {len(jobs)} trials, {workers} workers x {threads} threads", flush=True)
        start = time.perf_counter()
        rows = []
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            for row in pool.imap_unordered(run_trial, jobs):
                rows.append(row)
                print(f"[{len(rows)}/{len(jobs)}] {row['name']} done: val_macro_f1={row['val_macro_f1']:.4f} "
                      f"({row['seconds']:.0f}s)", flush=True)
        wall = time.perf_counter() - start

    rows.sort(key=lambda row: row["val_macro_f1"], reverse=True)
    write_results(rows, os.path.join(output_dir, "results.csv"))
    summary = {"experiment": args.experiment, "trials": len(rows), "workers": workers, "threads": threads,
               "subset": subset, "wall_seconds": wall, "trial_seconds": sum(row["seconds"] for row in rows)}
    with open(os.path.join(output_dir, "summary.json"), "w") as file:
        json.dump(summary, file, indent=2)
    print(f"\n{'name':<24}{'hidden':<20}{'macro_f1':>10}{'accuracy':>10}{'epochs':>8}")
    for row in rows:
        print(f"{row['name']:<24}{row['hidden']:<20}{row['val_macro_f1']:>10.4f}{row['val_accuracy']:>10.4f}"
              f"{row['epochs_run']:>8}")
    print(f"\n{wall:.0f}s wall time for {summary['trial_seconds']:.0f}s of training, results in {output_dir}")


if __name__ == "__main__":
    main()
