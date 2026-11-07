#!/usr/bin/env python3
import argparse
import csv
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from bonus.parallel import ParallelNetwork
from my_torch import config, generator, optimizers


def measure(args, workers):
    spec = config.load(args.network)
    training = config.load(os.path.join(os.path.dirname(args.network), spec["training"]))
    network = generator.build(spec, training, training["seed"])
    data = np.load(args.data)
    inputs, targets = data["X_train"][:args.positions], data["y_train"][:args.positions]
    optimizer = optimizers.get(**training["optimizer"])
    rng = np.random.default_rng(training["seed"])
    batch = training["batch_size"]
    if workers == 0:
        start = time.perf_counter()
        network.train_epoch(inputs, targets, optimizer, batch, rng)
        return time.perf_counter() - start
    with ParallelNetwork(network, workers, batch, training["seed"]) as parallel:
        parallel.share(inputs, targets)
        start = time.perf_counter()
        parallel.train_epoch(inputs, targets, optimizer, batch, rng)
        return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description="Time one training epoch for several process counts.")
    parser.add_argument("--network", default="configs/basic_network.conf")
    parser.add_argument("--data", default="data/dataset.npz")
    parser.add_argument("--positions", type=int, required=True)
    parser.add_argument("--setups", nargs="+", required=True, metavar="WORKERSxTHREADS",
                        help="0xT is one process with T BLAS threads, WxT is W worker processes with T threads each")
    parser.add_argument("--output", required=True, metavar="CSV")
    parser.add_argument("--run", metavar="WORKERSxTHREADS", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.run:
        print(measure(args, int(args.run.split("x")[0])))
        return
    rows = []
    for setup in args.setups:
        workers, threads = (int(value) for value in setup.split("x"))
        env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads))
        command = [sys.executable, __file__, "--network", args.network, "--data", args.data,
                   "--positions", str(args.positions), "--setups", setup, "--output", args.output, "--run", setup]
        seconds = float(subprocess.run(command, env=env, check=True, capture_output=True, text=True).stdout)
        rows.append({"workers": workers, "threads": threads, "seconds": seconds,
                     "positions_per_second": args.positions / seconds})
        print(f"{workers} workers x {threads} threads: {seconds:.1f}s "
              f"({rows[-1]['positions_per_second']:.0f} positions/s)", flush=True)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
