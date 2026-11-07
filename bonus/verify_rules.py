#!/usr/bin/env python3
import argparse
import collections
import glob
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from analyzer import fen
from bonus import chess_rules


def check_file(path):
    mismatches = collections.Counter()
    total = 0
    with open(path) as file:
        for line in file:
            if not line.strip():
                continue
            position, label = fen.split_line(line)
            total += 1
            computed = chess_rules.state(fen.parse_fen(position))
            if computed != label:
                mismatches[(label, computed)] += 1
    return path, total, mismatches


def main():
    parser = argparse.ArgumentParser(description="Check the chess rules against every label of a dataset.")
    parser.add_argument("dataset_dir")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    paths = sorted(glob.glob(os.path.join(args.dataset_dir, "*", "*.txt")))
    failed = 0
    with multiprocessing.Pool(args.workers) as pool:
        for path, total, mismatches in pool.imap_unordered(check_file, paths):
            failed += sum(mismatches.values())
            print(f"{path}: {total - sum(mismatches.values())}/{total} labels match")
            for (label, computed), count in mismatches.most_common():
                print(f"  {count} x expected {label}, computed {computed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
