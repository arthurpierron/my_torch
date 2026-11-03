#!/usr/bin/env python3
import os
import sys

from my_torch import generator

EXIT_ERROR = 84
HELP = """USAGE
    ./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]

DESCRIPTION
    config_file_i    Configuration file containing description of a neural network we want to generate.
    nb_i             Number of neural networks to generate based on the configuration file."""


class UsageError(Exception):
    pass


def parse_args(args):
    if not args or len(args) % 2 != 0:
        raise UsageError("expected pairs of config_file and nb")
    jobs = []
    for path, count in zip(args[::2], args[1::2]):
        if not count.isdigit() or int(count) == 0:
            raise UsageError(f"nb must be a positive integer, got '{count}'")
        jobs.append((path, int(count)))
    return jobs


def main():
    args = sys.argv[1:]
    if args in (["--help"], ["-h"]):
        print(HELP)
        return 0
    try:
        jobs = parse_args(args)
    except UsageError as error:
        print(f"my_torch_generator: {error}", file=sys.stderr)
        print("Try './my_torch_generator --help' for more information.", file=sys.stderr)
        return EXIT_ERROR
    try:
        for path, count in jobs:
            for output in generator.generate(path, count, os.getcwd()):
                print(f"network saved to {output}")
    except (OSError, ValueError) as error:
        print(f"my_torch_generator: {error}", file=sys.stderr)
        return EXIT_ERROR
    return 0


if __name__ == "__main__":
    sys.exit(main())
