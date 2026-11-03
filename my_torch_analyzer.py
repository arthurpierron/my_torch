#!/usr/bin/env python3
import sys

from analyzer import cli, modes

EXIT_ERROR = 84


def main():
    try:
        args = cli.parse_args(sys.argv[1:])
    except cli.UsageError as error:
        print(f"my_torch_analyzer: {error}", file=sys.stderr)
        print("Try './my_torch_analyzer --help' for more information.", file=sys.stderr)
        return EXIT_ERROR
    if args["help"]:
        print(cli.HELP)
        return 0
    try:
        if args["mode"] == "predict":
            modes.predict(args)
        else:
            modes.train(args)
    except (OSError, ValueError) as error:
        print(f"my_torch_analyzer: {error}", file=sys.stderr)
        return EXIT_ERROR
    return 0


if __name__ == "__main__":
    sys.exit(main())
