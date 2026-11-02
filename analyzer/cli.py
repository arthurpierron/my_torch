HELP = """USAGE
    ./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE

DESCRIPTION
    --train     Launch the neural network in training mode. Each chessboard in FILE must contain inputs to send to the neural network in FEN notation and the expected output separated by space. If specified, the newly trained neural network will be saved in SAVEFILE. Otherwise, it will be saved in the original LOADFILE.

    --predict   Launch the neural network in prediction mode. Each chessboard in FILE must contain inputs to send to the neural network in FEN notation, and optionally an expected output.

    --save      Save neural network into SAVEFILE. Only works in train mode.

    LOADFILE    File containing an artificial neural network
    CHESSFILE   File containing chessboards"""


class UsageError(Exception):
    pass


def parse_args(args):
    if args in (["--help"], ["-h"]):
        return {"help": True}
    mode = None
    save = None
    files = []
    remaining = list(args)
    while remaining:
        arg = remaining.pop(0)
        if arg in ("--predict", "--train"):
            if mode is not None:
                raise UsageError("only one of --predict and --train can be given")
            mode = arg[2:]
        elif arg == "--save":
            if save is not None:
                raise UsageError("--save given more than once")
            if not remaining or remaining[0].startswith("--"):
                raise UsageError("--save requires a SAVEFILE")
            save = remaining.pop(0)
        elif arg.startswith("-"):
            raise UsageError(f"unknown option: {arg}")
        else:
            files.append(arg)
    if mode is None:
        raise UsageError("one of --predict or --train is required")
    if save is not None and mode != "train":
        raise UsageError("--save only works in train mode")
    if len(files) != 2:
        raise UsageError("expected LOADFILE and CHESSFILE")
    return {
        "help": False,
        "mode": mode,
        "loadfile": files[0],
        "chessfile": files[1],
        "savefile": save if save is not None else files[0],
    }
