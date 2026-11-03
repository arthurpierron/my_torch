from analyzer import fen


def read(path, with_labels):
    positions, targets = [], []
    with open(path) as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                position, label = fen.split_line(line)
                fen.parse_fen(position)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            if with_labels and label is None:
                raise ValueError(f"{path}:{number}: missing expected output")
            positions.append(position)
            targets.append(label)
    if not positions:
        raise ValueError(f"{path}: no chessboard found")
    return positions, targets
