import numpy as np

CLASSES = [
    "Nothing",
    "Check White",
    "Check Black",
    "Checkmate White",
    "Checkmate Black",
]


def to_index(label, classes=CLASSES):
    if label not in classes:
        raise ValueError(f"unknown label: '{label}'")
    return classes.index(label)


def to_indices(labels, classes=CLASSES):
    return np.array([to_index(label, classes) for label in labels], dtype=np.int64)


def to_label(index, classes=CLASSES):
    return classes[index]


def to_medium(label):
    return label.split()[0]
