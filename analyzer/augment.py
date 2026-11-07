import numpy as np

from analyzer import labels
from analyzer.fen import BOARD_SIZE, CASTLING, PIECES

COLORS = {"White": "Black", "Black": "White"}
PIECE_ORDER = [PIECES.index(piece.swapcase()) for piece in PIECES]
CASTLING_ORDER = [CASTLING.index(right.swapcase()) for right in CASTLING]


def color_order(classes):
    classes = list(classes)
    return np.array([classes.index(" ".join(COLORS.get(word, word) for word in name.split())) for name in classes])


LABEL_ORDER = color_order(labels.CLASSES)


def flip_inputs(inputs):
    planes = inputs[:, :BOARD_SIZE].reshape(len(inputs), len(PIECES), 8, 8)
    planes = planes[:, PIECE_ORDER, ::-1].reshape(len(inputs), BOARD_SIZE)
    side = 1 - inputs[:, BOARD_SIZE:BOARD_SIZE + 1]
    castling = inputs[:, BOARD_SIZE + 1:][:, CASTLING_ORDER]
    return np.concatenate([planes, side, castling], axis=1)


def flip_colors(inputs, targets, classes=labels.CLASSES):
    return flip_inputs(inputs), color_order(classes)[targets]


def predict(network, inputs, classes, batch_size):
    order = color_order(classes)
    network.set_training(False)
    predictions = []
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        probabilities = network.predict_proba(batch.astype(np.float32))
        probabilities += network.predict_proba(flip_inputs(batch).astype(np.float32))[:, order]
        predictions.append(probabilities.argmax(axis=1))
    return np.concatenate(predictions)
