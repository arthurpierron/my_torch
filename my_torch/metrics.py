import numpy as np


def confusion_matrix(targets, predictions, n_classes):
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (targets, predictions), 1)
    return matrix


def accuracy(matrix):
    total = matrix.sum()
    return float(np.trace(matrix) / total) if total else 0.0


def safe_divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros(len(numerator)), where=denominator > 0)


def per_class(matrix):
    true_positives = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)
    precision = safe_divide(true_positives, predicted)
    recall = safe_divide(true_positives, actual)
    f1 = safe_divide(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "support": actual}


def report(targets, predictions, classes):
    matrix = confusion_matrix(targets, predictions, len(classes))
    scores = per_class(matrix)
    return {
        "accuracy": accuracy(matrix),
        "macro_f1": float(scores["f1"].mean()),
        "classes": {
            name: {key: float(values[i]) for key, values in scores.items()}
            for i, name in enumerate(classes)
        },
        "confusion_matrix": matrix.tolist(),
    }
