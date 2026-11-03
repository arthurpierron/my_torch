import numpy as np

from my_torch.activations import Softmax


class CrossEntropy:
    def __init__(self, class_weights=None):
        self.class_weights = None
        if class_weights is not None:
            self.class_weights = np.asarray(class_weights, dtype=np.float32)

    def activate(self, outputs):
        return Softmax().forward(outputs)

    def forward(self, outputs, targets):
        shifted = outputs - outputs.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        rows = np.arange(len(targets))
        self.probs = np.exp(log_probs)
        self.targets = targets
        self.weights = np.ones(len(targets), dtype=outputs.dtype)
        if self.class_weights is not None:
            self.weights = self.class_weights[targets].astype(outputs.dtype)
        return float(-(self.weights * log_probs[rows, targets]).mean())

    def backward(self):
        grad = self.probs.copy()
        grad[np.arange(len(self.targets)), self.targets] -= 1
        return grad * self.weights[:, None] / len(self.targets)


class MSE:
    def activate(self, outputs):
        return outputs

    def forward(self, outputs, targets):
        if targets.ndim == 1:
            targets = np.eye(outputs.shape[1], dtype=outputs.dtype)[targets]
        self.diff = outputs - targets
        return float((self.diff ** 2).mean())

    def backward(self):
        return 2 * self.diff / self.diff.size


LOSSES = {
    "cross_entropy": CrossEntropy,
    "mse": MSE,
}


def get(name, **params):
    if name not in LOSSES:
        raise ValueError(f"unknown loss: {name}")
    return LOSSES[name](**params)
