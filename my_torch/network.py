import time

import numpy as np

from my_torch import optimizers


def accuracy(outputs, targets):
    if targets.ndim != 1:
        return None
    return float((outputs.argmax(axis=1) == targets).mean())


class Network:
    def __init__(self, layers, loss, metadata=None):
        self.layers = layers
        self.loss = loss
        self.metadata = metadata if metadata is not None else {}

    def forward(self, inputs):
        for layer in self.layers:
            inputs = layer.forward(inputs)
        return inputs

    def backward(self):
        grad = self.loss.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def compute_loss(self, inputs, targets):
        return self.loss.forward(self.forward(inputs), targets)

    def predict_proba(self, inputs):
        return self.loss.activate(self.forward(inputs))

    def predict(self, inputs):
        return self.predict_proba(inputs).argmax(axis=1)

    def parameters(self):
        return [pair for layer in self.layers if hasattr(layer, "parameters") for pair in layer.parameters()]

    def set_training(self, training):
        for layer in self.layers:
            if hasattr(layer, "training"):
                layer.training = training

    def evaluate(self, inputs, targets, batch_size):
        total_loss = 0.0
        outputs = []
        for start in range(0, len(inputs), batch_size):
            batch_outputs = self.forward(inputs[start:start + batch_size].astype(np.float32))
            total_loss += self.loss.forward(batch_outputs, targets[start:start + batch_size]) * len(batch_outputs)
            outputs.append(batch_outputs)
        return total_loss / len(inputs), accuracy(np.concatenate(outputs), targets)

    def train_epoch(self, inputs, targets, optimizer, batch_size, rng, on_batch=None):
        order = rng.permutation(len(inputs))
        total_loss = 0.0
        outputs = []
        self.set_training(True)
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            batch_outputs = self.forward(inputs[batch].astype(np.float32))
            total_loss += self.loss.forward(batch_outputs, targets[batch]) * len(batch)
            self.backward()
            optimizer.step(self.parameters())
            outputs.append(batch_outputs)
            if on_batch is not None:
                done = start + len(batch)
                on_batch(done, len(order), total_loss / done)
        self.set_training(False)
        return total_loss / len(inputs), accuracy(np.concatenate(outputs), targets[order])

    def fit(self, train, val, optimizer, settings, rng, on_epoch=None, on_batch=None):
        schedule_params = dict(settings["schedule"])
        schedule = optimizers.get_schedule(schedule_params.pop("name"))
        base_rate = optimizer.learning_rate
        history = []
        best_loss = np.inf
        best_params = None
        waited = 0
        for epoch in range(settings["epochs"]):
            optimizer.learning_rate = schedule(base_rate, epoch, settings["epochs"], **schedule_params)
            start = time.perf_counter()
            train_loss, train_accuracy = self.train_epoch(*train, optimizer, settings["batch_size"], rng, on_batch)
            record = {
                "epoch": epoch + 1,
                "learning_rate": float(optimizer.learning_rate),
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
            }
            if val is not None:
                record["val_loss"], record["val_accuracy"] = self.evaluate(*val, settings["batch_size"])
            record["seconds"] = time.perf_counter() - start
            history.append(record)
            if on_epoch is not None:
                on_epoch(record)
            if val is None:
                continue
            if record["val_loss"] < best_loss:
                best_loss = record["val_loss"]
                best_params = [param.copy() for param, _ in self.parameters()]
                waited = 0
            else:
                waited += 1
                if waited >= settings["patience"]:
                    break
        if best_params is not None:
            for (param, _), best in zip(self.parameters(), best_params):
                param[...] = best
        optimizer.learning_rate = base_rate
        return history
