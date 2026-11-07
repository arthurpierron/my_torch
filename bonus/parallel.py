import multiprocessing
import os
import tempfile
from multiprocessing import shared_memory

import numpy as np

from my_torch.layers import Dropout
from my_torch.network import Network


def shapes_of(network):
    return [param.shape for param, _ in network.parameters()]


def views(buffer, shapes):
    arrays, offset = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        arrays.append(buffer[offset:offset + size].reshape(shape))
        offset += size
    return arrays


def dense_layers(network):
    return [layer for layer in network.layers if hasattr(layer, "parameters")]


def bind(network, params, grads=None):
    for index, layer in enumerate(dense_layers(network)):
        layer.weights, layer.biases = params[2 * index], params[2 * index + 1]
        if grads is not None:
            layer.grad_weights, layer.grad_biases = grads[2 * index], grads[2 * index + 1]


def worker(network, names, sizes, index, seed, connection):
    memories = []

    def shared(name, shape, dtype):
        memory = shared_memory.SharedMemory(name=name)
        memories.append(memory)
        return np.ndarray(shape, dtype=dtype, buffer=memory.buf)

    shapes = shapes_of(network)
    params = shared(names["params"], (sizes["params"],), np.float32)
    grads = shared(names["grads"], (sizes["workers"], sizes["params"]), np.float32)[index]
    indices = shared(names["indices"], (sizes["batch"],), np.int64)
    bind(network, views(params, shapes))
    grad_views = views(grads, shapes)
    rng = np.random.default_rng(seed)
    for layer in network.layers:
        if isinstance(layer, Dropout):
            layer.rng = rng
    network.set_training(True)
    inputs = targets = None
    while True:
        message = connection.recv()
        if message is None:
            break
        if message[0] == "data":
            inputs, targets = (np.load(path, mmap_mode="r") for path in message[1:])
            continue
        start, stop, total = message[1:]
        batch = np.sort(indices[start:stop])
        outputs = network.forward(inputs[batch].astype(np.float32))
        loss = network.loss.forward(outputs, targets[batch])
        network.backward()
        for view, (_, grad) in zip(grad_views, network.parameters()):
            np.multiply(grad, (stop - start) / total, out=view)
        hits = int((outputs.argmax(axis=1) == targets[batch]).sum())
        connection.send((loss * (stop - start), hits))
    for memory in memories:
        memory.close()


class ParallelNetwork(Network):
    def __init__(self, network, workers, batch_size, seed):
        super().__init__(network.layers, network.loss, network.metadata)
        self.workers = workers
        self.shapes = shapes_of(network)
        size = sum(int(np.prod(shape)) for shape in self.shapes)
        self.sizes = {"params": size, "workers": workers, "batch": batch_size}
        self.memories = {
            "params": shared_memory.SharedMemory(create=True, size=size * 4),
            "grads": shared_memory.SharedMemory(create=True, size=workers * size * 4),
            "indices": shared_memory.SharedMemory(create=True, size=batch_size * 8),
        }
        self.params = np.ndarray((size,), dtype=np.float32, buffer=self.memories["params"].buf)
        self.worker_grads = np.ndarray((workers, size), dtype=np.float32, buffer=self.memories["grads"].buf)
        self.indices = np.ndarray((batch_size,), dtype=np.int64, buffer=self.memories["indices"].buf)
        self.grads = np.zeros(size, dtype=np.float32)
        for view, (param, _) in zip(views(self.params, self.shapes), self.parameters()):
            view[...] = param
        bind(self, views(self.params, self.shapes), views(self.grads, self.shapes))
        names = {key: memory.name for key, memory in self.memories.items()}
        context = multiprocessing.get_context("spawn")
        self.connections, self.processes = [], []
        for index in range(workers):
            parent, child = context.Pipe()
            process = context.Process(target=worker, args=(network, names, self.sizes, index, seed + index, child))
            process.start()
            self.connections.append(parent)
            self.processes.append(process)
        self.data_dir = tempfile.TemporaryDirectory()
        self.shared_inputs = None

    def share(self, inputs, targets):
        if self.shared_inputs is inputs:
            return
        paths = [os.path.join(self.data_dir.name, f"{name}_{id(inputs)}.npy") for name in ("inputs", "targets")]
        np.save(paths[0], inputs)
        np.save(paths[1], targets)
        for connection in self.connections:
            connection.send(("data", *paths))
        self.shared_inputs = inputs

    def train_epoch(self, inputs, targets, optimizer, batch_size, rng, on_batch=None):
        self.share(inputs, targets)
        order = rng.permutation(len(inputs))
        total_loss, hits = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            self.indices[:len(batch)] = batch
            bounds = np.linspace(0, len(batch), self.workers + 1).astype(int)
            busy = []
            for index, connection in enumerate(self.connections):
                if bounds[index] == bounds[index + 1]:
                    self.worker_grads[index] = 0
                    continue
                connection.send(("batch", bounds[index], bounds[index + 1], len(batch)))
                busy.append(connection)
            for connection in busy:
                loss, correct = connection.recv()
                total_loss += loss
                hits += correct
            np.sum(self.worker_grads, axis=0, out=self.grads)
            optimizer.step(self.parameters())
            if on_batch is not None:
                done = start + len(batch)
                on_batch(done, len(order), total_loss / done)
        return total_loss / len(inputs), hits / len(inputs)

    def close(self):
        for connection in self.connections:
            connection.send(None)
        for process in self.processes:
            process.join()
        bind(self, [param.copy() for param, _ in self.parameters()],
             [np.zeros(shape, dtype=np.float32) for shape in self.shapes])
        for memory in self.memories.values():
            memory.close()
            memory.unlink()
        self.data_dir.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
