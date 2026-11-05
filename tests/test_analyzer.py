import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from analyzer import augment, fen, labels, modes
from my_torch import activations, losses, serialization
from my_torch.layers import Dense
from my_torch.network import Network

SEED = 0
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPT = os.path.join(ROOT, "my_torch_analyzer.py")
TRAINING = {
    "seed": SEED, "batch_size": 4, "epochs": 2, "patience": 1, "val_ratio": 0.25,
    "optimizer": {"name": "adam", "learning_rate": 0.01, "beta1": 0.9, "beta2": 0.999,
                  "epsilon": 1e-8, "weight_decay": 0.0},
    "schedule": {"name": "constant"},
}
BOARDS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 Nothing",
    "8/8/R2k4/4r1p1/8/5K2/5P2/8 b - - 7 59 Check White",
    "rnbqkbnr/pppp2pp/8/4pp1Q/3P4/4P3/PPP2PPP/RNB1KBNR b KQkq - 1 3 Check White",
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3 Checkmate Black",
    "8/8/8/8/8/8/8/k1K5 w - - 0 1 Nothing",
    "8/8/8/8/8/8/8/k1K5 b - - 0 1 Nothing",
    "4k3/8/8/8/8/8/8/4K2R w K - 0 1 Nothing",
    "4k3/4Q3/4K3/8/8/8/8/8 b - - 0 1 Checkmate White",
]


def blank_network(outputs=len(labels.CLASSES), input_size=fen.INPUT_SIZE, training=TRAINING):
    rng = np.random.default_rng(SEED)
    layers = [
        Dense.create(input_size, 8, "he_normal", rng),
        activations.ReLU(),
        Dense.create(8, outputs, "he_normal", rng),
    ]
    metadata = {"classes": labels.CLASSES, "input_size": input_size, "training": training}
    return Network(layers, losses.CrossEntropy(), metadata)


class AnalyzerCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def write(self, name, lines):
        with open(self.path(name), "w") as file:
            file.write("\n".join(lines) + "\n")
        return self.path(name)

    def save(self, name, network):
        serialization.save(network, self.path(name))
        return self.path(name)

    def run_analyzer(self, *argv):
        return subprocess.run([sys.executable, SCRIPT, *argv], capture_output=True, text=True, cwd=ROOT)


class TestPredict(AnalyzerCase):
    def test_one_line_per_board_in_order(self):
        network = blank_network()
        net = self.save("net.nn", network)
        boards = self.write("boards.txt", [fen.split_line(line)[0] for line in BOARDS])
        result = self.run_analyzer("--predict", net, boards)
        self.assertEqual(result.returncode, 0, result.stderr)
        inputs = fen.encode_many([fen.split_line(b)[0] for b in BOARDS])
        expected = augment.predict(network, inputs, labels.CLASSES, len(inputs))
        self.assertEqual(result.stdout.splitlines(), [labels.CLASSES[i] for i in expected])
        self.assertEqual(result.stderr, "")

    def test_matches_in_process(self):
        net = self.save("net.nn", blank_network())
        boards = self.write("boards.txt", BOARDS)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            modes.predict({"loadfile": net, "chessfile": boards})
        self.assertEqual(len(output.getvalue().splitlines()), len(BOARDS))


class TestTrain(AnalyzerCase):
    def test_saves_to_loadfile_by_default(self):
        net = self.save("net.nn", blank_network())
        before = serialization.load(net).layers[0].weights.copy()
        result = self.run_analyzer("--train", net, self.write("boards.txt", BOARDS))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(np.array_equal(serialization.load(net).layers[0].weights, before))

    def test_save_keeps_loadfile(self):
        net = self.save("net.nn", blank_network())
        before = serialization.load(net).layers[0].weights.copy()
        out = self.path("out.nn")
        result = self.run_analyzer("--train", "--save", out, net, self.write("boards.txt", BOARDS))
        self.assertEqual(result.returncode, 0, result.stderr)
        np.testing.assert_array_equal(serialization.load(net).layers[0].weights, before)
        trained = serialization.load(out)
        self.assertEqual(trained.metadata["classes"], labels.CLASSES)
        result = self.run_analyzer("--predict", out, self.write("boards.txt", BOARDS))
        self.assertEqual(len(result.stdout.splitlines()), len(BOARDS))

    def test_uses_default_config_without_training_metadata(self):
        network = blank_network()
        del network.metadata["training"]
        settings = modes.training_settings(network)
        self.assertIn("val_ratio", settings)


class TestErrors(AnalyzerCase):
    def assert_error(self, *argv):
        result = self.run_analyzer(*argv)
        self.assertEqual(result.returncode, 84)
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr.startswith("my_torch_analyzer: "))
        return result.stderr

    def test_missing_files(self):
        net = self.save("net.nn", blank_network())
        boards = self.write("boards.txt", BOARDS)
        self.assert_error("--predict", self.path("missing.nn"), boards)
        self.assert_error("--predict", net, self.path("missing.txt"))
        self.assert_error("--predict", net, self.tmp.name)

    def test_corrupted_network(self):
        boards = self.write("boards.txt", BOARDS)
        self.assert_error("--predict", self.write("bad.nn", ["not a network"]), boards)

    def test_incompatible_network(self):
        boards = self.write("boards.txt", BOARDS)
        self.assert_error("--predict", self.save("in.nn", blank_network(input_size=10)), boards)
        self.assert_error("--predict", self.save("out.nn", blank_network(outputs=3)), boards)

    def test_invalid_boards(self):
        net = self.save("net.nn", blank_network())
        self.assert_error("--predict", net, self.write("empty.txt", [""]))
        stderr = self.assert_error("--predict", net, self.write("bad.txt", [BOARDS[0], "8/8/8 w - - 0 1"]))
        self.assertIn(":2:", stderr)

    def test_train_needs_valid_labels(self):
        net = self.save("net.nn", blank_network())
        self.assert_error("--train", net, self.write("nolabel.txt", [BOARDS[0], "8/8/8/8/8/8/8/k1K5 w - - 0 1"]))
        self.assert_error("--train", net, self.write("badlabel.txt", [BOARDS[0], BOARDS[1] + "ish"]))

    def test_invalid_training_settings(self):
        net = self.save("net.nn", blank_network(training={"seed": 0}))
        self.assert_error("--train", net, self.write("boards.txt", BOARDS))


if __name__ == "__main__":
    unittest.main()
