import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from analyzer import modes
from my_torch import activations, config, generator, serialization
from my_torch.layers import Dense, Dropout

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPT = os.path.join(ROOT, "my_torch_generator.py")
BASIC_CONF = os.path.join(ROOT, "configs", "basic_network.conf")
TRAIN_CONF = os.path.join(ROOT, "configs", "train.conf")


class GeneratorCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def write_conf(self, name, spec):
        with open(self.path(name), "w") as file:
            json.dump(spec, file)
        return self.path(name)

    def spec(self, **changes):
        spec = config.load(BASIC_CONF)
        spec["training"] = os.path.abspath(TRAIN_CONF)
        spec.update(changes)
        return spec

    def run_generator(self, *argv):
        return subprocess.run([sys.executable, SCRIPT, *argv], capture_output=True, text=True, cwd=self.tmp.name)


class TestGenerate(GeneratorCase):
    def test_basic_network(self):
        paths = generator.generate(BASIC_CONF, 3, self.tmp.name)
        self.assertEqual([os.path.basename(path) for path in paths],
                         ["basic_network_1.nn", "basic_network_2.nn", "basic_network_3.nn"])
        network = serialization.load(paths[0])
        types = [type(layer) for layer in network.layers]
        self.assertEqual(types, [Dense, activations.ReLU, Dropout] * 3 + [Dense])
        self.assertEqual([layer.weights.shape for layer in network.layers if isinstance(layer, Dense)],
                         [(773, 512), (512, 256), (256, 128), (128, 5)])
        self.assertEqual(network.metadata["training"], config.load(TRAIN_CONF))

    def test_networks_differ_and_are_reproducible(self):
        first = [serialization.load(path) for path in generator.generate(BASIC_CONF, 2, self.tmp.name)]
        again = serialization.load(generator.generate(BASIC_CONF, 1, self.tmp.name)[0])
        self.assertFalse(np.array_equal(first[0].layers[0].weights, first[1].layers[0].weights))
        np.testing.assert_array_equal(first[0].layers[0].weights, again.layers[0].weights)

    def test_analyzer_accepts_generated_network(self):
        path = generator.generate(BASIC_CONF, 1, self.tmp.name)[0]
        _, classes = modes.load_network(path)
        self.assertEqual(classes, config.load(BASIC_CONF)["classes"])

    def test_layer_params(self):
        layers = [
            {"type": "dense", "size": 4, "initializer": "uniform", "limit": 0.1},
            {"type": "leaky_relu", "alpha": 0.2},
        ]
        conf = self.write_conf("net.conf", self.spec(input_size=3, layers=layers))
        network = serialization.load(generator.generate(conf, 1, self.tmp.name)[0])
        self.assertLessEqual(np.abs(network.layers[0].weights).max(), 0.1)
        self.assertEqual(network.layers[1].alpha, 0.2)

    def test_invalid_configs(self):
        cases = {
            "missing key": self.spec(loss=None),
            "unknown layer": self.spec(layers=[{"type": "nope"}]),
            "unknown initializer": self.spec(layers=[{"type": "dense", "size": 5, "initializer": "nope"}]),
            "bad size": self.spec(layers=[{"type": "dense", "size": 0, "initializer": "he_normal"}]),
            "no dense": self.spec(layers=[{"type": "relu"}]),
            "bad dropout": self.spec(layers=[{"type": "dropout", "rate": 1.5}]),
            "missing training": self.spec(training="missing.conf"),
        }
        for name, spec in cases.items():
            with self.subTest(case=name):
                conf = self.write_conf("net.conf", spec)
                with self.assertRaises(ValueError):
                    generator.generate(conf, 1, self.tmp.name)
        self.assertFalse([name for name in os.listdir(self.tmp.name) if name.endswith(".nn")])


class TestCommand(GeneratorCase):
    def test_help(self):
        result = self.run_generator("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("config_file_1 nb_1", result.stdout)

    def test_several_configs(self):
        other = self.write_conf("other.conf", self.spec())
        result = self.run_generator(BASIC_CONF, "2", other, "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(name for name in os.listdir(self.tmp.name) if name.endswith(".nn")),
                         ["basic_network_1.nn", "basic_network_2.nn", "other_1.nn"])

    def test_errors(self):
        cases = {
            "no argument": [],
            "missing nb": [BASIC_CONF],
            "zero": [BASIC_CONF, "0"],
            "negative": [BASIC_CONF, "-1"],
            "not a number": [BASIC_CONF, "two"],
            "missing file": ["missing.conf", "1"],
        }
        for name, argv in cases.items():
            with self.subTest(case=name):
                result = self.run_generator(*argv)
                self.assertEqual(result.returncode, 84)
                self.assertEqual(result.stdout, "")
                self.assertNotEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
