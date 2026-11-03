import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from analyzer import modes
from my_torch import config

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import search

SEED = 0
CONFIGS = os.path.join(ROOT, "configs")
SEARCH_CONF = os.path.join(CONFIGS, "search.conf")


class TestProgress(unittest.TestCase):
    def test_updates_then_clears(self):
        stream = io.StringIO()
        progress = modes.Progress(stream)
        for done in (25, 50, 50, 100):
            progress(done, 100, 0.5)
        lines = stream.getvalue().split("\r\033[K")
        self.assertEqual(len(lines), 4)
        self.assertIn(" 25% 25/100 loss=0.5000", lines[1])
        self.assertEqual(lines[-1], "")


class TestTrials(unittest.TestCase):
    def setUp(self):
        self.conf = config.load(SEARCH_CONF)

    def test_random_trials_follow_space(self):
        trials = search.make_trials(self.conf, "random", np.random.default_rng(SEED))
        space = self.conf["random"]["space"]
        self.assertEqual(len(trials), self.conf["random"]["trials"])
        low, high = space["learning_rate"]["log_uniform"]
        for trial in trials:
            self.assertIn(len(trial["hidden"]), space["hidden_layers"])
            self.assertIn(trial["hidden"][0], space["neurons"])
            self.assertIn(trial["loss"], space["loss"])
            self.assertTrue(low <= trial["learning_rate"] <= high)
            self.assertNotIn("neurons", trial)

    def test_experiments_override_base(self):
        trials = search.make_trials(self.conf, "loss", np.random.default_rng(SEED))
        self.assertEqual([trial["loss"] for trial in trials], ["cross_entropy", "balanced_cross_entropy", "mse"])
        self.assertEqual(trials[1]["hidden"], self.conf["base"]["hidden"])
        with self.assertRaises(ValueError):
            search.make_trials(self.conf, "nope", np.random.default_rng(SEED))

    def test_network_spec(self):
        template = config.load(os.path.join(CONFIGS, "basic_network.conf"))
        params = dict(self.conf["base"], hidden=[8, 4], activation="leaky_relu", dropout=0.0,
                      loss="balanced_cross_entropy")
        spec = search.network_spec(template, params, [1.0] * 5)
        self.assertEqual([layer["type"] for layer in spec["layers"]],
                         ["dense", "leaky_relu", "dense", "leaky_relu", "dense"])
        self.assertEqual(spec["layers"][1]["alpha"], self.conf["base"]["alpha"])
        self.assertEqual(spec["layers"][-1]["size"], len(template["classes"]))
        self.assertEqual(spec["loss"], {"name": "cross_entropy", "class_weights": [1.0] * 5})


class TestRun(unittest.TestCase):
    def test_writes_results_and_histories(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(SEED)
            arrays = {}
            for split, size in (("train", 200), ("val", 50)):
                arrays[f"X_{split}"] = (rng.random((size, 773)) < 0.05).astype(np.uint8)
                arrays[f"y_{split}"] = np.arange(size) % 5
            np.savez(os.path.join(tmp, "data.npz"), **arrays)
            conf = config.load(SEARCH_CONF)
            conf.update(data=os.path.join(tmp, "data.npz"), subset=1.0,
                        network=os.path.join(CONFIGS, "basic_network.conf"))
            conf["base"].update(hidden=[8], epochs=2)
            conf_path = os.path.join(tmp, "search.conf")
            with open(conf_path, "w") as file:
                json.dump(conf, file)
            result = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "search.py"), "loss",
                                     "--config", conf_path, "--workers", "2", "--threads", "1",
                                     "--output-dir", tmp], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(os.path.join(tmp, "loss", "results.csv")) as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(sorted(row["name"] for row in rows), ["balanced_cross_entropy", "cross_entropy", "mse"])
            scores = [float(row["val_macro_f1"]) for row in rows]
            self.assertEqual(scores, sorted(scores, reverse=True))
            self.assertEqual(len(os.listdir(os.path.join(tmp, "loss", "histories"))), 3)
            with open(os.path.join(tmp, "loss", "summary.json")) as file:
                self.assertEqual(json.load(file)["workers"], 2)


if __name__ == "__main__":
    unittest.main()
