import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from training.evaluate import evaluate
from training.train import train
from training.train_cardplay import train as train_cards
from whist_ai.rewards import numeric_reward
from whist_ai.model import PolicyNetwork, load_training_checkpoint, save_checkpoint


class LegacySafetyTests(unittest.TestCase):
    def test_checkpoint_is_immutable_and_partial_write_is_not_published(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "policy.pt"
            model = PolicyNetwork()
            with patch("whist_ai.model.torch.save", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    save_checkpoint(model, path)
            self.assertEqual(list(path.parent.iterdir()), [])
            path.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                save_checkpoint(model, path)
            self.assertEqual(path.read_bytes(), b"existing")

    @patch("training.train.wait_for_memory")
    def test_explicit_resume_and_one_based_holdout(self, _memory):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)

            def run(label, episodes, resume=None):
                path = root / (label + ".pt")
                train(episodes, 10, path, "cpu", 1, 80, 75, 80, 70, 90,
                      root / (label + ".csv"), root / (label + "_decisions.csv"), 100, resume)
                return path

            whole = run("whole", 2)
            first = run("first", 1)
            old = first.read_bytes()
            resumed = run("continued", 1, first)
            self.assertEqual(first.read_bytes(), old)
            with self.assertRaises(FileExistsError):
                run("whole", 2)
            left, right = [load_training_checkpoint(p)[1] for p in (whole, resumed)]
            for key, tensor in left["model"].items():
                self.assertTrue(torch.equal(tensor, right["model"][key]))
            with self.assertRaisesRegex(ValueError, "overlaps"):
                evaluate(resumed, 1, 12, "cpu")
            self.assertEqual(evaluate(resumed, 1, 13, "cpu")["episodes"], 1)

    @patch("training.train_cardplay.wait_for_memory")
    def test_card_diagnostics_and_wrong_role(self, _memory):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path, metrics = root / "cards.pt", root / "metrics.csv"
            train_cards(11, 50000, path, "cpu", 1, 80, 75, 80, 70, 90, metrics)
            with metrics.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows[10]["learner_role"], "individual")
            self.assertEqual(rows[10]["team_tricks"], "")
            # Episode 3: seat 0 calls itself on 9, learner seat 2 defends.
            self.assertEqual(float(rows[2]["reward"]), -numeric_reward(9, int(rows[2]["team_tricks"])))
            with self.assertRaisesRegex(ValueError, "shared_full_game"):
                evaluate(path, 1, 0, "cpu")
