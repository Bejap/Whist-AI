import argparse
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from training.train_bidder import train
from training.evaluate_bidder import evaluate
from training.train_declarer_cardplay import save_snapshot
from whist_ai.model import PolicyNetwork


def arguments(root, source, **overrides):
    values = dict(card_checkpoint=source, run_dir=Path(root), resume=None, seed=913000,
                  episodes=10, update_epochs=1, solo_multiplier=1.0, max_seconds=60,
                  checkpoint_seconds=1700, graph_seconds=300, resource_poll_seconds=0.001,
                  memory_limit=80, gpu_temperature_limit=80, gpu_memory_limit=90)
    values.update(overrides)
    return argparse.Namespace(**values)


class BidderTrainingTests(unittest.TestCase):
    @patch("training.evaluate_bidder._gpu_status", return_value=(40, 10))
    @patch("training.evaluate_bidder.psutil.virtual_memory")
    @patch("training.train_bidder.resource_status", return_value=(70, 40, 10, None))
    def test_paired_evaluation_uses_unseen_deals_and_same_actors(self, resource, memory, gpu):
        memory.return_value.percent = 70
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            network = PolicyNetwork()
            source = save_snapshot(root / "source", network, torch.optim.Adam(network.parameters()), 0,
                                   {"policy_role": "general_card_play", "scenario_group": "numeric"}, "test")
            train(arguments(root / "train", source, episodes=4))
            checkpoint = next((root / "train" / "checkpoints").glob("*final_*.pt"))
            with self.assertRaisesRegex(ValueError, "overlap"):
                evaluate(checkpoint, source, root / "overlap", 913000, 8)
            evaluate(checkpoint, source, root / "eval", 1913000, 10)
            with (root / "eval" / "metrics.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 20)
            for tactical, learned in zip(rows[::2], rows[1::2]):
                for field in ("deal_seed", "dealer", "actor", "hand_hcp", "hand_aces", "hand_longest", "card_model_seats"):
                    self.assertEqual(tactical[field], learned[field])
            self.assertTrue((root / "eval" / "comparison.png").exists())
            with self.assertRaises(FileExistsError):
                evaluate(checkpoint, source, root / "eval", 1913000, 10)

    @patch("training.train_bidder.resource_status", return_value=(70, 40, 10, None))
    def test_numeric_training_is_resumable_and_preserves_frozen_model(self, resource):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            model = PolicyNetwork()
            optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
            source = save_snapshot(root / "source", model, optimizer, 0,
                                   {"policy_role": "general_card_play", "scenario_group": "numeric"}, "test")
            original = source.read_bytes()
            train(arguments(root / "whole", source, episodes=10))
            train(arguments(root / "first", source, episodes=4))
            checkpoint = next((root / "first" / "checkpoints").glob("*final_*.pt"))
            train(arguments(root / "resumed", source, resume=checkpoint, episodes=6))
            whole = torch.load(next((root / "whole" / "checkpoints").glob("*final_*.pt")), map_location="cpu", weights_only=False)
            resumed = torch.load(next((root / "resumed" / "checkpoints").glob("*final_*.pt")), map_location="cpu", weights_only=False)
            self.assertTrue(torch.equal(whole["torch_rng"], resumed["torch_rng"]))
            for name in whole["model"]:
                self.assertTrue(torch.equal(whole["model"][name], resumed["model"][name]), name)
            self.assertEqual(whole["optimizer"]["param_groups"], resumed["optimizer"]["param_groups"])
            for key, state in whole["optimizer"]["state"].items():
                for name, value in state.items():
                    other = resumed["optimizer"]["state"][key][name]
                    self.assertTrue(torch.equal(value, other) if torch.is_tensor(value) else value == other)
            self.assertEqual(source.read_bytes(), original)
            with (root / "whole" / "metrics.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(sum(r["card_model_seats"].count("1") for r in rows), 3)
            self.assertTrue(all(r["first_bid"] == "pass" or r["first_bid"].isdigit() for r in rows))
            self.assertTrue((root / "whole" / "graphs" / "bidding.png").exists())
            with self.assertRaisesRegex(ValueError, "configuration"):
                train(arguments(root / "bad", source, resume=checkpoint, solo_multiplier=2.0))
            changed = torch.load(source, map_location="cpu", weights_only=False)
            changed["model"][next(iter(changed["model"]))].add_(1)
            torch.save(changed, source)
            with self.assertRaisesRegex(ValueError, "configuration"):
                train(arguments(root / "changed_source", source, resume=checkpoint))

    @patch("training.train_bidder.resource_status", return_value=(70, 40, 10, None))
    def test_existing_run_directory_is_not_overwritten(self, resource):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            model = PolicyNetwork()
            source = save_snapshot(root / "source", model, torch.optim.Adam(model.parameters()), 0,
                                   {"policy_role": "general_card_play", "scenario_group": "numeric"}, "test")
            target = root / "existing"
            target.mkdir()
            sentinel = target / "metrics.csv"
            sentinel.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                train(arguments(target, source))
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "existing")


if __name__ == "__main__":
    unittest.main()
