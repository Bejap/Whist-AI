import argparse
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training.finetune_bidder import game_episode, resource_status, train
from training.evaluate_finetuned_bidder import evaluate
from training.bidder_game import uses_model
from training.train_declarer_cardplay import save_snapshot
from whist_ai.model import LearnedPolicy, PolicyNetwork
from whist_ai.policies import TacticalPolicy


def arguments(root, init, card, **kw):
    args = dict(init_from=init, card_checkpoint=card, run_dir=root, resume=None, seed=1650000000,
                episodes=10, update_epochs=2, lr=0.00001, paskrig_scale=1.0, max_seconds=120,
                checkpoint_seconds=1600, graph_seconds=300, memory_limit=80,
                gpu_temperature_limit=80, gpu_memory_limit=90)
    args.update(kw)
    return argparse.Namespace(**args)


def final(path):
    return next((path / "checkpoints").glob("*_final_*.pt"))


class FineTuneTests(unittest.TestCase):
    @patch("training.finetune_bidder._gpu_status")
    @patch("training.finetune_bidder.psutil.virtual_memory")
    def test_resource_limits_stop_at_threshold(self, memory, gpu):
        memory.return_value.percent = 80
        gpu.return_value = (40, 10)
        self.assertEqual(resource_status(80, 80, 90)[3], "RAM limit")
        memory.return_value.percent = 70
        gpu.return_value = (80, 10)
        self.assertEqual(resource_status(80, 80, 90)[3], "GPU temperature limit")
        gpu.return_value = (40, 90)
        self.assertEqual(resource_status(80, 80, 90)[3], "GPU memory limit")

    @patch("training.finetune_bidder.resource_status", return_value=(60, 40, 10, None))
    def test_exact_resume_freezes_card_and_declaration_heads(self, guard):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            model = PolicyNetwork()
            init = root / "imitation.pt"
            torch.save(dict(model=model.state_dict(), method="teacher-imitation-prototype-not-resumable",
                            teacher="ConservativeNumericTactical", seed=1450000000, hands=600, epochs=10), init)
            source = save_snapshot(root / "card", model, torch.optim.Adam(model.parameters()), 3046656,
                                   {"policy_role": "general_card_play", "scenario_group": "numeric"}, "test")
            init_bytes, card_bytes = init.read_bytes(), source.read_bytes()
            train(arguments(root / "whole", init, source, episodes=10))
            train(arguments(root / "first", init, source, episodes=4))
            train(arguments(root / "resumed", init, source, resume=final(root / "first"), episodes=6))
            whole = torch.load(final(root / "whole"), map_location="cpu", weights_only=False)
            resumed = torch.load(final(root / "resumed"), map_location="cpu", weights_only=False)
            self.assertTrue(torch.equal(whole["torch_rng"], resumed["torch_rng"]))
            self.assertEqual(whole["python_rng"], resumed["python_rng"])
            np.testing.assert_array_equal(whole["numpy_rng"][1], resumed["numpy_rng"][1])
            for name, value in whole["model"].items():
                self.assertTrue(torch.equal(value, resumed["model"][name]), name)
                if name.startswith(("heads.choose_trump", "heads.choose_partner", "heads.play")):
                    self.assertTrue(torch.equal(value, model.state_dict()[name]), name)
            self.assertEqual(whole["optimizer"]["param_groups"], resumed["optimizer"]["param_groups"])
            for key, state in whole["optimizer"]["state"].items():
                for param, value in state.items():
                    other = resumed["optimizer"]["state"][key][param]
                    self.assertTrue(torch.equal(value, other) if torch.is_tensor(value) else value == other)
            self.assertEqual(init.read_bytes(), init_bytes)
            self.assertEqual(source.read_bytes(), card_bytes)
            with (root / "whole" / "metrics.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(sum(r["card_assigned"] == "numeric_model" for r in rows), 3)
            self.assertTrue(all(r["card_actual"] == "tactical" for r in rows if r["contract"] == "paskrig"))
            with self.assertRaisesRegex(ValueError, "configuration"):
                train(arguments(root / "bad", init, source, resume=final(root / "first"), paskrig_scale=0.5))

    def test_paskrig_scaling_and_no_numeric_model_use(self):
        class AlwaysPass(TacticalPolicy):
            def choose_bid(self, observation, legal): return "pass"
        model = PolicyNetwork()
        with torch.no_grad():
            for param in model.parameters(): param.zero_()
            model.heads["bidding"].bias[0] = 100
        bidder = LearnedPolicy(model)
        class NeverCard:
            def choose_card(self, observation, legal): raise AssertionError("numeric model played Paskrig")
            def clear_transitions(self): pass
        index = next(i for i in range(10) if uses_model(13, i))
        with patch("training.finetune_bidder.PartnerAwareTactical", AlwaysPass):
            row = game_episode(bidder, NeverCard(), 13, index, 0.5)
        self.assertEqual(row["contract"], "paskrig")
        self.assertEqual(row["card_assigned"], "numeric_model")
        self.assertEqual(row["training_reward"], row["standard_reward"] * 0.5)
        self.assertEqual(row["card_actual"], "tactical")

    @patch("training.evaluate_finetuned_bidder.resource_check", return_value=(60, 40, 10))
    @patch("training.finetune_bidder.resource_status", return_value=(60, 40, 10, None))
    def test_paired_evaluation_checks_unseen_deals_and_records_sources(self, guard, evaluation_guard):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            model = PolicyNetwork()
            init = root / "imitation.pt"
            torch.save(dict(model=model.state_dict(), method="teacher-imitation-prototype-not-resumable",
                            teacher="ConservativeNumericTactical", seed=1450000000, hands=600, epochs=10), init)
            source = save_snapshot(root / "card", model, torch.optim.Adam(model.parameters()), 3046656,
                                   {"policy_role": "general_card_play", "scenario_group": "numeric"}, "test")
            train(arguments(root / "run", init, source, episodes=4))
            checkpoint = final(root / "run")
            with self.assertRaisesRegex(ValueError, "overlaps"):
                evaluate(init, source, [checkpoint], root / "overlap", [1650000000], 10)
            evaluate(init, source, [checkpoint], root / "eval", [2000000000], 10)
            with (root / "eval" / "metrics.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 30)
            for i in range(0, len(rows), 3):
                same = rows[i:i+3]
                for field in ("deal_seed", "dealer", "actor", "hcp", "card_assigned"):
                    self.assertEqual(len({r[field] for r in same}), 1)
                self.assertEqual({r["trump_policy"] for r in same}, {"partner_aware_tactical"})
                self.assertTrue(all(r["card_actual"] == "tactical" for r in same if r["contract"] == "paskrig"))
                self.assertNotEqual(same[0]["p_pass"], "")
            self.assertTrue((root / "eval" / "graphs" / "comparison.png").exists())


if __name__ == "__main__":
    unittest.main()
