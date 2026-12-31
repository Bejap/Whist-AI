import argparse
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training.finetune_bidder import game_episode, resource_status, save_checkpoint, train
from training.evaluate_finetuned_bidder import evaluate
from training.bidder_game import uses_model
from training.migrate_rule3_seven import migrate
from training.train_declarer_cardplay import save_snapshot
from whist_ai.model import LearnedPolicy, PolicyNetwork
from whist_ai.policies import TacticalPolicy


def arguments(root, init, card, **kw):
    args = dict(init_from=init, opponent=[init], freeze_every=3, card_checkpoint=card,
                run_dir=root, resume=None, seed=1650000000,
                episodes=10, update_epochs=2, lr=0.00001, paskrig_scale=1.0, max_seconds=120,
                checkpoint_seconds=1600, graph_seconds=300, memory_limit=80,
                gpu_temperature_limit=80, gpu_memory_limit=90)
    args.update(kw)
    return argparse.Namespace(**args)


def final(path):
    return next((path / "checkpoints").glob("*_final_*.pt"))


def bidder_fixture(root, model):
    old, init = root / "imitation.pt", root / "converted.pt"
    torch.save(dict(model=model.state_dict(), method="teacher-imitation-prototype-not-resumable",
                    teacher="ConservativeNumericTactical", seed=1450000000, hands=600, epochs=10), old)
    original = old.read_bytes()
    migrate(old, init, "bidder")
    if original != old.read_bytes():
        raise AssertionError("migration changed the source file")
    return init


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
            init = bidder_fixture(root, model)
            source = save_snapshot(root / "card", model, torch.optim.Adam(model.parameters()), 3046656,
                                   {"policy_role": "general_card_play", "scenario_group": "numeric"}, "test")
            init_bytes, card_bytes = init.read_bytes(), source.read_bytes()
            train(arguments(root / "whole", init, source, episodes=10))
            train(arguments(root / "first", init, source, episodes=4))
            train(arguments(root / "resumed", init, source, resume=final(root / "first"), episodes=6))
            whole = torch.load(final(root / "whole"), map_location="cpu", weights_only=True)
            resumed = torch.load(final(root / "resumed"), map_location="cpu", weights_only=False)
            self.assertTrue(torch.equal(whole["torch_rng"], resumed["torch_rng"]))
            self.assertEqual(whole["python_rng"], resumed["python_rng"])
            np.testing.assert_array_equal(whole["numpy_rng"][1], resumed["numpy_rng"][1])
            for key in ("learner_wins", "frozen_episode"):
                self.assertEqual(whole["league_state"][key], resumed["league_state"][key])
            for name, value in whole["league_state"]["frozen_model"].items():
                self.assertTrue(torch.equal(value, resumed["league_state"]["frozen_model"][name]))
            self.assertTrue(list((root / "whole" / "checkpoints").glob("*000000003_league_*.pt")))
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
            wins = [r for r in rows if r["actor_role"] == "declarer"]
            self.assertEqual([r["card_actual"] == "numeric_model" for r in wins],
                             [uses_model(1650000000, i) for i in range(len(wins))])
            self.assertTrue(all(r["card_actual"] == "tactical" for r in rows if r["actor_role"] != "declarer"))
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
        row = game_episode(bidder, NeverCard(), 13, index, 0.5, [("pass", AlwaysPass())] * 3)
        self.assertEqual(row["contract"], "paskrig")
        self.assertEqual(row["card_assigned"], "tactical")
        self.assertEqual(row["training_reward"], row["standard_reward"] * 0.5)
        tricks = list(map(int, row["tricks_by_seat"].split("|")))
        self.assertEqual(row["actor_success"], int(tricks[row["actor"]] == min(tricks)))
        self.assertEqual(len(row["auction"].split("|")), 4)
        self.assertEqual(row["forced_first_pass"], 0)
        self.assertEqual(row["card_actual"], "tactical")

    def test_forced_pass_is_not_voluntary_and_success_is_actor_relative(self):
        class Highest(TacticalPolicy):
            def choose_bid(self, observation, legal):
                return legal[-1]

        card = LearnedPolicy(PolicyNetwork(), deterministic=True)
        row = game_episode(Highest(), card, 0, 0, 1, [("max", Highest())] * 3)
        self.assertEqual(row["auction"], "1:13|2:pass|3:pass|0:pass")
        self.assertEqual(row["forced_first_pass"], 1)
        self.assertEqual(row["actor_success"], row["success"] if row["actor_role"] == "partner"
                         else 1 - row["success"])

    def test_masked_seven_wins_and_frozen_card_player_sees_no_trump(self):
        class AlwaysPass(TacticalPolicy):
            def choose_bid(self, observation, legal):
                return "pass"

        model = PolicyNetwork()
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            model.heads["bidding"].bias[1] = 100
            model.heads["bidding"].bias[3] = 200  # Sol is excluded by the experiment.
        bidder = LearnedPolicy(model, deterministic=True)
        actor = self

        class Card(TacticalPolicy):
            def choose_card(self, observation, legal):
                actor.assertIsNone(observation["trump_suit"])
                actor.assertEqual(observation["current_bid"], 7)
                actor.assertIsNone(observation["partner_player"] if not observation["partner_revealed"] else None)
                return super().choose_card(observation, legal)

            def clear_transitions(self):
                pass

        slot = next(i for i in range(10) if uses_model(31, i))
        row = game_episode(bidder, Card(), 31, 0, 1, [("pass", AlwaysPass())] * 3, slot)
        self.assertEqual((row["first_bid"], row["contract"], row["actor_role"]), (7, 7, "declarer"))
        self.assertEqual(row["model_card_decisions"], 13)

    @patch("training.finetune_bidder.resource_status", return_value=(60, 40, 10, None))
    def test_timed_snapshot_and_stop_file(self, guard):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            model = PolicyNetwork()
            init = bidder_fixture(root, model)
            source = save_snapshot(root / "card", model, torch.optim.Adam(model.parameters()), 3046656,
                                   {"policy_role": "general_card_play", "scenario_group": "numeric"}, "test")
            run = root / "run"

            def checkpoint(directory, network, optimizer, episode, config, reason, league_state):
                result = save_checkpoint(directory, network, optimizer, episode, config, reason, league_state)
                if reason == "periodic":
                    (run / "STOP").touch()
                return result

            with patch("training.finetune_bidder.save_checkpoint", side_effect=checkpoint):
                train(arguments(run, init, source, episodes=4, checkpoint_seconds=0.0001))
            self.assertTrue(list((run / "checkpoints").glob("*000000001_periodic_*.pt")))
            self.assertIn("000000001_final_requested", final(run).name)

    @patch("training.evaluate_finetuned_bidder.resource_check", return_value=(60, 40, 10))
    @patch("training.finetune_bidder.resource_status", return_value=(60, 40, 10, None))
    def test_paired_evaluation_checks_unseen_deals_and_records_sources(self, guard, evaluation_guard):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            model = PolicyNetwork()
            init = bidder_fixture(root, model)
            source = save_snapshot(root / "card", model, torch.optim.Adam(model.parameters()), 3046656,
                                   {"policy_role": "general_card_play", "scenario_group": "numeric"}, "test")
            train(arguments(root / "run", init, source, episodes=4))
            checkpoint = final(root / "run")
            with self.assertRaisesRegex(ValueError, "overlaps"):
                evaluate(source, [checkpoint], [init], root / "overlap", 1650000000, 10)
            with self.assertRaisesRegex(ValueError, "overlaps"):
                evaluate(source, [checkpoint], [init], root / "pilot", 1200000000, 10)
            self.assertFalse((root / "pilot").exists())
            evaluate(source, [checkpoint], [init], root / "eval", 2000000000, 10)
            with (root / "eval" / "metrics.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 40)
            for episode in range(1, 11):
                same = [r for r in rows if int(r["episode"]) == episode]
                for field in ("deal_seed", "dealer", "actor", "hcp"):
                    self.assertEqual(len({r[field] for r in same}), 1)
                self.assertEqual({r["trump_policy"] for r in same}, {"partner_aware_tactical"})
                self.assertTrue(all(r["card_actual"] == "tactical" for r in same if r["actor_role"] != "declarer"))
                self.assertTrue(all(r["p_pass"] != "" for r in same if r["bidder"] != "tactical"))
            self.assertTrue((root / "eval" / "graphs" / "comparison.png").exists())


if __name__ == "__main__":
    unittest.main()
