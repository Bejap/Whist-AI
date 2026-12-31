import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from training.general_scenarios import SCENARIOS, make_general_scenario
from training.train_batched import RolloutStopped, collect_cohort, train
from whist_ai.model import PolicyNetwork, encode_observation
from whist_ai.simulator import GameController


def args(path, **kw):
    d = dict(run_dir=Path(path), resume=None, scenario_group="numeric", device="cpu",
             sampling="uniform", opponents="mixed", seed=271828, episodes=4,
             cohort_size=2, batch_episodes=4, minibatch_size=64, update_epochs=1,
             max_seconds=60, checkpoint_seconds=1700, graph_seconds=300, graph_window=50000,
             memory_limit=80, gpu_temperature_limit=80, gpu_memory_limit=90)
    d.update(kw)
    return argparse.Namespace(**d)


class BatchedTests(unittest.TestCase):
    @patch("training.train_batched.resource_status", return_value=(70, 40, 10, None))
    @patch("training.train_batched.render_isolated", side_effect=RuntimeError("plot process exited"))
    def test_graph_failure_keeps_completed_run(self, render, _resource):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "run"
            train(args(path))
            render.assert_called_once()
            self.assertTrue(list((path / "checkpoints").glob("episode_000000004_final_*.pt")))
            self.assertEqual(len((path / "metrics.csv").read_text().splitlines()), 5)

    @patch("training.train_batched.resource_status", return_value=(80, 40, 10, "RAM limit"))
    @patch("training.train_batched.load_training_checkpoint")
    def test_preflight_stops_before_loading_or_publishing(self, load, _resource):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            with self.assertRaisesRegex(RuntimeError, "before model load"):
                train(args(path / "new", resume=path / "old.pt"))
            load.assert_not_called()
            self.assertFalse((path / "new").exists())

    @patch("training.train_batched.resource_status", return_value=(70, 40, 10, None))
    def test_profiling_preserves_training_and_records_phases(self, _resource):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as root:
                root = Path(root)
                train(args(root / "normal", device=device))
                train(args(root / "profile", device=device, profile=True))
                normal = torch.load(next((root / "normal" / "checkpoints").glob("*.pt")), map_location="cpu", weights_only=False)
                profiled = torch.load(next((root / "profile" / "checkpoints").glob("*.pt")), map_location="cpu", weights_only=False)
                self.assertEqual(normal["config"], profiled["config"])
                for name in normal["model"]:
                    self.assertTrue(torch.equal(normal["model"][name], profiled["model"][name]), name)
                phases = json.loads((root / "profile" / "profile.json").read_text())["seconds"]
                self.assertTrue({"simulation", "preparation_transfer", "model_action", "ppo_update", "checkpoint", "graph"} <= phases.keys())
                self.assertTrue(all(value >= 0 for value in phases.values()))

    @patch("training.train_batched.resource_status", return_value=(70, 40, 10, None))
    def test_interrupted_inflight_cohort_is_replayed(self, _resource):
        cohorts = 0
        def interrupted(*arguments):
            nonlocal cohorts
            cohorts += 1
            if cohorts == 1:
                return collect_cohort(*arguments)
            calls = 0
            def stop_midway():
                nonlocal calls
                calls += 1
                if calls == 4:
                    raise RolloutStopped("test")
            return collect_cohort(*arguments[:-1], stop_midway)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as root:
                cohorts = 0
                root = Path(root)
                train(args(root / "whole", device=device, episodes=6))
                with patch("training.train_batched.collect_cohort", side_effect=interrupted):
                    train(args(root / "interrupted", device=device, episodes=6))
                checkpoint = next((root / "interrupted" / "checkpoints").glob("*.pt"))
                checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
                self.assertEqual(checkpoint_data["episode"], 2)
                self.assertEqual(len(checkpoint_data["pending_episodes"]), 2)
                train(args(root / "continued", resume=checkpoint, device=device))
                whole = torch.load(next((root / "whole" / "checkpoints").glob("*.pt")), map_location="cpu", weights_only=False)
                resumed = torch.load(next((root / "continued" / "checkpoints").glob("*.pt")), map_location="cpu", weights_only=False)
                self.assertTrue(torch.equal(whole["torch_rng"], resumed["torch_rng"]))
                if device == "cuda":
                    self.assertTrue(torch.equal(whole["cuda_rng"][0], resumed["cuda_rng"][0]))
                for name in whole["model"]:
                    self.assertTrue(torch.equal(whole["model"][name], resumed["model"][name]), name)

    def test_all_contracts_roles_observations_and_legal_actions(self):
        torch.manual_seed(7)
        for group in (tuple(x for x in SCENARIOS if isinstance(x[0], int)),
                      tuple(x for x in SCENARIOS if not isinstance(x[0], int))):
            games = collect_cohort(PolicyNetwork(), "cpu", range(len(group)), 189000,
                                   group, "uniform", "tactical", lambda: None)
            self.assertEqual([(x["controller"].game.current_bid, x["role"]) for x in games], list(group))
            for index, item in enumerate(games):
                ctl, learner = item["controller"], item["learner"]
                self.assertEqual(ctl.game.phase, "complete")
                replay, replay_learner, _, _ = make_general_scenario(index, 189000, "uniform", group)
                self.assertEqual(learner, replay_learner)
                replay_ctl = GameController(replay, [None] * 4)
                records = iter(item["transitions"])
                for decision in ctl.decisions:
                    self.assertEqual(replay.current_player, decision.player)
                    legal_cards = replay.legal_cards(decision.player)
                    self.assertIn(decision.action, legal_cards)
                    if decision.player == learner:
                        state, legal, action, _, _ = next(records)
                        self.assertEqual(tuple(s * 13 + r for s, r in legal_cards), legal)
                        self.assertEqual(divmod(action, 13), decision.action)
                        self.assertTrue(torch.equal(state, torch.from_numpy(encode_observation(replay_ctl.observation(learner)))))
                    replay.play_card(decision.player, decision.action)
                self.assertEqual(replay.tricks_won, ctl.game.tricks_won)
                self.assertEqual(list(records), [])

    @patch("training.train_batched.resource_status", return_value=(70, 40, 10, None))
    def test_resume_matches_continuous_with_pending_cohort(self, _resource):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for group in ("numeric", "nolo"):
                with self.subTest(device=device, group=group), tempfile.TemporaryDirectory() as root:
                    root = Path(root)
                    common = dict(device=device, scenario_group=group)
                    train(args(root / "whole", episodes=6, **common))
                    train(args(root / "first", episodes=2, **common))
                    first = next((root / "first" / "checkpoints").glob("*.pt"))
                    intermediate = torch.load(first, map_location="cpu", weights_only=False)
                    self.assertEqual(len(intermediate["pending_episodes"]), 2)
                    train(args(root / "continued", resume=first, episodes=4, **common))
                    whole = torch.load(next((root / "whole" / "checkpoints").glob("*.pt")), map_location="cpu", weights_only=False)
                    resumed = torch.load(next((root / "continued" / "checkpoints").glob("*.pt")), map_location="cpu", weights_only=False)
                    self.assertEqual(len(whole["pending_episodes"]), 2)
                    self.assertEqual(len(resumed["pending_episodes"]), 2)
                    self.assertTrue(torch.equal(whole["torch_rng"], resumed["torch_rng"]))
                    if device == "cuda":
                        self.assertTrue(torch.equal(whole["cuda_rng"][0], resumed["cuda_rng"][0]))
                    for name in whole["model"]:
                        self.assertTrue(torch.equal(whole["model"][name], resumed["model"][name]), name)
                    for left, right in zip(whole["pending_episodes"], resumed["pending_episodes"]):
                        self.assertEqual(left["reward"], right["reward"])
                        self.assertEqual(len(left["transitions"]), len(right["transitions"]))
                        for lt, rt in zip(left["transitions"], right["transitions"]):
                            self.assertTrue(torch.equal(lt[0], rt[0]))
                            self.assertEqual(lt[1:], rt[1:])
                    for key in whole["optimizer"]["state"]:
                        for name, value in whole["optimizer"]["state"][key].items():
                            other = resumed["optimizer"]["state"][key][name]
                            self.assertTrue(torch.equal(value, other) if torch.is_tensor(value) else value == other)


if __name__ == "__main__":
    unittest.main()
