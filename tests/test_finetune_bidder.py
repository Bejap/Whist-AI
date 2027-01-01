import argparse
import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training.bidder_resume import MONITOR_UPGRADE, compatible_bidder_config
from training.finetune_bidder import game_episode, historical_index, resource_status, sampled_gpu_status, save_checkpoint, train
from training.evaluate_finetuned_bidder import evaluate
from training.bidder_game import uses_model
from training.migrate_rule3_seven import migrate
from training.train_declarer_cardplay import save_snapshot
from whist_ai.model import LearnedPolicy, PolicyNetwork
from whist_ai.policies import TacticalPolicy
from whist_ai.resources import GPUStatusUnavailable


def arguments(root, init, card, **kw):
    args = dict(init_from=init, opponent=[init], freeze_every=3, card_checkpoint=card, card_mode="mixed",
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
    def test_monitor_upgrade_requires_both_hashes_and_identical_training_settings(self):
        old, new = MONITOR_UPGRADE
        self.assertEqual(len(new), 64)
        stored = dict(code_sha256=old, seed=2076100000)
        current = dict(stored, code_sha256=new)
        self.assertTrue(compatible_bidder_config(stored, current))
        self.assertFalse(compatible_bidder_config(stored, dict(current, seed=1)))
        self.assertFalse(compatible_bidder_config(stored, dict(current, code_sha256="changed-again")))

    @patch("training.finetune_bidder.resource_status", return_value=(60, 40, 10, None))
    def test_auto_resume_selects_most_episodes_and_skips_incompatible_or_corrupt(self, guard):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            init = bidder_fixture(root, PolicyNetwork())
            train(arguments(root / "whole", init, None, card_mode="tactical", episodes=5))
            search = root / "search"
            train(arguments(search / "first", init, None, card_mode="tactical", episodes=3))
            train(arguments(search / "later_but_shorter", init, None, card_mode="tactical", episodes=1))
            train(arguments(search / "wrong_seed", init, None, card_mode="tactical", episodes=6, seed=1650000010))
            corrupt = search / "bad" / "checkpoints"
            corrupt.mkdir(parents=True)
            (corrupt / "episode_999999999_final.pt").write_bytes(b"not a checkpoint")
            train(arguments(root / "resumed", init, None, card_mode="tactical", target_episode=5,
                            resume_latest=search))
            reference = torch.load(final(root / "whole"), map_location="cpu", weights_only=True)
            actual = torch.load(final(root / "resumed"), map_location="cpu", weights_only=True)
            self.assertEqual(actual["episode"], 5)
            for key, value in reference["model"].items():
                self.assertTrue(torch.equal(value, actual["model"][key]), key)
            self.assertTrue(torch.equal(reference["torch_rng"], actual["torch_rng"]))
            train(arguments(root / "already-done", init, None, card_mode="tactical", target_episode=3,
                            resume_latest=search))
            self.assertFalse((root / "already-done").exists())
            with self.assertRaisesRegex(ValueError, "no compatible"):
                train(arguments(root / "none", init, None, card_mode="tactical",
                                resume_latest=search / "wrong_seed"))
            self.assertFalse((root / "none").exists())

    @patch("training.finetune_bidder._gpu_status", side_effect=[(40, 10), GPUStatusUnavailable("timeout")])
    @patch("training.finetune_bidder.time.monotonic", side_effect=[0, 0.1, 0.9, 1.2])
    def test_gpu_poll_reuses_recent_sample_but_never_returns_stale_on_error(self, clock, query):
        monitor = sampled_gpu_status()
        self.assertEqual(monitor(), (40, 10))
        self.assertEqual(monitor(), (40, 10))
        with self.assertRaisesRegex(GPUStatusUnavailable, "timeout"):
            monitor()
        self.assertEqual(query.call_count, 2)

    @patch("training.finetune_bidder.plotting_headroom", return_value=False)
    @patch("training.finetune_bidder.time.sleep")
    @patch("training.finetune_bidder.resource_status")
    def test_monitor_failure_pauses_and_recovery_resumes_with_headroom(self, resource, sleep, plotting):
        ok = (60, 40, 10, None)
        resource.side_effect = [ok, ok, ok, GPUStatusUnavailable("timeout"), (76, 40, 10, None), ok]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            init = bidder_fixture(root, PolicyNetwork())
            run = root / "monitor-stop"
            train(arguments(run, init, None, card_mode="tactical", episodes=2))
            paused, = (run / "checkpoints").glob("*_cooldown_*.pt")
            self.assertEqual(torch.load(paused, map_location="cpu", weights_only=True)["episode"], 1)
            checkpoint = torch.load(final(run), map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["episode"], 2)
            self.assertEqual(checkpoint["reason"], "final_complete")
            self.assertEqual(sleep.call_count, 2)

    def test_historical_schedule_balances_every_seat_and_reproduces_out_of_order(self):
        for versions in (2, 3, 4):
            seed = 907
            width = 4 * versions
            indices = list(range(20 * width))
            schedule = {i: historical_index(seed, i, versions) for i in indices}
            self.assertEqual(schedule, {i: historical_index(seed, i, versions) for i in reversed(indices)})
            self.assertNotEqual(list(schedule.values()), [historical_index(seed + 1, i, versions) for i in indices])
            for start in range(0, len(indices), width):
                counts = Counter(((seed + i) % 4, schedule[i]) for i in range(start, start + width))
                self.assertEqual(counts, Counter({(seat, version): 1 for seat in range(4)
                                                   for version in range(versions)}))

    def test_tactical_card_control_keeps_legal_rebids_and_records_them(self):
        class BidSequence(TacticalPolicy):
            def __init__(self, *bids):
                self.bids = iter(bids)

            def choose_bid(self, observation, legal):
                return next(self.bids, "pass")

        # Focal seat opens 7, one opponent raises to 10, focal raises to 13.
        index = 1
        opponents = [("raise", BidSequence(10)), ("pass", BidSequence()), ("pass", BidSequence())]
        row = game_episode(BidSequence(7, 13), None, 1, index, 1, opponents, 0)
        self.assertEqual((row["bids"], row["own_rebids"], row["contract"]), ("7|13", 1, 13))
        self.assertEqual((row["actor_role"], row["card_mode"], row["card_assigned"], row["card_actual"]),
                         ("declarer", "tactical", "tactical", "tactical"))
        self.assertEqual(row["model_card_decisions"], 0)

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
            with self.assertRaisesRegex(ValueError, "configuration"):
                train(arguments(root / "different-card-mode", init, None, card_mode="tactical",
                                resume=final(root / "first")))

    @patch("training.finetune_bidder.resource_status", return_value=(60, 40, 10, None))
    def test_tactical_training_manifest_does_not_load_card_weights(self, guard):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            init = bidder_fixture(root, PolicyNetwork())
            with self.assertRaisesRegex(ValueError, "requires"):
                train(arguments(root / "bad", init, None))
            with patch("training.finetune_bidder.frozen_card_player") as load_card:
                train(arguments(root / "control", init, None, card_mode="tactical", episodes=2))
                load_card.assert_not_called()
            data = torch.load(final(root / "control"), map_location="cpu", weights_only=True)
            self.assertEqual(data["config"]["historical_schedule"], "balanced_per_seat_v1")
            self.assertEqual(data["config"]["mixture"], "all_tactical")
            self.assertIsNone(data["config"]["card_checkpoint"])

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
            with self.assertRaisesRegex(ValueError, "overlaps"):
                evaluate(None, [checkpoint], [init], root / "overlap-blocks", [2100000000, 2100000001], 2,
                         card_mode="tactical")
            with self.assertRaisesRegex(ValueError, "overlaps"):
                evaluate(None, [checkpoint], [init], root / "overlap-legacy-card", 3276721, 2,
                         card_mode="tactical")
            evaluate(None, [checkpoint], [init], root / "paired-control", [2100000000, 2100100000], 2,
                     card_mode="tactical")
            with (root / "paired-control" / "metrics.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 16)
            self.assertEqual({r["evaluation_seed"] for r in rows}, {"2100000000", "2100100000"})
            self.assertEqual({r["card_actual"] for r in rows}, {"tactical"})


if __name__ == "__main__":
    unittest.main()
