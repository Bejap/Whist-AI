import unittest
import numpy as np
import torch
import tempfile
import copy
import json
from pathlib import Path
from unittest.mock import patch
from training.train_declarer_cardplay import DemonstrationPolicy, MixedCoachingPolicy, train, update_from_demonstrations, update_ppo_batch
from training.train import update_cardplay_vectorized, update_policy
from tests.test_bounded_training import arguments
from whist_ai.engine import WhistGame
from whist_ai.model import OBSERVATION_SIZE, LearnedPolicy, PolicyNetwork
from whist_ai.policies import ContractFamilyRouter, NoloDeclarerRouter, TacticalPolicy
from whist_ai.simulator import GameController


class ImitationTests(unittest.TestCase):
    def test_batch_ppo_rejects_illegal_actions(self):
        network = PolicyNetwork()
        optimizer = torch.optim.Adam(network.parameters(), lr=3e-4)
        episodes = [{"reward": 1.0, "transitions": [(torch.zeros(OBSERVATION_SIZE), (1,), 0, 0.0, 0.0)]}]
        with self.assertRaisesRegex(ValueError, "illegal action"):
            update_ppo_batch(network, optimizer, episodes, 1, 16, "cpu")

    def test_vectorized_update_matches_original_cardplay(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        network = PolicyNetwork()
        policy = LearnedPolicy(network)
        game = WhistGame(seed=7)
        game.start_fixed_contract(7, declarer=0, trump_suit=0, partner_suit=1)
        reward = GameController(game, [policy, TacticalPolicy(), TacticalPolicy(), TacticalPolicy()]).run()[0]
        other = LearnedPolicy(copy.deepcopy(network))
        other.transitions = list(policy.transitions)
        opt1 = torch.optim.Adam(network.parameters(), lr=3e-4)
        opt2 = torch.optim.Adam(other.network.parameters(), lr=3e-4)
        loss1 = update_policy(policy, opt1, reward, 2)
        loss2 = update_cardplay_vectorized(other, opt2, reward, 2)
        self.assertAlmostEqual(loss1, loss2, places=4)
        for a, b in zip(network.parameters(), other.network.parameters()):
            self.assertTrue(torch.allclose(a, b, atol=1e-5, rtol=1e-5))

    def test_family_router_uses_only_public_contract(self):
        class Stub:
            def __init__(self, value): self.value = value
            def choose_card(self, observation, legal): return self.value
        router = ContractFamilyRouter(Stub("numeric"), Stub("nolo"))
        for contract in ("sol", "ren sol", "bordlaegger", "paskrig"):
            self.assertEqual(router.choose_card({"current_bid": contract}, ()), "nolo")
        for contract in range(7, 14):
            self.assertEqual(router.choose_card({"current_bid": contract}, ()), "numeric")

    @patch("training.train_declarer_cardplay.resource_status", side_effect=[(70, 40, 10, None), RuntimeError("sensor error")])
    def test_exception_is_not_reported_as_completion(self, resource):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError, "sensor error"):
                train(arguments(Path(root) / "run", curriculum="general", episodes=2))
            self.assertTrue(list((Path(root) / "run" / "checkpoints").glob("*final_error_*.pt")))
            self.assertFalse(list((Path(root) / "run" / "checkpoints").glob("*final_complete_*.pt")))
            manifest = json.loads((Path(root) / "run" / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["arguments"]["episodes"], 2)

    def test_coaching_labels_every_state_and_executes_selected_policy(self):
        class Stub:
            def __init__(self, action): self.action, self.calls = action, 0
            def choose_card(self, observation, legal):
                self.calls += 1
                return self.action
        teacher, learner = Stub((0, 0)), Stub((0, 1))
        policy = MixedCoachingPolicy(learner, teacher)
        with patch("training.train_declarer_cardplay.torch.rand", return_value=torch.tensor(0.1)):
            self.assertEqual(policy.choose_card({}, ((0, 0), (0, 1))), (0, 0))
        with patch("training.train_declarer_cardplay.torch.rand", return_value=torch.tensor(0.9)):
            self.assertEqual(policy.choose_card({}, ((0, 0), (0, 1))), (0, 1))
        self.assertEqual((teacher.calls, learner.calls), (2, 1))

    def test_router_only_routes_public_nolo_declarer_role(self):
        class Stub:
            def __init__(self, value): self.value = value
            def choose_card(self, observation, legal): return self.value
            def clear_transitions(self): pass
        router = NoloDeclarerRouter(Stub("general"), Stub("specialist"))
        self.assertEqual(router.choose_card({"current_bid": "sol", "player": 1, "declarer": 1}, ()), "specialist")
        self.assertEqual(router.choose_card({"current_bid": "sol", "player": 2, "declarer": 1}, ()), "general")
        self.assertEqual(router.choose_card({"current_bid": "paskrig", "player": 1, "declarer": None}, ()), "general")
        self.assertEqual(router.choose_card({"current_bid": 9, "player": 1, "declarer": 1}, ()), "general")

    def test_teacher_only_records_legal_action_and_player_observation(self):
        game = WhistGame(seed=7)
        game.start_fixed_contract(7, declarer=0, trump_suit=0, partner_suit=1)
        teacher = DemonstrationPolicy()
        controller = GameController(game, [teacher] * 4)
        controller.run()
        self.assertTrue(teacher.records)
        for state, legal, action in teacher.records:
            self.assertEqual(state.shape, (OBSERVATION_SIZE,))
            self.assertIn(action, legal)

    def test_updates_teacher_likelihood_and_rejects_illegal_labels(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        network = PolicyNetwork()
        optimizer = torch.optim.Adam(network.parameters(), lr=3e-4)
        state = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        records = [(state, (0, 1), 0)] * 4
        initial = network(torch.from_numpy(state), "play")[0].detach()
        update_from_demonstrations(network, optimizer, records, 5, "cpu")
        after = network(torch.from_numpy(state), "play")[0].detach()
        self.assertGreater(float(after[0] - after[1]), float(initial[0] - initial[1]))
        with self.assertRaises(ValueError):
            update_from_demonstrations(network, optimizer, [(state, (1,), 0)], 1, "cpu")

    @patch("training.train_declarer_cardplay.resource_status", return_value=(70, 40, 10, None))
    def test_imitation_checkpoint_cannot_resume_as_reward_training(self, resource):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "imitation"
            train(arguments(path, curriculum="general", objective="imitation", episodes=1))
            checkpoint = next((path / "checkpoints").glob("*final_*.pt"))
            with self.assertRaisesRegex(ValueError, "configuration"):
                train(arguments(Path(root) / "wrong", curriculum="general", resume=checkpoint, episodes=1))

    @patch("training.train_declarer_cardplay.resource_status", return_value=(70, 40, 10, None))
    def test_coaching_resume_preserves_random_sequence(self, resource):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            common = dict(curriculum="general", objective="coaching")
            train(arguments(root / "whole", episodes=3, **common))
            train(arguments(root / "first", episodes=1, **common))
            checkpoint = next((root / "first" / "checkpoints").glob("*final_*.pt"))
            train(arguments(root / "continued", resume=checkpoint, episodes=2, **common))
            whole = torch.load(next((root / "whole" / "checkpoints").glob("*final_*.pt")), map_location="cpu", weights_only=False)
            continued = torch.load(next((root / "continued" / "checkpoints").glob("*final_*.pt")), map_location="cpu", weights_only=False)
            self.assertTrue(torch.equal(whole["torch_rng"], continued["torch_rng"]))
            for name in whole["model"]:
                self.assertTrue(torch.equal(whole["model"][name], continued["model"][name]), name)

    @patch("training.train_declarer_cardplay.resource_status", return_value=(70, 40, 10, None))
    def test_batch_resume_preserves_pending_data_and_update(self, resource):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            common = dict(curriculum="general", objective="ppo-batch", scenario_group="nolo",
                          batch_episodes=3, minibatch_size=16, seed=1999)
            train(arguments(root / "whole", episodes=6, **common))
            train(arguments(root / "first", episodes=2, **common))
            checkpoint = next((root / "first" / "checkpoints").glob("*final_*.pt"))
            data = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(len(data["pending_episodes"]), 2)
            train(arguments(root / "continued", resume=checkpoint, episodes=4, **common))
            whole = torch.load(next((root / "whole" / "checkpoints").glob("*final_*.pt")), map_location="cpu", weights_only=False)
            resumed = torch.load(next((root / "continued" / "checkpoints").glob("*final_*.pt")), map_location="cpu", weights_only=False)
            self.assertEqual(resumed["pending_episodes"], [])
            self.assertTrue(torch.equal(whole["torch_rng"], resumed["torch_rng"]))
            for name in whole["model"]:
                self.assertTrue(torch.equal(whole["model"][name], resumed["model"][name]), name)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    @patch("training.train_declarer_cardplay.resource_status", return_value=(70, 40, 10, None))
    def test_hybrid_cuda_resume_preserves_pending_data(self, resource):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            common = dict(curriculum="general", objective="ppo-batch", scenario_group="nolo",
                          batch_episodes=3, minibatch_size=16, seed=1999,
                          device="cuda", rollout_device="cpu")
            train(arguments(root / "whole", episodes=6, **common))
            train(arguments(root / "first", episodes=2, **common))
            checkpoint = next((root / "first" / "checkpoints").glob("*final_*.pt"))
            train(arguments(root / "continued", resume=checkpoint, episodes=4, **common))
            whole = torch.load(next((root / "whole" / "checkpoints").glob("*final_*.pt")), map_location="cpu", weights_only=False)
            resumed = torch.load(next((root / "continued" / "checkpoints").glob("*final_*.pt")), map_location="cpu", weights_only=False)
            self.assertEqual(resumed["pending_episodes"], [])
            self.assertTrue(torch.equal(whole["torch_rng"], resumed["torch_rng"]))
            for name in whole["model"]:
                self.assertTrue(torch.equal(whole["model"][name], resumed["model"][name]), name)
