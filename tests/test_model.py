import tempfile
import unittest
from pathlib import Path

import torch

from whist_ai.engine import WhistGame
from whist_ai.model import (
    ACTION_SPACE_VERSION,
    OBSERVATION_SIZE,
    OBSERVATION_VERSION,
    PolicyNetwork,
    RULES_VERSION,
    encode_observation,
    load_checkpoint,
    load_training_checkpoint,
    save_checkpoint,
)
from whist_ai.policies import RulePolicy
from whist_ai.simulator import GameController


class ModelTests(unittest.TestCase):
    def test_observation_encoding_has_stable_size(self):
        controller = GameController(WhistGame(seed=21), [RulePolicy()] * 4)
        encoded = encode_observation(controller.observation(0))
        self.assertEqual(encoded.shape, (OBSERVATION_SIZE,))
        self.assertEqual(encoded.dtype.name, "float32")

    def test_observation_contains_public_card_and_bid_history(self):
        controller = GameController(WhistGame(seed=21), [RulePolicy()] * 4)
        controller.step()
        observation = controller.observation(controller.game.current_player)
        self.assertEqual(len(observation["played_cards"]), 0)
        self.assertEqual(len(observation["bid_history"]), 1)
        self.assertEqual(encode_observation(observation).shape, (OBSERVATION_SIZE,))

    def test_observation_preserves_public_card_owners_and_void_suits(self):
        controller = GameController(WhistGame(seed=22), [RulePolicy()] * 4)
        while not controller.game.trick_history:
            controller.step()
        observation = controller.observation(controller.game.current_player)
        self.assertEqual(len(observation["played_cards_by_player"]), 4)
        self.assertEqual(len(observation["current_trick_by_player"]), 0)
        self.assertEqual(encode_observation(observation).shape, (OBSERVATION_SIZE,))

    def test_checkpoint_round_trip(self):
        network = PolicyNetwork()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            save_checkpoint(network, path)
            restored = load_checkpoint(path)
        for first, second in zip(network.parameters(), restored.parameters()):
            self.assertTrue(torch.equal(first, second))

    def test_checkpoint_records_compatibility_versions(self):
        network = PolicyNetwork()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            save_checkpoint(network, path)
            checkpoint = torch.load(path, map_location="cpu")
        self.assertEqual(checkpoint["observation_version"], OBSERVATION_VERSION)
        self.assertEqual(checkpoint["action_space_version"], ACTION_SPACE_VERSION)
        self.assertEqual(checkpoint["rules_version"], RULES_VERSION)

    def test_training_checkpoint_restores_optimizer_and_episode(self):
        network = PolicyNetwork()
        optimizer = torch.optim.Adam(network.parameters(), lr=3e-4)
        state = torch.zeros((OBSERVATION_SIZE,), dtype=torch.float32)
        loss = network(state, "play")[0].sum()
        loss.backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training_policy.pt"
            save_checkpoint(network, path, optimizer=optimizer, episode=17)
            restored, checkpoint = load_training_checkpoint(path)
            restored_optimizer = torch.optim.Adam(restored.parameters(), lr=3e-4)
            restored_optimizer.load_state_dict(checkpoint["optimizer"])
        self.assertEqual(checkpoint["episode"], 17)
        self.assertEqual(len(restored_optimizer.state), len(optimizer.state))

    def test_old_leaking_observation_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.pt"
            save_checkpoint(PolicyNetwork(), path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            checkpoint["observation_version"] = 3
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "observation_version"):
                load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
