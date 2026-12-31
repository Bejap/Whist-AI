import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training.migrate_observation_v4 import migrate
from training.migrate_rules_v2 import migrate as migrate_rules
from whist_ai.engine import BID_ORDER, GameStateError, WhistGame
from whist_ai.model import (ACTION_SPACE_VERSION, LEGACY_OBSERVATION_SIZE,
                            OBSERVATION_SIZE, OBSERVATION_VERSION, RULES_VERSION,
                            LearnedPolicy, PolicyNetwork, encode_observation, load_training_checkpoint)
from whist_ai.policies import RulePolicy
from whist_ai.simulator import GameController


class ObservationV5Tests(unittest.TestCase):
    def test_all_contracts_have_distinct_encoding(self):
        observations = []
        for contract in (*BID_ORDER, "paskrig"):
            game = WhistGame(seed=7)
            game.start_fixed_contract(contract, declarer=0, trump_suit=None if contract == 7 else 0, partner_suit=1)
            obs = GameController(game, [RulePolicy()] * 4).observation(game.current_player)
            observations.append(encode_observation(obs))
        self.assertEqual(len({vector.tobytes() for vector in observations}), len(observations))
        self.assertTrue(all(vector.shape == (OBSERVATION_SIZE,) for vector in observations))

    def test_masked_model_selects_legal_actions_for_every_contract_and_seat(self):
        torch.set_num_threads(1)
        policy = LearnedPolicy(PolicyNetwork(), deterministic=True)
        for contract in (*BID_ORDER, "paskrig"):
            game = WhistGame(seed=7)
            game.start_fixed_contract(contract, declarer=0, trump_suit=None if contract == 7 else 0, partner_suit=1)
            controller = GameController(game, [policy] * 4)
            for seat in range(4):
                game.current_player = seat
                legal = game.legal_cards(seat)
                self.assertIn(policy.choose_card(controller.observation(seat), legal), legal)
                policy.clear_transitions()
        game = WhistGame(seed=8)
        controller = GameController(game, [policy] * 4)
        legal = game.legal_bids()
        self.assertIn(policy.choose_bid(controller.observation(game.current_player), legal), legal)

    def test_visible_bordlaegger_cards_are_encoded_for_all_roles(self):
        game = WhistGame(seed=4)
        game.start_fixed_contract("bordlaegger", declarer=0)
        controller = GameController(game, [RulePolicy()] * 4)
        before = encode_observation(controller.observation(game.current_player))
        self.assertFalse(before[LEGACY_OBSERVATION_SIZE:LEGACY_OBSERVATION_SIZE + 52].any())
        controller.step()
        for seat in range(4):
            vector = encode_observation(controller.observation(seat))
            encoded = vector[LEGACY_OBSERVATION_SIZE:LEGACY_OBSERVATION_SIZE + 52]
            self.assertEqual(set(np.flatnonzero(encoded)), {s * 13 + r for s, r in game.hands[0]})

    def test_auction_order_is_encoded(self):
        controller = GameController(WhistGame(seed=2), [RulePolicy()] * 4)
        first = controller.observation(0)
        second = copy.deepcopy(first)
        first["bid_history"] = ((1, 7), (2, "pass"), (3, 8))
        second["bid_history"] = ((1, 7), (3, 8), (2, "pass"))
        self.assertFalse(np.array_equal(encode_observation(first), encode_observation(second)))

    def test_called_card_is_public_but_hidden_holder_is_not(self):
        game = WhistGame(seed=22)
        game.start_fixed_contract(7, declarer=0, partner_suit=1)
        controller = GameController(game, [RulePolicy()] * 4)
        obs = controller.observation(0)
        self.assertEqual(obs["called_card"], game.partner_card)
        self.assertIsNone(obs["partner_player"])
        original = encode_observation(obs)
        game.partner_player = (game.partner_player + 1) % 4
        self.assertTrue(np.array_equal(original, encode_observation(controller.observation(0))))
        ace_pos = LEGACY_OBSERVATION_SIZE + 52 + 2
        self.assertEqual(original[ace_pos], 1)
        game.partner_card = (1, 11)
        king = encode_observation(controller.observation(0))
        self.assertEqual(king[LEGACY_OBSERVATION_SIZE + 52 + 1], 1)
        self.assertEqual(king[ace_pos], 0)

    def test_swapping_hidden_hands_does_not_change_observer_input(self):
        game = next(g for seed in range(100) if (g := WhistGame(seed=seed))
                    and (g.start_fixed_contract(7, declarer=0, partner_suit=1) is None)
                    and g.partner_player != 0)
        controller = GameController(game, [RulePolicy()] * 4)
        before = encode_observation(controller.observation(0))
        holder = game.partner_player
        other = next(seat for seat in (1, 2, 3) if seat != holder)
        called = game.partner_card
        replacement = game.hands[other][0]
        game.hands[holder].remove(called)
        game.hands[other].remove(replacement)
        game.hands[holder].append(replacement)
        game.hands[other].append(called)
        game.partner_player = other
        after = encode_observation(controller.observation(0))
        self.assertTrue(np.array_equal(before, after))

    def test_illegal_card_is_rejected_without_replacement(self):
        class BadPolicy(RulePolicy):
            def choose_card(self, observation, legal_cards):
                return (99, 99)
        game = WhistGame(seed=7)
        game.start_fixed_contract(7, declarer=0, partner_suit=1)
        controller = GameController(game, [BadPolicy()] * 4)
        before = copy.deepcopy(game.hands)
        with self.assertRaises(GameStateError):
            controller.step()
        self.assertEqual(before, game.hands)
        self.assertEqual(controller.decisions, [])

    def test_v4_copy_preserves_logits_and_cannot_overwrite(self):
        torch.manual_seed(7)
        network = PolicyNetwork()
        state = network.state_dict()
        state["body.0.weight"] = state["body.0.weight"][:, :LEGACY_OBSERVATION_SIZE].clone()
        old_weight = state["body.0.weight"].clone()
        with tempfile.TemporaryDirectory() as root:
            old = Path(root) / "old.pt"
            new = Path(root) / "new.pt"
            torch.save(dict(model=state, observation_size=LEGACY_OBSERVATION_SIZE,
                            observation_version=4, action_space_version=ACTION_SPACE_VERSION,
                            rules_version=1, policy_role="declarer_card_play", episode=50), old)
            migrate(old, new)
            migrated, data = load_training_checkpoint(new)
            self.assertEqual(data["observation_version"], OBSERVATION_VERSION)
            self.assertNotIn("optimizer", data)
            weight = migrated.state_dict()["body.0.weight"]
            self.assertTrue(torch.equal(weight[:, :LEGACY_OBSERVATION_SIZE], old_weight))
            self.assertEqual(torch.count_nonzero(weight[:, LEGACY_OBSERVATION_SIZE:]).item(), 0)
            x = torch.randn(OBSERVATION_SIZE)
            old_features = torch.nn.functional.linear(x[:LEGACY_OBSERVATION_SIZE], old_weight, state["body.0.bias"])
            self.assertTrue(torch.allclose(migrated.body[0](x), old_features, atol=1e-6))
            with self.assertRaises(FileExistsError):
                migrate(old, new)
            source = torch.load(old, weights_only=True)
            source["observation_version"] = 3
            torch.save(source, old)
            with self.assertRaisesRegex(ValueError, "observation_version"):
                migrate(old, Path(root) / "rejected.pt")

    def test_rules_v2_cannot_resume_but_can_be_explicitly_warm_started(self):
        state = PolicyNetwork().state_dict()
        with tempfile.TemporaryDirectory() as root:
            old, new = Path(root) / "old.pt", Path(root) / "new.pt"
            torch.save(dict(model=state, observation_size=OBSERVATION_SIZE,
                            observation_version=OBSERVATION_VERSION, action_space_version=ACTION_SPACE_VERSION,
                            rules_version=2, policy_role="general_card_play", episode=123), old)
            original = old.read_bytes()
            with self.assertRaisesRegex(ValueError, "rules_version"):
                load_training_checkpoint(old)
            migrate_rules(old, new)
            _, copied = load_training_checkpoint(new)
            self.assertEqual(copied["rules_version"], RULES_VERSION)
            self.assertEqual(copied["initialization"]["source_episode"], 123)
            self.assertNotIn("optimizer", copied)
            self.assertEqual(old.read_bytes(), original)
            with self.assertRaises(FileExistsError):
                migrate_rules(old, new)
