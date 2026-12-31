import unittest
from unittest.mock import patch

import numpy as np

import torch

from training.bidder_game import BiddingAndCards, play_bidder_game, uses_model
from whist_ai.engine import WhistGame
from whist_ai.model import LearnedPolicy, PolicyNetwork, encode_observation
from whist_ai.policies import TacticalPolicy
from whist_ai.simulator import GameController


class BidderGameTests(unittest.TestCase):
    def test_exact_reproducible_70_30_assignment(self):
        for start in range(0, 100, 10):
            flags = [uses_model(42, i) for i in range(start, start + 10)]
            self.assertEqual(sum(flags), 3)
            self.assertEqual(flags, [uses_model(42, i) for i in range(start, start + 10)])

    def test_numeric_only_rejects_bad_actions_instead_of_replacing_them(self):
        class InvalidBid:
            def choose_bid(self, observation, legal): return "sol"
        policy = BiddingAndCards(InvalidBid(), TacticalPolicy(), "numeric")
        with self.assertRaisesRegex(ValueError, "illegal or excluded"):
            policy.choose_bid({}, ("pass", 7, "sol"))

    def test_illegal_declarations_are_rejected(self):
        class Bad:
            def choose_trump(self, observation, legal): return 9
            def choose_partner(self, observation, legal): return 2
        policy = BiddingAndCards(Bad(), TacticalPolicy(), "numeric")
        with self.assertRaisesRegex(ValueError, "illegal trump"):
            policy.choose_trump({}, (0, 1, 2, 3))
        with self.assertRaisesRegex(ValueError, "illegal partner"):
            policy.choose_partner({}, (0, 1, 3))

    def test_masked_network_only_selects_supplied_legal_actions(self):
        torch.manual_seed(7)
        policy = LearnedPolicy(PolicyNetwork())
        game = WhistGame(seed=7)
        actor = game.current_player
        controller = GameController(game, [TacticalPolicy() for _ in range(4)])
        for _ in range(20):
            observation = controller.observation(actor)
            self.assertIn(policy.choose_bid(observation, ("pass", 8, 10)), ("pass", 8, 10))
            game.phase = "choose_trump"
            observation = controller.observation(actor)
            self.assertIn(policy.choose_trump(observation, (1, 3)), (1, 3))
            game.phase = "choose_partner"
            observation = controller.observation(actor)
            self.assertEqual(policy.choose_partner(observation, (2,)), 2)
            game.phase = "bidding"
        policy.clear_transitions()

    def test_hidden_hands_do_not_enter_bidding_or_declaration_observations(self):
        game = WhistGame(seed=32, dealer=0)
        controller = GameController(game, [TacticalPolicy() for _ in range(4)])
        actor = game.current_player
        for phase in ("bidding", "choose_trump", "choose_partner"):
            game.phase = phase
            before = controller.observation(actor)
            encoded = encode_observation(before)
            others = [seat for seat in range(4) if seat != actor]
            game.hands[others[0]], game.hands[others[1]] = game.hands[others[1]], game.hands[others[0]]
            after = controller.observation(actor)
            self.assertEqual(before, after)
            np.testing.assert_array_equal(encoded, encode_observation(after))
            self.assertNotIn("hands", after)
            self.assertIsNone(after["partner_player"])

    def test_own_ace_and_own_king_are_legal_calls(self):
        for all_aces in (False, True):
            game = WhistGame(seed=41)
            declarer = 0
            wanted = [(1, 12)] if not all_aces else [(s, 12) for s in range(4)] + [(1, 11)]
            for card in wanted:
                owner = next(s for s in range(4) if card in game.hands[s])
                if owner != declarer:
                    replacement = next(c for c in game.hands[declarer] if c not in wanted)
                    game.hands[owner].remove(card); game.hands[owner].append(replacement)
                    game.hands[declarer].remove(replacement); game.hands[declarer].append(card)
            game.current_player = declarer
            game.bid(declarer, 7)
            for _ in range(3):
                game.pass_bid(game.current_player)
            self.assertIn(1, game.legal_partner_suits(declarer))
            game.choose_partner_suit(declarer, 1)
            self.assertIsNone(game.trump_suit)
            self.assertEqual(game.partner_card, (1, 11 if all_aces else 12))
            self.assertEqual(game.partner_player, declarer)

    def test_assigned_numeric_model_is_not_used_in_paskrig(self):
        class AlwaysPass(TacticalPolicy):
            def choose_bid(self, observation, legal): return "pass"
        class NeverCard:
            def choose_card(self, observation, legal): raise AssertionError("numeric model used in paskrig")
            def clear_transitions(self): pass
        index = next(i for i in range(10) if uses_model(45, i))
        with patch("training.bidder_game.TacticalPolicy", AlwaysPass):
            result = play_bidder_game(AlwaysPass(), NeverCard(), 45, index, "numeric", 1)
        self.assertEqual(result["contract"], "paskrig")
        self.assertEqual(result["model_numeric_play_used"], 0)
        self.assertEqual(result["model_card_decisions"], 0)

    def test_complete_real_auctions_do_not_train_frozen_card_player(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        bidder = LearnedPolicy(PolicyNetwork())
        card = LearnedPolicy(PolicyNetwork(), deterministic=True)
        before = {name: tensor.clone() for name, tensor in card.network.state_dict().items()}
        for index in range(12):
            bidder.clear_transitions()
            result = play_bidder_game(bidder, card, 500, index, "numeric", 1.0)
            self.assertTrue(result["first_bid"] == "pass" or result["first_bid"].isdigit())
            self.assertTrue(result["contract"] == "paskrig" or isinstance(result["contract"], int))
            self.assertEqual(card.transitions, [])
            self.assertEqual(result["card_model_seats"].count("1"), int(uses_model(500, index)))
            self.assertEqual(result["card_model_seats"][result["actor"]], "1" if uses_model(500, index) else "0")
            self.assertTrue(bidder.transitions)
        for name, value in card.network.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))


if __name__ == "__main__":
    unittest.main()
