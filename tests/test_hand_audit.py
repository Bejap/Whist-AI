import unittest
from experiments.audit_hand_index import pair_auc
from experiments.rollout_opening_bid import play_action, sample_hands
from whist_ai.engine import WhistGame
from whist_ai.model import LearnedPolicy, PolicyNetwork
import torch


class HandAuditTests(unittest.TestCase):
    def test_pair_auc_uses_order_and_half_credit_for_ties(self):
        self.assertEqual(pair_auc([(3, 1), (1, 0)]), 1.0)
        self.assertEqual(pair_auc([(1, 1), (3, 0)]), 0.0)
        self.assertEqual(pair_auc([(1, 1), (1, 0)]), 0.5)
        self.assertIsNone(pair_auc([(1, 1)]))

    def test_rollout_samples_only_from_known_hand_and_seed(self):
        game = WhistGame(seed=7)
        hand, seat = tuple(game.hands[0]), 0
        first = sample_hands(hand, seat, 44)
        second = sample_hands(hand, seat, 44)
        self.assertEqual(first, second)
        self.assertEqual(set(first[seat]), set(hand))
        self.assertEqual([len(h) for h in first], [13] * 4)
        self.assertEqual(len({card for h in first for card in h}), 52)
        with self.assertRaises(ValueError):
            sample_hands(hand[:-1], seat, 44)

    def test_opening_actions_complete_without_mutating_the_deal(self):
        torch.set_num_threads(1)
        game = WhistGame(seed=7)
        original = [list(hand) for hand in game.hands]
        policy = LearnedPolicy(PolicyNetwork(), deterministic=True)
        for action in game.legal_bids():
            reward, contract, declarer, role, success = play_action(game.hands, game.dealer, action, policy)
            self.assertIsInstance(reward, int)
            self.assertIn(role, ("declarer", "partner", "defender", "individual"))
            self.assertIn(success, (0, 1))
            self.assertEqual(policy.transitions, [])
            self.assertEqual(game.hands, original)
        with self.assertRaises(ValueError):
            play_action(game.hands, game.dealer, "illegal", policy)
