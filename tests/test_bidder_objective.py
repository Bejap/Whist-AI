import unittest
from types import SimpleNamespace

from training.bidder_objective import bidding_utility, numeric_unit_utility
from whist_ai.rewards import numeric_reward


class BidderObjectiveTests(unittest.TestCase):
    def test_numeric_contracts_increase_stakes_and_missed_tricks(self):
        for bid in range(7, 13):
            self.assertLess(numeric_unit_utility(bid, bid), numeric_unit_utility(bid + 1, bid + 1))
            self.assertGreater(numeric_unit_utility(bid, bid - 1), numeric_unit_utility(bid + 1, bid))
        for bid in range(7, 14):
            self.assertGreater(numeric_unit_utility(bid, bid), 0)
            self.assertLess(numeric_unit_utility(bid, bid - 1), 0)
            self.assertLess(numeric_unit_utility(bid, bid - 2), numeric_unit_utility(bid, bid - 1))
        self.assertEqual(numeric_reward(7, 7), 1)
        self.assertEqual(numeric_reward(8, 8), 3)
        self.assertEqual(numeric_reward(9, 9), 5)
        self.assertEqual(numeric_reward(9, 8), -4)
        self.assertEqual(numeric_reward(9, 7), -6)
        self.assertEqual(numeric_reward(13, 12), -14)

    def test_pairwise_payments_reflect_solo_and_extra_stake(self):
        game = SimpleNamespace(phase="complete", current_bid=10, declarer=0, partner_player=0,
                               tricks_won=[10, 1, 1, 1], terminal_reward=lambda player: 5)
        self.assertEqual(numeric_unit_utility(10, 10), 8)
        self.assertEqual(numeric_unit_utility(10, 9), -14)
        self.assertEqual([bidding_utility(game, seat, 1) for seat in range(4)], [24, -8, -8, -8])
        game.tricks_won = [9, 2, 1, 1]
        self.assertEqual([bidding_utility(game, seat, 1) for seat in range(4)], [-42, 14, 14, 14])
        self.assertEqual(bidding_utility(game, 0, 2), -84)
        game.partner_player = 1
        game.tricks_won = [6, 4, 2, 1]
        self.assertEqual([bidding_utility(game, seat, 2) for seat in range(4)], [16, 16, -16, -16])
        game.current_bid = "sol"
        game.partner_player = 0
        self.assertEqual(bidding_utility(game, 0, 2), 5)
        with self.assertRaises(ValueError):
            bidding_utility(game, 0, 0.9)

    def test_pass_is_not_automatically_punished(self):
        game = SimpleNamespace(phase="complete", current_bid=7, declarer=1, partner_player=2,
                               tricks_won=[1, 4, 3, 5])
        self.assertEqual(bidding_utility(game, 2, 1), 4)
        self.assertEqual(bidding_utility(game, 0, 1), -4)
        game.current_bid = "paskrig"
        game.terminal_reward = lambda player: (5, -2, -4, -6)[player]
        self.assertEqual(bidding_utility(game, 0, 1), 5)
        self.assertEqual(bidding_utility(game, 3, 1), -6)


if __name__ == "__main__":
    unittest.main()
