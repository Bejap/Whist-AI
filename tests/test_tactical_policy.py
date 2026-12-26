import unittest

from training.general_scenarios import SCENARIOS, make_general_scenario
from whist_ai.policies import TacticalPolicy
from whist_ai.simulator import GameController


class TacticalPolicyTests(unittest.TestCase):
    def test_baseline_can_bid_sol_on_a_weak_hand(self):
        hand = tuple((suit, rank) for suit in range(3) for rank in range(4)) + ((3, 0),)
        self.assertEqual(TacticalPolicy().choose_bid({"hand": hand}, ("pass", 7, 8, "sol", 9)), "sol")

    def test_selects_legal_cards_in_complete_games_across_contracts(self):
        for index in range(len(SCENARIOS) * 2):
            game, _, _, _ = make_general_scenario(index, 2050000000)
            controller = GameController(game, [TacticalPolicy()] * 4)
            controller.run()
            self.assertTrue(sum(game.tricks_won) == 13 or game._nolo_failed())

    def test_solo_player_avoids_winning_if_possible(self):
        policy = TacticalPolicy()
        observation = {"current_bid": "sol", "trick_cards": ((1, (0, 7)),),
                       "player": 0, "declarer": 0, "trump_suit": None,
                       "partner_player": None, "called_card": None, "hand": ((0, 3), (0, 10))}
        self.assertEqual(policy.choose_card(observation, ((0, 3), (0, 10))), (0, 3))

    def test_does_not_overtake_revealed_teammate(self):
        policy = TacticalPolicy()
        observation = {"current_bid": 8, "trick_cards": ((2, (0, 9)),),
                       "player": 0, "declarer": 0, "trump_suit": 1,
                       "partner_player": 2, "called_card": (2, 12), "hand": ((0, 3), (0, 12))}
        self.assertEqual(policy.choose_card(observation, ((0, 3), (0, 12))), (0, 3))
