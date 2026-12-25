import unittest

from training.scenarios import declarer_team_tricks, make_scenario


class ScenarioTests(unittest.TestCase):
    def test_scenario_grid_covers_independent_factors(self):
        scenarios = [make_scenario(i, 1000, (7, 8, 9)) for i in range(576)]
        combinations = {(g.current_bid, d, g.dealer, g.trump_suit, g.partner_suit)
                        for g, d in scenarios}
        self.assertEqual(len(combinations), 576)
        self.assertEqual(make_scenario(5, 1000, (7, 8, 9))[0].hands,
                         make_scenario(5, 1000, (7, 8, 9))[0].hands)

    def test_solo_declarer_tricks_are_not_counted_twice(self):
        game, declarer = make_scenario(0, 1000, (7,))
        game.partner_player = declarer
        game.tricks_won[declarer] = 4
        self.assertEqual(declarer_team_tricks(game), 4)


if __name__ == "__main__":
    unittest.main()
