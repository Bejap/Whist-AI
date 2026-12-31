import unittest

from whist_ai.engine import WhistGame
from whist_ai.policies import RandomPolicy, RulePolicy
from whist_ai.simulator import GameController


class SimulatorTests(unittest.TestCase):
    def test_bordlaegger_reveal_is_between_first_and_second_decision(self):
        for dealer in range(4):
            game = WhistGame(seed=4, dealer=dealer)
            game.start_fixed_contract("bordlaegger", declarer=0)
            controller = GameController(game, [RulePolicy()] * 4)
            for seat in range(4):
                obs = controller.observation(seat)
                self.assertIsNone(obs["bordlaegger_hand"])
                self.assertEqual(obs["hand"], tuple(game.hands[seat]))
            controller.step()
            self.assertEqual(len(game.trick_cards), 1)
            while True:
                for seat in range(4):
                    self.assertEqual(controller.observation(seat)["bordlaegger_hand"],
                                     tuple(game.hands[0]))
                if game.phase == "complete":
                    break
                controller.step()

    def test_rule_policy_can_raise_and_styles_are_validated(self):
        observation = {
            "hand": tuple((0, rank) for rank in range(13)),
            "current_bid": 7,
        }
        legal_bids = ("pass", 8, "sol", 9, 10, "ren sol", 11, 12, "bordlaegger", 13)
        self.assertGreater(RulePolicy("aggressive").choose_bid(observation, legal_bids), 7)
        with self.assertRaises(ValueError):
            RulePolicy("reckless")

    def test_controller_runs_a_complete_game(self):
        policies = [RulePolicy() for _ in range(4)]
        controller = GameController(WhistGame(seed=8), policies)
        rewards = controller.run()
        self.assertEqual(len(rewards), 4)
        self.assertEqual(controller.game.phase, "complete")
        self.assertLessEqual(len(controller.decisions), 300)

    def test_random_controller_runs_reproducibly(self):
        def run(seed):
            policies = [RandomPolicy(seed + player) for player in range(4)]
            controller = GameController(WhistGame(seed=seed), policies)
            return controller.run(), controller.decisions

        first_rewards, first_decisions = run(12)
        second_rewards, second_decisions = run(12)
        self.assertEqual(first_rewards, second_rewards)
        self.assertEqual(first_decisions, second_decisions)

    def test_observation_does_not_reveal_partner(self):
        policies = [RulePolicy() for _ in range(4)]
        controller = GameController(WhistGame(seed=2), policies)
        observation = controller.observation(0)
        self.assertIsNone(observation["partner_player"])
        self.assertFalse(observation["partner_revealed"])

    def test_partner_is_hidden_after_declaration_until_called_card_is_played(self):
        controller = GameController(WhistGame(seed=31), [RulePolicy()] * 4)
        while controller.game.phase != "choose_partner":
            controller.step()
        controller.step()
        game = controller.game
        self.assertIsNotNone(game.partner_player)
        while game.partner_card not in controller.observation(0)["played_cards"]:
            for player in range(4):
                observation = controller.observation(player)
                self.assertFalse(observation["partner_revealed"])
                self.assertIsNone(observation["partner_player"])
                self.assertIsNotNone(observation["partner_suit"])
            controller.step()
        for player in range(4):
            observation = controller.observation(player)
            self.assertTrue(observation["partner_revealed"])
            self.assertEqual(observation["partner_player"], game.partner_player)
        while game.phase != "complete" and game.trick_cards:
            controller.step()
        observation = controller.observation(0)
        self.assertTrue(observation["partner_revealed"])
        self.assertEqual(observation["partner_player"], game.partner_player)

    def test_observation_keeps_completed_tricks_public(self):
        controller = GameController(WhistGame(seed=32), [RulePolicy()] * 4)
        while not controller.game.trick_history:
            controller.step()
        observation = controller.observation(controller.game.current_player)
        played_cards = [card for trick in controller.game.trick_history for _, card in trick]
        self.assertEqual(len(played_cards), 4)
        self.assertTrue(all(card in observation["played_cards"] for card in played_cards))

    def test_called_king_follows_same_reveal_rule(self):
        game = WhistGame(seed=19)
        for suit in range(4):
            ace = (suit, 12)
            owner = next(seat for seat, hand in enumerate(game.hands) if ace in hand)
            if owner != 0:
                replacement = next(card for card in game.hands[0] if card[1] != 12)
                game.hands[0].remove(replacement)
                game.hands[owner].remove(ace)
                game.hands[0].append(ace)
                game.hands[owner].append(replacement)
        game.start_fixed_contract(7, declarer=0, partner_suit=1)
        self.assertEqual(game.partner_card, (1, 11))
        controller = GameController(game, [RulePolicy()] * 4)
        self.assertFalse(controller.observation(0)["partner_revealed"])
        while game.partner_card not in controller.observation(0)["played_cards"]:
            controller.step()
        self.assertTrue(controller.observation(0)["partner_revealed"])
        self.assertEqual(controller.observation(0)["partner_player"], game.partner_player)

    def test_observation_records_who_played_each_card_and_renonce(self):
        controller = GameController(WhistGame(seed=33), [RulePolicy()] * 4)
        while not controller.game.trick_history:
            controller.step()
        observation = controller.observation(controller.game.current_player)
        expected_cards = [item for trick in controller.game.trick_history for item in trick]
        expected_voids = [
            (player, trick[0][1][0])
            for trick in controller.game.trick_history
            for player, card in trick
            if card[0] != trick[0][1][0]
        ]
        self.assertEqual(observation["played_cards_by_player"], tuple(expected_cards))
        self.assertEqual(observation["void_suits"], tuple(expected_voids))


if __name__ == "__main__":
    unittest.main()
