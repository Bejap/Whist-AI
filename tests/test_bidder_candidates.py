import unittest
import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from training.bidder_candidates import ConservativeNumericTactical, PartnerAwareTactical
from training.bidder_investigation import Probe, conditional, imitate
from whist_ai.engine import WhistGame
from whist_ai.model import LearnedPolicy, PolicyNetwork
from whist_ai.policies import TacticalPolicy
from whist_ai.simulator import GameController


class CandidateTests(unittest.TestCase):
    def test_prefers_unheld_ace_without_altering_legality(self):
        hand = ((0, 12), (0, 11), (0, 10), (1, 12), (1, 11), (2, 11))
        obs = {"hand": hand, "trump_suit": 0}
        action = PartnerAwareTactical().choose_partner(obs, (1, 2, 3))
        self.assertIn(action, (2, 3))
        self.assertNotIn((action, 12), hand)

    def test_four_aces_choose_unheld_king_or_forced_own(self):
        hand = tuple((s, 12) for s in range(4)) + ((1, 11),)
        obs = {"hand": hand, "trump_suit": 0}
        self.assertIn(PartnerAwareTactical().choose_partner(obs, (1, 2, 3)), (2, 3))
        obs["hand"] += ((2, 11), (3, 11))
        self.assertIn(PartnerAwareTactical().choose_partner(obs, (1, 2, 3)), (1, 2, 3))

    def test_deliberate_solo_remains_available(self):
        hand = tuple((0, r) for r in (12, 11, 10, 9, 8, 7)) + ((1, 12), (1, 11), (2, 12), (2, 11), (3, 11), (3, 10), (3, 9))
        obs = {"hand": hand, "trump_suit": 0}
        action = PartnerAwareTactical().choose_partner(obs, (1, 2, 3))
        self.assertIn((action, 12), hand)
        self.assertNotIn((3, 12), hand)

    def test_conservative_bid_obeys_mask_and_can_pass(self):
        p = ConservativeNumericTactical()
        weak = {"hand": tuple((s, r) for s, r in [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)])}
        self.assertEqual(p.choose_bid(weak, ("pass", 7, 8)), "pass")
        self.assertIn(p.choose_bid(weak, ("pass", 10, 11)), ("pass", 10, 11))

    def test_probability_probe_masks_illegal_and_respects_observation(self):
        torch.manual_seed(1)
        game = WhistGame(seed=25)
        actor = game.current_player
        controller = GameController(game, [TacticalPolicy() for _ in range(4)])
        legal = ("pass", 9, 10)
        model = LearnedPolicy(PolicyNetwork().eval(), deterministic=True)
        probe = Probe(model, PartnerAwareTactical())
        selected = probe.choose_bid(controller.observation(actor), legal)
        self.assertIn(selected, legal)
        self.assertAlmostEqual(sum(probe.probabilities.values()), 1, places=6)
        self.assertEqual(probe.probabilities["7"], 0)
        hidden = [s for s in range(4) if s != actor]
        game.hands[hidden[0]], game.hands[hidden[1]] = game.hands[hidden[1]], game.hands[hidden[0]]
        other = Probe(model, PartnerAwareTactical())
        other.choose_bid(controller.observation(actor), legal)
        self.assertEqual(probe.probabilities, other.probabilities)

    @patch("training.bidder_investigation.resource_check", return_value=(60, 40, 10))
    def test_imitation_copies_pilot_and_conditional_records_usage(self, resource):
        torch.set_num_threads(1)
        torch.manual_seed(9)
        original = PolicyNetwork().eval().requires_grad_(False)
        before = {name: value.clone() for name, value in original.state_dict().items()}
        card = LearnedPolicy(PolicyNetwork().eval().requires_grad_(False), deterministic=True)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            candidate = imitate(original, path, seed=1400, hands=5, epochs=1)
            self.assertTrue((path / "candidate_imitation.pt").exists())
            self.assertTrue((path / "graphs" / "imitation.png").exists())
            for name, value in original.state_dict().items():
                self.assertTrue(torch.equal(before[name], value), name)
            self.assertIsNot(candidate, original)
            pilot = LearnedPolicy(original, deterministic=True)
            conditional(path, seed=1800, count=2, draws=2, pilot=pilot, card=card)
            with (path / "conditional.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertGreaterEqual(float(row["pilot_p_pass"]), 0)
                self.assertLessEqual(float(row["pilot_p_pass"]), 1)
                self.assertIn(row["model_used_pass"], ("0", "1"))
                self.assertIn(row["model_used_bid"], ("0", "1"))


if __name__ == "__main__":
    unittest.main()
