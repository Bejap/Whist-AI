import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from experiments.train_opening_bid import observation_for_row, run
from whist_ai.model import encode_observation
from whist_ai.policies import TacticalPolicy
from whist_ai.simulator import GameController


class OpeningBidExperimentTests(unittest.TestCase):
    def test_opening_observation_does_not_depend_on_hidden_hands(self):
        row = {"deal_seed": "500", "actor": "1", "bid": "pass"}
        game, actor, obs = observation_for_row(row, 500)
        before = encode_observation(obs)
        other = [seat for seat in range(4) if seat != actor]
        game.hands[other[0]], game.hands[other[1]] = game.hands[other[1]], game.hands[other[0]]
        after = encode_observation(GameController(game, [TacticalPolicy()] * 4).observation(actor))
        self.assertTrue(np.array_equal(before, after))

    @patch("experiments.train_opening_bid._gpu_status", return_value=(40, 10))
    @patch("experiments.train_opening_bid.psutil.virtual_memory")
    def test_overlapping_train_and_test_deals_rejected(self, memory, gpu):
        memory.return_value.percent = 70
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "labels.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["deal_seed", "actor", "method", "bid"])
                writer.writeheader(); writer.writerow(dict(deal_seed=500, actor=1, method="rollout", bid="pass"))
            with self.assertRaisesRegex(ValueError, "overlap"):
                run(Path(root) / "unused.pt", path, path, Path(root) / "out", 500, 500, 1)
