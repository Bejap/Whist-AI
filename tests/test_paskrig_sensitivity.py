import csv
import tempfile
import unittest
from pathlib import Path

from training.paskrig_sensitivity import run


class PaskrigSensitivityTests(unittest.TestCase):
    def test_only_paskrig_is_rescaled_on_identical_games(self):
        rows = [
            dict(method="imitation", seed=1, episode=1, deal_seed=1, actor=0, hcp=12,
                 contract="paskrig", actor_role="individual", first="pass", utility=-4),
            dict(method="tactical_old", seed=1, episode=1, deal_seed=1, actor=0, hcp=12,
                 contract="7", actor_role="declarer", first="7", utility=4),
        ]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); path = root / "input.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            run(path, root / "out")
            with (root / "out" / "metrics.csv").open(newline="", encoding="utf-8") as file:
                result = list(csv.DictReader(file))
            self.assertEqual([float(r["scaled_reward"]) for r in result if r["method"] == "imitation"], [-2, -4, -8])
            self.assertEqual([float(r["scaled_reward"]) for r in result if r["method"] == "tactical_old"], [4, 4, 4])
            self.assertTrue((root / "out" / "graphs" / "paskrig.svg").exists())
            with self.assertRaises(FileExistsError):
                run(path, root / "out")


if __name__ == "__main__":
    unittest.main()
