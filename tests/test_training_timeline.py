import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt

from training.plot_training_timeline import MetricsReader, Timeline, plot_timeline, read_snapshot


def row(episode, role, contract, tricks, success):
    return dict(episode=episode, learner_role=role, contract=contract,
                own_team_tricks=tricks, success=success, reward=float(tricks) - 6.5)


class TrainingTimelineTests(unittest.TestCase):
    def test_windows_roles_and_defender_contract_success(self):
        data = Timeline(window=4)
        for item in [row(1, "declarer", 9, 8, 0), row(2, "defender", 9, 5, 1),
                     row(3, "defender", 9, 6, 0), row(5, "declarer", 9, 10, 1)]:
            data.add(item)
        self.assertEqual(data.role_points("declarer"), [(0, 1, 8.0, 1), (1, 5, 10.0, 1)])
        self.assertEqual(data.role_points("defender"), [(0, 3, 5.5, 2)])
        self.assertEqual(data.contract_points("defender", "9"), [(0, 3, 50.0, 2)])

    def test_snapshot_ignores_only_incomplete_trailing_line(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "metrics.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row(1, "declarer", 7, 8, 1)))
                writer.writeheader()
                writer.writerow(row(1, "declarer", 7, 8, 1))
                stream.write("2,defender")
            data = read_snapshot(path, window=4)
            self.assertEqual(data.latest, 1)
            self.assertEqual(data.role_points("declarer"), [(0, 1, 8.0, 1)])
            reader = MetricsReader(path, window=4)
            self.assertEqual(reader.read().latest, 1)
            self.assertEqual(reader.read().role_points("declarer"), [(0, 1, 8.0, 1)])
            with path.open("a", encoding="utf-8", newline="") as stream:
                stream.write(",7,5,1,-1.5\n")
            self.assertEqual(reader.read().latest, 2)
            self.assertEqual(reader.data.role_points("defender"), [(0, 2, 5.0, 1)])
            paths = plot_timeline(data, Path(root) / "graphs")
            self.assertTrue(all(path.stat().st_size > 0 for path in paths))

    def test_rejects_mixed_objectives(self):
        data = Timeline()
        data.add(row(1, "declarer", 7, 8, 1))
        with self.assertRaises(ValueError):
            data.add(dict(episode=2, learner_role="declarer", contract="sol", success=1, reward=2))

    def test_partial_contract_markers_keep_distinct_legend_colors(self):
        data = Timeline(window=100)
        for episode, contract in enumerate(range(7, 14), 1):
            data.add(row(episode, "declarer", contract, 8, 1))
        figures = []
        with patch("training.plot_training_timeline._atomic_figure", side_effect=lambda fig, _: figures.append(fig)):
            plot_timeline(data, Path("unused"))
        try:
            lines = [line for line in figures[1].axes[0].lines if not line.get_label().startswith("_")]
            self.assertEqual(len(lines), 7)
            self.assertEqual(len({line.get_color() for line in lines}), 7)
        finally:
            for figure in figures:
                plt.close(figure)

    def test_nolo_legend_includes_paskrig_in_individual_panel(self):
        data = Timeline(window=100)
        data.add(dict(episode=1, learner_role="declarer", contract="sol", success=1, reward=2))
        data.add(dict(episode=2, learner_role="individual", contract="paskrig", success=1, reward=1))
        figures = []
        with patch("training.plot_training_timeline._atomic_figure", side_effect=lambda fig, _: figures.append(fig)):
            plot_timeline(data, Path("unused"))
        try:
            legend = figures[1].axes[0].get_legend()
            self.assertEqual({text.get_text() for text in legend.get_texts()}, {"Sol", "Paskrig"})
            self.assertEqual(data.contract_points("individual", "paskrig"), [(0, 2, 100.0, 1)])
        finally:
            for figure in figures:
                plt.close(figure)


if __name__ == "__main__":
    unittest.main()
