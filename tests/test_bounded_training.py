import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from training.train_declarer_cardplay import train, resource_status, save_snapshot
from whist_ai.model import load_training_checkpoint, PolicyNetwork


def arguments(directory, **kwargs):
    values = dict(run_dir=Path(directory), resume=None, episodes=2, seed=150000,
                  contracts=(7, 8, 9), device="cpu", update_epochs=1,
                  memory_limit=80, gpu_temperature_limit=80, gpu_memory_limit=90,
                  max_seconds=60, checkpoint_seconds=0.001, graph_seconds=300,
                  graph_every=1000)
    values.update(kwargs)
    return argparse.Namespace(**values)


class BoundedTrainingTests(unittest.TestCase):
    @patch("training.train_declarer_cardplay.torch.cuda.get_rng_state_all")
    def test_cpu_snapshot_does_not_initialize_cuda(self, gpu_rng):
        with tempfile.TemporaryDirectory() as root:
            model = PolicyNetwork()
            save_snapshot(Path(root), model, torch.optim.Adam(model.parameters()), 0,
                          {"device": "cpu"}, "test")
            gpu_rng.assert_not_called()

    def test_failed_snapshot_is_not_published(self):
        with tempfile.TemporaryDirectory() as root:
            network = PolicyNetwork()
            optimizer = torch.optim.Adam(network.parameters())
            with patch("training.train_declarer_cardplay.torch.save", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    save_snapshot(Path(root), network, optimizer, 0, {}, "test", [])
            self.assertEqual(list(Path(root).iterdir()), [])

    @patch("training.train_declarer_cardplay._gpu_status", return_value=(40, 10))
    def test_resource_limit_is_detected(self, gpu):
        with patch("training.train_declarer_cardplay.psutil.virtual_memory") as memory:
            memory.return_value.percent = 81
            self.assertEqual(resource_status(80, 80, 90)[3], "RAM limit")
            memory.return_value.percent = 70
            gpu.return_value = (81, 10)
            self.assertEqual(resource_status(80, 80, 90)[3], "GPU temperature limit")
            gpu.return_value = (40, 91)
            self.assertEqual(resource_status(80, 80, 90)[3], "GPU memory limit")

    @patch("training.train_declarer_cardplay.resource_status", return_value=(70, 40, 10, None))
    def test_snapshots_and_resume_preserve_episode_and_optimizer(self, resource):
        with tempfile.TemporaryDirectory() as root:
            first = Path(root) / "first"
            train(arguments(first))
            snapshots = sorted((first / "checkpoints").glob("*.pt"))
            self.assertGreaterEqual(len(snapshots), 3)
            final = next(p for p in snapshots if "final_" in p.name)
            _, data = load_training_checkpoint(final)
            self.assertEqual(data["episode"], 2)
            self.assertTrue(data["optimizer"]["state"])
            self.assertTrue(torch.is_tensor(data["torch_rng"]))
            second = Path(root) / "second"
            train(arguments(second, resume=final, episodes=1))
            resumed = next((second / "checkpoints").glob("*final_*.pt"))
            self.assertEqual(load_training_checkpoint(resumed)[1]["episode"], 3)

    @patch("training.train_declarer_cardplay.resource_status", return_value=(81, 40, 10, "RAM limit"))
    def test_resource_pause_respects_deadline_and_saves(self, resource):
        with tempfile.TemporaryDirectory() as root:
            # Measure simulated pause time, not Git startup or disk latency.
            with patch("training.train_declarer_cardplay.time") as clock:
                clock.monotonic.return_value = 0.0
                def advance(seconds):
                    clock.monotonic.return_value += seconds
                clock.sleep.side_effect = advance
                train(arguments(root, max_seconds=3, resource_poll_seconds=1, checkpoint_seconds=2))
                self.assertEqual(clock.monotonic.return_value, 3)
            self.assertTrue(list((Path(root) / "checkpoints").glob("*paused*.pt")))
            self.assertTrue(list((Path(root) / "checkpoints").glob("*periodic_pause*.pt")))
            final = next((Path(root) / "checkpoints").glob("*final_deadline*.pt"))
            self.assertEqual(load_training_checkpoint(final)[1]["episode"], 0)

    @patch("training.train_declarer_cardplay.resource_status", side_effect=[(81, 40, 10, "RAM limit"), (78, 40, 10, None), (70, 40, 10, None)])
    def test_pause_resumes_only_after_hysteresis(self, resource):
        with tempfile.TemporaryDirectory() as root:
            train(arguments(root, episodes=1, resource_poll_seconds=0.001))
            self.assertEqual(resource.call_count, 3)
            final = next((Path(root) / "checkpoints").glob("*final_complete*.pt"))
            self.assertEqual(load_training_checkpoint(final)[1]["episode"], 1)

    @patch("training.train_declarer_cardplay.resource_status", return_value=(70, 40, 10, None))
    def test_deadline_and_stop_file_save_without_playing(self, resource):
        with tempfile.TemporaryDirectory() as root:
            deadline = Path(root) / "deadline"
            train(arguments(deadline, max_seconds=0.000000001))
            self.assertTrue(list((deadline / "checkpoints").glob("*final_deadline*.pt")))
            stopped = Path(root) / "stopped"
            stopped.mkdir()
            (stopped / "STOP").touch()
            train(arguments(stopped))
            self.assertTrue(list((stopped / "checkpoints").glob("*final_requested*.pt")))
