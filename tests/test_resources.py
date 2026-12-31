import subprocess
import unittest
from unittest.mock import patch

from whist_ai.resources import GPUStatusUnavailable, _gpu_status


class GPUStatusTests(unittest.TestCase):
    @patch("whist_ai.resources.subprocess.run")
    def test_reads_hottest_gpu_and_highest_memory_fraction(self, run):
        def result(command, *, stdout, **kwargs):
            stdout.write(b"42, 600, 1000\n59, 200, 2000\n")
            return subprocess.CompletedProcess(command, 0)

        run.side_effect = result
        self.assertEqual(_gpu_status(), (59, 60))
        self.assertEqual(run.call_args.kwargs["timeout"], 5)

    @patch("whist_ai.resources.subprocess.run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 5))
    def test_timeout_does_not_report_gpu_as_safe(self, run):
        with self.assertRaisesRegex(GPUStatusUnavailable, "timed out"):
            _gpu_status()
