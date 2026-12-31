import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import psutil

from training.run_guard import exclusive_training, training_slot


class TrainingGuardTests(unittest.TestCase):
    def test_process_exit_releases_lock_without_deleting_file(self):
        script = """
import sys
import time
import os
from pathlib import Path
from training.run_guard import training_slot
with training_slot(Path(sys.argv[1])):
    Path(sys.argv[2]).write_text(str(os.getpid()))
    time.sleep(20)
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock, ready = root / "training.lock", root / "ready"
            child = subprocess.Popen([sys.executable, "-B", "-c", script, str(lock), str(ready)])
            holder = None
            try:
                deadline = time.monotonic() + 10
                while child.poll() is None and time.monotonic() < deadline:
                    if ready.exists() and (pid := ready.read_text()).isdigit():
                        holder = psutil.Process(int(pid))
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(holder)
                with self.assertRaisesRegex(RuntimeError, "occupied"), training_slot(lock):
                    self.fail("A concurrent process got the lock")
            finally:
                # Windows' venv executable forwards to a different process.
                if holder is not None and holder.pid != child.pid:
                    holder.kill()
                    holder.wait(timeout=10)
                elif child.poll() is None:
                    child.kill()
                child.wait(timeout=10)
            self.assertTrue(lock.exists())
            with training_slot(lock):
                pass

    def test_exception_releases_lock_and_legacy_process_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "training.lock"
            with self.assertRaisesRegex(ValueError, "trainer failed"), training_slot(lock):
                raise ValueError("trainer failed")
            with training_slot(lock):
                pass
        with patch("training.run_guard.existing_training", return_value=(123, "training.train")):
            @exclusive_training
            def train():
                self.fail("Legacy trainer was ignored")

            with self.assertRaisesRegex(RuntimeError, "PID 123"):
                train()
