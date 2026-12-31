"""One local Whist training slot per OS user, independent of the run directory."""

import errno
import os
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import psutil


MODULES = frozenset({
    "training.finetune_bidder", "training.train_batched", "training.train",
    "training.train_bidder", "training.train_cardplay", "training.train_declarer_cardplay",
})


def existing_training():
    """Best-effort detection of already-running Python CLI trainers."""
    current = psutil.Process()
    ignore = {current.pid, *(process.pid for process in current.parents())}
    for process in psutil.process_iter(["name"]):
        executable = (process.info["name"] or "").lower()
        if process.pid in ignore or not executable.startswith(("python", "pypy", "py.exe")):
            continue
        try:
            args = process.cmdline()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        for index, value in enumerate(args[1:], 1):
            if value == "-m" and index + 1 < len(args) and args[index + 1] in MODULES:
                return process.pid, args[index + 1]
            script = Path(value)
            if script.parent.name == "training" and f"training.{script.stem}" in MODULES and script.suffix == ".py":
                return process.pid, f"training.{script.stem}"
    return None


@contextmanager
def training_slot(path):
    """The OS releases the lock on close or process death; never unlink it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                raise
            raise RuntimeError("Whist-AI training slot is occupied. Stop the other run first.") from exc
        yield


def exclusive_training(train):
    @wraps(train)
    def run(*args, **kwargs):
        local = os.environ.get("LOCALAPPDATA") if os.name == "nt" else None
        path = (Path(local) if local else Path.home() / ".local" / "state") / "Whist-AI" / "training.lock"
        with training_slot(path):
            other = existing_training()
            if other:
                pid, module = other
                raise RuntimeError(f"Existing Whist-AI training: {module} (PID {pid}). Stop it first.")
            return train(*args, **kwargs)

    return run
