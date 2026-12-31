"""Run the bounded CPU suite from the repository root: python -m tests.run_cpu."""

import os
import unittest

import psutil


def main():
    for process in psutil.process_iter(["cmdline"]):
        args = process.info["cmdline"] or []
        if any(arg.startswith(("training.train", "training.finetune_bidder")) for arg in args):
            raise SystemExit("Training detected; do not run the full suite alongside it.")
    # An empty mask does not reliably disable CUDA on Windows.
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import torch

    if torch.cuda.is_available() or torch.cuda.device_count():
        raise SystemExit("CUDA is still visible; aborting CPU tests.")
    torch.set_num_threads(1)
    unittest.main(module=None, argv=["unittest", "discover", "-s", "tests"])


if __name__ == "__main__":
    main()
