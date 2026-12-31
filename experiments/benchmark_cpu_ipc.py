"""Bounded simulation-only IPC experiment; not a training implementation."""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import psutil
from training.general_scenarios import SCENARIOS, make_general_scenario
from whist_ai.policies import TacticalPolicy
from whist_ai.resources import _gpu_status
from whist_ai.simulator import GameController


def advance(item):
    controller, learner, index = item
    while controller.game.phase != "complete" and controller.game.current_player != learner:
        controller.step()
    return controller, learner, index


def benchmark(workers, count, width, seed):
    scenarios = tuple(s for s in SCENARIOS if isinstance(s[0], int))
    outcome = []
    start = time.perf_counter()
    last_check = 0
    peak_ram = peak_temp = peak_vram = 0
    with ProcessPoolExecutor(max_workers=workers) if workers else _Serial() as pool:
        for offset in range(0, count, width):
            items = []
            for index in range(offset, min(offset + width, count)):
                game, learner, _, _ = make_general_scenario(index, seed, "uniform", scenarios)
                items.append((GameController(game, [TacticalPolicy() for _ in range(4)]), learner, index))
            while items:
                if time.monotonic() - last_check >= 1:
                    ram = psutil.virtual_memory().percent
                    temp, vram = _gpu_status()
                    peak_ram, peak_temp, peak_vram = max(peak_ram, ram), max(peak_temp, temp), max(peak_vram, vram)
                    if ram >= 80 or temp >= 80 or vram >= 90:
                        raise RuntimeError(f"resource limit: RAM {ram}, GPU {temp}, VRAM {vram}")
                    last_check = time.monotonic()
                advanced = list(pool.map(advance, items, chunksize=4))
                items = []
                for controller, learner, index in advanced:
                    game = controller.game
                    if game.phase == "complete":
                        outcome.append((index, tuple(game.tricks_won)))
                    else:
                        # Same deterministic legal action in both implementations.
                        game.play_card(learner, game.legal_cards(learner)[0])
                        items.append((controller, learner, index))
    return time.perf_counter() - start, outcome, peak_ram, peak_temp, peak_vram


class _Serial:
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def map(self, fn, items, chunksize=1): return map(fn, items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=512)
    args = parser.parse_args()
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("width", "seed", "workers", "seconds", "games_per_second", "peak_ram_pct", "peak_gpu_c", "peak_vram_pct"))
        for width in (16, 128):
            for seed in (350001, 350002):
                expected = None
                for workers in (0, 2):
                    seconds, outcomes, ram, temp, vram = benchmark(workers, args.count, width, seed)
                    # Completion order can differ; compare outcomes by deal index.
                    if expected is not None and sorted(outcomes) != expected:
                        raise AssertionError("serial and process results differ")
                    expected = sorted(outcomes)
                    writer.writerow((width, seed, workers, seconds, args.count / seconds, ram, temp, vram))
                    file.flush()
                    print(f"width={width} seed={seed} workers={workers} seconds={seconds:.3f}", flush=True)


if __name__ == "__main__":
    main()
