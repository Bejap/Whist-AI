"""Compare current value-head ranking with hand-index ranking on saved deals.

This is an experimental audit, not a bidding policy or probability estimate.
Only the declarer's legal observation is used to calculate the value.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import psutil
import torch
from experiments.audit_hand_index import pair_auc
from training.general_scenarios import make_general_scenario, suitability
from whist_ai.model import encode_observation, load_training_checkpoint
from whist_ai.policies import RulePolicy
from whist_ai.resources import _gpu_status
from whist_ai.simulator import GameController


def audit(source, destination, seed, checkpoint):
    torch.set_num_threads(1)
    network, _ = load_training_checkpoint(checkpoint, device="cpu")
    network.eval()
    groups = defaultdict(list)
    with source.open(newline="", encoding="utf-8") as file:
        for i, row in enumerate(csv.DictReader(file)):
            if row["role"] != "declarer" or row["policy"] != "model":
                continue
            if i % 56 == 0:
                temperature, vram = _gpu_status()
                if psutil.virtual_memory().percent >= 80 or temperature >= 80 or vram >= 90:
                    raise RuntimeError("resource guard stopped the audit")
            game, seat, role, deal_seed = make_general_scenario(int(row["scenario_index"]), seed)
            if str(deal_seed) != row["deal_seed"] or str(game.current_bid) != row["contract"] or str(seat) != row["learner_seat"]:
                raise ValueError("source scenario mismatch")
            obs = GameController(game, [RulePolicy()] * 4).observation(seat)
            with torch.no_grad():
                _, value = network(torch.from_numpy(encode_observation(obs)), "play")
            groups[row["contract"]].append((suitability(obs["hand"], game.current_bid), float(value), int(row["success"])))
    if not groups:
        raise ValueError("no matching declarer observations")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("contract", "n", "successes", "heuristic_auc", "value_auc", "low_sample"))
        for contract, rows in groups.items():
            h = pair_auc([(a, outcome) for a, _, outcome in rows])
            v = pair_auc([(b, outcome) for _, b, outcome in rows])
            successes = sum(outcome for _, _, outcome in rows)
            low_sample = len(rows) < 100 or min(successes, len(rows) - successes) < 20
            writer.writerow((contract, len(rows), successes, h, v, int(low_sample)))
            print(f"contract={contract} n={len(rows)} heuristic_auc={h} value_auc={v}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    audit(args.source, args.output, args.seed, args.checkpoint)


if __name__ == "__main__":
    main()
