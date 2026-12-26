"""Audit the existing hand score against saved paired rules-v3 outcomes.

This is observational only: it neither trains a model nor changes the sampler.
Only deals marked declarer are used; outcomes are fixed-declaration card play,
not evidence that a bidding policy would choose the contract.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from training.general_scenarios import make_general_scenario, suitability


def pair_auc(rows):
    wins = [score for score, outcome in rows if outcome == 1]
    losses = [score for score, outcome in rows if outcome == 0]
    if not wins or not losses:
        return None
    return sum((win > loss) + 0.5 * (win == loss) for win in wins for loss in losses) / (len(wins) * len(losses))


def audit(source, destination, seed):
    groups = defaultdict(list)
    with source.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["role"] != "declarer":
                continue
            game, seat, role, deal_seed = make_general_scenario(int(row["scenario_index"]), seed)
            if (str(deal_seed) != row["deal_seed"] or str(game.current_bid) != row["contract"]
                    or role != row["role"] or str(seat) != row["learner_seat"]):
                raise ValueError("source scenario does not match reconstructed deal")
            score = suitability(game.hands[game.declarer], game.current_bid)
            groups[(row["contract"], row["policy"])].append((score, int(row["success"])))
    if not groups:
        raise ValueError("no declarer rows")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("contract", "policy", "n", "successes", "pair_auc", "low_sample"))
        for (contract, policy), rows in groups.items():
            auc = pair_auc(rows)
            successes = sum(outcome for _, outcome in rows)
            low_sample = len(rows) < 100 or min(successes, len(rows) - successes) < 20
            writer.writerow((contract, policy, len(rows), successes,
                             "" if auc is None else round(auc, 5), int(low_sample)))
            print(f"contract={contract} policy={policy} n={len(rows)} auc={auc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    audit(args.source, args.output, args.seed)


if __name__ == "__main__":
    main()
