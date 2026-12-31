"""Compare declarer card play on paired, held-out fixed-contract scenarios."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import psutil

from training.holdout import check_holdout, deal_ranges
from training.scenarios import declarer_team_tricks, make_scenario
from whist_ai.model import LearnedPolicy, load_training_checkpoint
from whist_ai.policies import RulePolicy
from whist_ai.simulator import GameController
from whist_ai.resources import _gpu_status


def evaluate(episodes, seed, metrics_path, graph_path, checkpoint=None):
    torch.set_num_threads(1)
    if metrics_path.exists() or graph_path.exists():
        raise FileExistsError("evaluation output already exists; choose new paths")
    learned = None
    if checkpoint:
        network, data = load_training_checkpoint(checkpoint, device="cpu")
        if data.get("policy_role") != "declarer_card_play":
            raise ValueError("expected a declarer card-play checkpoint")
        check_holdout(seed, episodes, deal_ranges(data))
        network.eval()
        learned = LearnedPolicy(network, deterministic=True)
    labels = ["rule"] + (["model"] if learned else [])
    rows = []
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["policy", "seed", "contract", "declarer", "dealer", "trump", "partner_suit", "team_tricks", "training_reward", "success", "decisions"])
        writer.writeheader()
        for i in range(episodes):
            if i % 16 == 0:
                temperature, vram = _gpu_status()
                ram = psutil.virtual_memory().percent
                if ram >= 80 or temperature >= 80 or vram >= 90:
                    raise RuntimeError(f"Evaluation stopped at scenario {i}: RAM={ram:.1f}%, GPU={temperature:.1f}C, VRAM={vram:.1f}%")
            for label in labels:
                game, declarer = make_scenario(i, seed, (7, 8, 9))
                policies = [RulePolicy(("conservative", "balanced", "aggressive")[seat % 3]) for seat in range(4)]
                if label == "model":
                    policies[declarer] = learned
                controller = GameController(game, policies)
                with torch.no_grad():
                    settlement = controller.run()[declarer]
                if learned:
                    learned.clear_transitions()
                tricks = declarer_team_tricks(game)
                row = dict(policy=label, seed=seed+i, contract=game.current_bid,
                           declarer=declarer, dealer=game.dealer, trump=game.trump_suit,
                           partner_suit=game.partner_suit, team_tricks=tricks,
                           training_reward=settlement, success=int(tricks >= game.current_bid),
                           decisions=len(controller.decisions))
                writer.writerow(row)
                file.flush()
                rows.append(row)
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label in labels:
        for ax, metric in zip(axes, ("training_reward", "success")):
            means = []
            for contract in (7, 8, 9):
                values = [r[metric] for r in rows if r["policy"] == label and r["contract"] == contract]
                means.append(sum(values) / len(values) if values else float("nan"))
            ax.plot((7, 8, 9), means, marker="o", label=label)
    axes[0].set_ylabel("Mean declarer training reward")
    axes[1].set_ylabel("Contract success rate")
    for ax in axes:
        ax.set_xlabel("Contract")
        ax.set_xticks((7, 8, 9))
        ax.grid(True, alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(graph_path)
    plt.close(fig)
    for label in labels:
        for contract in (7, 8, 9):
            selected = [r for r in rows if r["policy"] == label and r["contract"] == contract]
            if selected:
                print(f"policy={label} contract={contract} n={len(selected)} reward={sum(r['training_reward'] for r in selected)/len(selected):.3f} success={sum(r['success'] for r in selected)/len(selected):.3f}")
    print(f"metrics={metrics_path} graph={graph_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    evaluate(args.episodes, args.seed, args.metrics, args.graph, args.checkpoint)


if __name__ == "__main__":
    main()
