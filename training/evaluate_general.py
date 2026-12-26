"""Paired held-out card-play comparison by contract and role."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
import torch

from training.general_scenarios import make_general_scenario, scenario_outcome
from whist_ai.model import OBSERVATION_VERSION, RULES_VERSION, LearnedPolicy, load_training_checkpoint
from whist_ai.policies import RulePolicy, TacticalPolicy
from whist_ai.resources import _gpu_status
from whist_ai.simulator import GameController


def evaluate(checkpoint, episodes, seed, metrics_path, graph_path, baseline="rule", challenger="checkpoint", table_opponents="rule"):
    torch.set_num_threads(1)
    summary_path = metrics_path.with_name(metrics_path.stem + "_summary.csv")
    if metrics_path.exists() or graph_path.exists() or summary_path.exists():
        raise FileExistsError("evaluation paths already exist")
    if baseline not in ("rule", "tactical") or challenger not in ("checkpoint", "tactical") or table_opponents not in ("rule", "tactical"):
        raise ValueError("unknown baseline or challenger")
    if challenger == "checkpoint":
        if checkpoint is None:
            raise ValueError("checkpoint is required for a learned challenger")
        network, checkpoint_data = load_training_checkpoint(checkpoint, device="cpu")
        if checkpoint_data.get("policy_role") not in ("declarer_card_play", "general_card_play"):
            raise ValueError("expected a card-play checkpoint")
        network.eval()
        learned = LearnedPolicy(network, deterministic=True)
    else:
        if checkpoint is not None or baseline != "rule":
            raise ValueError("tactical challenger requires the rule baseline and no checkpoint")
        learned = None
    fields = ["scenario_index", "deal_seed", "contract", "role", "learner_seat", "declarer", "policy", "policy_name", "table_opponents", "reward", "success", "team_tricks", "decisions", "rules_version", "observation_version"]
    groups = defaultdict(list)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index in range(episodes):
            if index % 16 == 0:
                temperature, vram = _gpu_status()
                ram = psutil.virtual_memory().percent
                if ram >= 80 or temperature >= 80 or vram >= 90:
                    raise RuntimeError(f"resource limit at scenario {index}: RAM={ram:.1f}%, GPU={temperature:.1f}C, VRAM={vram:.1f}%")
            for label in ("rule", "model"):
                game, learner, role, deal_seed = make_general_scenario(index, seed)
                policies = [TacticalPolicy() if table_opponents == "tactical" else
                            RulePolicy(("conservative", "balanced", "aggressive")[seat % 3])
                            for seat in range(4)]
                if label == "model":
                    policies[learner] = learned if learned else TacticalPolicy()
                else:
                    policies[learner] = TacticalPolicy() if baseline == "tactical" else RulePolicy(("conservative", "balanced", "aggressive")[learner % 3])
                controller = GameController(game, policies)
                with torch.no_grad():
                    reward = controller.run()[learner]
                if learned:
                    learned.clear_transitions()
                success, tricks = scenario_outcome(game, learner, role)
                row = dict(scenario_index=index, deal_seed=deal_seed, contract=game.current_bid,
                           role=role, learner_seat=learner, declarer=game.declarer, policy=label,
                           policy_name=(baseline if label == "rule" else challenger), table_opponents=table_opponents,
                           reward=reward, success=success, team_tricks=tricks, decisions=len(controller.decisions),
                           rules_version=RULES_VERSION, observation_version=OBSERVATION_VERSION)
                writer.writerow(row)
                file.flush()
                groups[(str(game.current_bid), role, label)].append(row)
    keys = list(dict.fromkeys((contract, role) for contract, role, _ in groups))
    with summary_path.open("x", newline="", encoding="utf-8") as file:
        summary = csv.DictWriter(file, fieldnames=["contract", "role", "policy", "n", "mean_reward", "success_rate", "low_sample"])
        summary.writeheader()
        for c, r in keys:
            for label in ("rule", "model"):
                items = groups[(c, r, label)]
                summary.writerow(dict(contract=c, role=r, policy=label, n=len(items),
                                      mean_reward=sum(x["reward"] for x in items) / len(items),
                                      success_rate=sum(x["success"] for x in items) / len(items),
                                      low_sample=int(len(items) < 100)))
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(max(12, len(keys) * .55), 8), sharex=True)
    for label, offset in (("rule", -.2), ("model", .2)):
        for ax, metric in zip(axes, ("reward", "success")):
            values = [sum(row[metric] for row in groups[(c, r, label)]) / len(groups[(c, r, label)]) for c, r in keys]
            display = baseline if label == "rule" else challenger
            ax.bar([i + offset for i in range(len(keys))], values, width=.4, label=display)
    labels = [f"{c}\n{r}\nn={len(groups[(c,r,'model')])}" + ("*" if len(groups[(c,r,'model')]) < 100 else "") for c, r in keys]
    axes[0].set_ylabel("Mean training reward")
    axes[1].set_ylabel("Learner success rate")
    axes[1].set_ylim(0, 1)
    axes[1].set_xticks(range(len(keys)), labels, rotation=75, ha="right", fontsize=7)
    axes[0].legend()
    fig.suptitle("Paired fixed-deal evaluation (* fewer than 100 examples)")
    fig.tight_layout()
    fig.savefig(graph_path, dpi=120)
    plt.close(fig)
    for c, r in keys:
        pieces = []
        for label in ("rule", "model"):
            items = groups[(c, r, label)]
            pieces.append(f"{label}: reward={sum(x['reward'] for x in items)/len(items):+.2f}, success={sum(x['success'] for x in items)/len(items):.1%}")
        print(f"contract={c} role={r} n={len(groups[(c,r,'model')])} {'; '.join(pieces)}", flush=True)
    print(f"metrics={metrics_path} summary={summary_path} graph={graph_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--baseline", choices=("rule", "tactical"), default="rule")
    parser.add_argument("--challenger", choices=("checkpoint", "tactical"), default="checkpoint")
    parser.add_argument("--table-opponents", choices=("rule", "tactical"), default="rule")
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    evaluate(args.checkpoint, args.episodes, args.seed, args.metrics, args.graph, args.baseline, args.challenger, args.table_opponents)


if __name__ == "__main__":
    main()
