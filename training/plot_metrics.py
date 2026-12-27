"""Plot training progress and the project's terminal reward curves."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from whist_ai.rewards import NUMERIC_CONTRACTS, NOLO_REWARDS, nolo_reward, numeric_reward


def read_metrics(path: Path) -> dict[str, list[float]]:
    with path.open(newline="", encoding="utf-8") as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    if not rows:
        raise ValueError(f"no training rows found in {path}")
    return {
        key: [float(row[key]) for row in rows]
        for key in ("episode", "reward", "loss", "positive", "nonnegative")
    }


def plot_progress(metrics_path: Path, output_path: Path, window: int) -> None:
    metrics = read_metrics(metrics_path)
    episodes = metrics["episode"]
    rewards = metrics["reward"]
    # Episode numbers restart when a resumed run writes to a new or shared CSV.
    # Recording order remains monotonic and is the honest x-axis for mixed runs.
    recorded_games = list(range(1, len(rewards) + 1))
    bins = list(range(0, len(rewards), window))
    mean_rewards = [sum(rewards[start : start + window]) / len(rewards[start : start + window]) for start in bins]
    positive_rates = [
        sum(metrics["positive"][start : start + window]) / len(metrics["positive"][start : start + window])
        for start in bins
    ]
    losses = [sum(metrics["loss"][start : start + window]) / len(metrics["loss"][start : start + window]) for start in bins]
    labels = [recorded_games[start] for start in bins]
    figure, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    axes[0].plot(labels, mean_rewards, color="#1769aa", marker="o", markersize=2, label="average reward")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylabel("game points")
    axes[0].set_title(f"Average reward per {window}-episode block")
    axes[0].legend()
    axes[1].plot(labels, positive_rates, color="#2e7d32", label="positive reward rate")
    axes[1].plot(labels, [1 - value for value in positive_rates], color="#c62828", label="negative reward rate")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("share of games")
    axes[1].set_title("Positive versus negative game outcomes")
    axes[1].legend()
    axes[2].plot(labels, losses, color="#6a1b9a", label="average training loss")
    axes[2].set_xlabel("games recorded")
    axes[2].set_ylabel("loss")
    axes[2].set_title("Training loss")
    axes[2].legend()
    figure.suptitle("Whist policy training dashboard")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_rewards(output_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    tricks = list(range(14))
    for bid in NUMERIC_CONTRACTS:
        axes[0].plot(tricks, [numeric_reward(bid, count) for count in tricks], label=f"bid {bid}")
    axes[0].set_title("Numeric contract reward")
    axes[0].set_xlabel("tricks taken")
    axes[0].set_ylabel("game points")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].legend(ncol=2, fontsize="small")
    for contract, (_, success, failure) in NOLO_REWARDS.items():
        values = [nolo_reward(contract, count) for count in tricks]
        axes[1].plot(tricks, values, label=contract)
        axes[1].axhline(success, linestyle="--", linewidth=0.7)
        axes[1].axhline(failure, linestyle=":", linewidth=0.7)
    axes[1].set_title("Nolo contract reward")
    axes[1].set_xlabel("tricks taken")
    axes[1].set_ylabel("game points")
    axes[1].legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_bidding(decisions_path: Path, output_path: Path, window: int) -> None:
    with decisions_path.open(newline="", encoding="utf-8") as decisions_file:
        rows = list(csv.DictReader(decisions_file))
    if not rows:
        raise ValueError(f"no bidding rows found in {decisions_path}")
    contract_order = ["paskrig", "sol", "ren sol", "bordlaegger"] + [str(value) for value in range(7, 14)]
    bid_order = [str(value) for value in range(7, 14)] + ["sol", "ren sol", "bordlaegger"]
    contract_counts = {player: Counter() for player in range(4)}
    bid_counts = {player: Counter() for player in range(4)}
    for row in rows:
        declarer = row["declarer"]
        if declarer != "":
            contract_counts[int(declarer)][row["contract"]] += 1
        for decision in json.loads(row["bid_history"]):
            if decision["action"] != "pass":
                bid_counts[int(decision["player"])][str(decision["action"])] += 1
    figure, axes = plt.subplots(2, 1, figsize=(12, 9))
    player_labels = ["P0 learned", "P1", "P2", "P3"]
    for axis, counts, labels, title in (
        (axes[0], contract_counts, contract_order, "Contracts won by each declarer"),
        (axes[1], bid_counts, bid_order, "Non-pass bids made by each player"),
    ):
        matrix = [[counts[player][label] for label in labels] for player in range(4)]
        totals = [sum(row) for row in matrix]
        percentages = [
            [100 * value / total if total else 0 for value in row]
            for row, total in zip(matrix, totals)
        ]
        image = axis.imshow(percentages, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
        axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        axis.set_yticks(range(4), [f"{label} (n={total})" for label, total in zip(player_labels, totals)])
        axis.set_title(title)
        axis.set_xlabel("contract" if axis is axes[0] else "bid")
        axis.set_ylabel("player")
        for player in range(4):
            for index, value in enumerate(percentages[player]):
                if value:
                    axis.text(index, player, f"{value:.0f}%", ha="center", va="center", fontsize=8)
        figure.colorbar(image, ax=axis, label="share of this player's actions (%)")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_cardplay(metrics_path: Path, output_path: Path, window: int) -> None:
    with metrics_path.open(newline="", encoding="utf-8") as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    if not rows:
        raise ValueError(f"no card-play rows found in {metrics_path}")
    rewards = [float(row["reward"]) for row in rows]
    success = [float(row["success"]) for row in rows]
    labels = [int(row["episode"]) for row in rows[::window]]
    starts = list(range(0, len(rows), window))
    mean_rewards = [sum(rewards[start : start + window]) / len(rewards[start : start + window]) for start in starts]
    success_rates = [sum(success[start : start + window]) / len(success[start : start + window]) for start in starts]
    contracts = Counter(row["contract"] for row in rows)
    roles = Counter(row["learner_role"] for row in rows)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(labels, mean_rewards, color="#1769aa")
    axes[0, 0].axhline(0, color="black", linewidth=0.8)
    axes[0, 0].set_title(f"Card-play reward per {window}-episode block")
    axes[0, 0].set_xlabel("episode")
    axes[0, 0].set_ylabel("game points")
    axes[0, 1].plot(labels, success_rates, color="#2e7d32")
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].set_title("Contract success rate")
    axes[0, 1].set_xlabel("episode")
    axes[0, 1].set_ylabel("share")
    axes[1, 0].bar(list(contracts), list(contracts.values()), color="#6a1b9a")
    axes[1, 0].set_title("Scenario coverage by contract")
    axes[1, 0].set_xlabel("contract")
    axes[1, 0].set_ylabel("episodes")
    axes[1, 0].tick_params(axis="x", rotation=35)
    axes[1, 1].bar(list(roles), list(roles.values()), color="#ef6c00")
    axes[1, 1].set_title("Learner role coverage")
    axes[1, 1].set_xlabel("role")
    axes[1, 1].set_ylabel("episodes")
    figure.suptitle("Card-play specialist dashboard")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_declarer_cardplay(metrics_path: Path, output_path: Path, window: int) -> None:
    with metrics_path.open(newline="", encoding="utf-8") as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    if not rows:
        raise ValueError(f"no declarer card-play rows found in {metrics_path}")
    rewards = [float(row["reward"]) for row in rows]
    success = [float(row["success"]) for row in rows]
    team_tricks = [float(row["team_tricks"]) for row in rows]
    labels = [int(row["episode"]) for row in rows[::window]]
    starts = list(range(0, len(rows), window))
    mean_rewards = [sum(rewards[start : start + window]) / len(rewards[start : start + window]) for start in starts]
    success_rates = [sum(success[start : start + window]) / len(success[start : start + window]) for start in starts]
    mean_team_tricks = [sum(team_tricks[start : start + window]) / len(team_tricks[start : start + window]) for start in starts]
    contracts = Counter(row["contract"] for row in rows)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for contract in sorted(contracts, key=int):
        selected = [row for row in rows if row["contract"] == contract]
        x_values = [int(selected[i]["episode"]) for i in range(0, len(selected), window)]
        for ax, field in ((axes[0, 0], "reward"), (axes[0, 1], "success")):
            means = [sum(float(row[field]) for row in selected[i:i + window]) / len(selected[i:i + window]) for i in range(0, len(selected), window)]
            ax.plot(x_values, means, label=f"{contract} (n={len(selected)})")
    axes[0, 0].legend()
    axes[0, 1].legend()
    axes[0, 0].axhline(0, color="black", linewidth=0.8)
    axes[0, 0].set_title(f"Declarer reward by contract ({window}-episode blocks)")
    axes[0, 0].set_xlabel("episode")
    axes[0, 0].set_ylabel("training reward")
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].set_title("Contract success rate")
    axes[0, 1].set_xlabel("episode")
    axes[0, 1].set_ylabel("share")
    axes[1, 0].plot(labels, mean_team_tricks, color="#ef6c00")
    axes[1, 0].set_title("Mean declarer-team tricks")
    axes[1, 0].set_xlabel("episode")
    axes[1, 0].set_ylabel("tricks")
    axes[1, 1].bar(list(contracts), list(contracts.values()), color="#6a1b9a")
    axes[1, 1].set_title("Curriculum coverage by contract")
    axes[1, 1].set_xlabel("contract")
    axes[1, 1].set_ylabel("episodes")
    axes[1, 1].tick_params(axis="x", rotation=35)
    figure.suptitle("Declarer card-play curriculum")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_general_cardplay(metrics_path: Path, output_path: Path) -> None:
    with metrics_path.open(newline="", encoding="utf-8") as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    if not rows:
        raise ValueError(f"no card-play rows found in {metrics_path}")
    groups = {}
    for row in rows:
        groups.setdefault((row["contract"], row["learner_role"]), []).append(row)
    labels = [f"{contract}\n{role}\nn={len(items)}" + ("*" if len(items) < 100 else "")
              for (contract, role), items in groups.items()]
    rewards = [sum(float(row["reward"]) for row in items) / len(items) for items in groups.values()]
    success = [sum(float(row["success"]) for row in items) / len(items) for items in groups.values()]
    has_team_tricks = any(row.get("own_team_tricks", "") != "" for row in rows)
    figure, axes = plt.subplots(4 if has_team_tricks else 2, 1,
                                figsize=(max(12, len(groups) * .55), 12 if has_team_tricks else 8), sharex=True)
    axes[0].bar(range(len(groups)), rewards)
    axes[0].axhline(0, color="black", linewidth=.8)
    axes[0].set_ylabel("Mean training reward")
    axes[1].bar(range(len(groups)), success)
    axes[1].set_ylabel("Success rate")
    axes[1].set_ylim(0, 1)
    if has_team_tricks:
        own_tricks = [(sum(float(row["own_team_tricks"]) for row in items) / len(items)
                       if items[0].get("own_team_tricks", "") != "" else float("nan")) for items in groups.values()]
        seven = [(sum(float(row["seven_trick_success"]) for row in items) / len(items)
                  if items[0].get("seven_trick_success", "") != "" else float("nan")) for items in groups.values()]
        axes[2].bar(range(len(groups)), own_tricks)
        axes[2].set_ylabel("Mean own team tricks")
        axes[2].set_ylim(0, 13)
        axes[3].bar(range(len(groups)), seven)
        axes[3].set_ylabel("Own team ≥7 tricks")
        axes[3].set_ylim(0, 1)
    axes[-1].set_xticks(range(len(groups)), labels, rotation=75, ha="right", fontsize=7)
    behavior = {"teacher": "teacher trajectories", "mixed": "mixed teacher/learner trajectories"}.get(
        rows[0].get("behavior_policy"), "learner trajectories")
    figure.suptitle(f"Card play by contract and role: {behavior} (* fewer than 100 examples)")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("graphs/training_metrics.csv"))
    parser.add_argument("--decisions", type=Path, default=Path("graphs/bidding_decisions.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("graphs"))
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--cardplay-metrics", type=Path)
    parser.add_argument("--declarer-cardplay-metrics", type=Path)
    parser.add_argument("--declarer-cardplay-output", type=Path, default=Path("graphs/declarer_cardplay_progress.png"))
    args = parser.parse_args()
    if args.window <= 0:
        raise ValueError("window must be positive")
    if args.cardplay_metrics is not None:
        plot_cardplay(args.cardplay_metrics, args.output_dir / "cardplay_progress.png", args.window)
        print(f"saved={args.output_dir / 'cardplay_progress.png'}")
        return
    if args.declarer_cardplay_metrics is not None:
        plot_declarer_cardplay(args.declarer_cardplay_metrics, args.declarer_cardplay_output, args.window)
        print(f"saved={args.declarer_cardplay_output}")
        return
    plot_progress(args.metrics, args.output_dir / "training_progress.png", args.window)
    plot_rewards(args.output_dir / "reward_structure.png")
    plot_bidding(args.decisions, args.output_dir / "bidding_progress.png", args.window)
    print(f"saved={args.output_dir / 'training_progress.png'}")
    print(f"saved={args.output_dir / 'reward_structure.png'}")
    print(f"saved={args.output_dir / 'bidding_progress.png'}")


if __name__ == "__main__":
    main()
