"""Paired held-out bidding league evaluation, with fixed opponent panels."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

import torch

from training.bidder_candidates import ConservativeNumericTactical
from training.bidder_investigation import resource_check
from training.finetune_bidder import (FIELDS, bidder_source, code_hash, frozen_card_player,
                                      game_episode, set_background_priority, sha)
from whist_ai.model import LearnedPolicy


def mean(values):
    return statistics.mean(values) if values else None


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def deal_ranges(data):
    config = data.get("config", {})
    if config.get("seed") is not None:
        yield config["seed"], data["episode"]
    migrations = [data.get("migration"), config.get("init_migration"), config.get("card_migration")]
    migrations.extend(source.get("migration") for source in config.get("opponent_sources", {}).values())
    for source in migrations:
        if source and source.get("source_seed") is not None and source.get("source_deals"):
            yield source["source_seed"], source["source_deals"]


def load_bidder(path):
    path = path.resolve(strict=True)
    network, data = bidder_source(path)
    return LearnedPolicy(network.eval().requires_grad_(False), deterministic=True), {
        "path": str(path), "sha256": sha(path), "episode": data["episode"],
        "migration": data.get("migration"), "deal_ranges": list(deal_ranges(data)),
    }


def summarize(group, opponent, bidder):
    result = []
    for label, rows in [("all", group)] + [
        (f"role:{role}", [r for r in group if r["actor_role"] == role])
        for role in ("individual", "declarer", "partner", "defender")
    ] + [
        (f"contract:{bid}", [r for r in group if r["actor_role"] == "declarer" and r["contract"] == bid])
        for bid in range(7, 14)
    ] + [
        (f"solo:{solo}", [r for r in group if r["actor_role"] == "declarer" and r["solo"] == solo])
        for solo in (0, 1)
    ]:
        first = Counter(str(r["first_bid"]) for r in rows)
        bids = Counter(bid for r in rows for bid in r["bids"].split("|"))
        successes = [r["success"] for r in rows if r["actor_role"] == "declarer"]
        result.append(dict(
            bidder=bidder, opponent=opponent, group=label, n=len(rows), low_sample=int(len(rows) < 100),
            mean_reward=mean([r["standard_reward"] for r in rows]),
            reward_x05=mean([r["standard_reward"] * (0.5 if r["contract"] == "paskrig" else 1) for r in rows]),
            reward_x2=mean([r["standard_reward"] * (2 if r["contract"] == "paskrig" else 1) for r in rows]),
            mean_p_pass=mean([r["p_pass"] for r in rows if r["p_pass"] is not None]),
            declarer_n=len(successes), wins=sum(successes), success_rate=mean(successes),
            model_cards=sum(r["card_actual"] == "numeric_model" for r in rows),
            **{f"first_{a}": first[a] for a in ("pass", *map(str, range(7, 14)))},
            **{f"bid_{a}": bids[a] for a in ("pass", *map(str, range(7, 14)))},
        ))
    return result


def plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in summary if r["group"] == "all"]
    fig, axes = plt.subplots(2, 1, figsize=(max(9, len(rows)), 6), sharex=True)
    axes[0].bar(range(len(rows)), [r["mean_reward"] for r in rows])
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Mean experimental reward")
    axes[1].bar(range(len(rows)), [r["first_pass"] / r["n"] for r in rows])
    axes[1].set_ylabel("First decision: pass")
    axes[1].set_ylim(0, 1)
    axes[1].set_xticks(range(len(rows)), [f'{r["bidder"]}\nvs {r["opponent"]}' for r in rows])
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=120)
    plt.close(fig)


def evaluate(card_path, bidders, opponents, out, seed, episodes, paskrig_scale=1.0):
    if not bidders or not opponents or not 1 <= episodes <= 10000 or seed < 0:
        raise ValueError("need bidder and opponent checkpoints and a bounded held-out deal range")
    if paskrig_scale not in (0.5, 1.0, 2.0):
        raise ValueError("invalid Paskrig scale")
    set_background_priority()
    resource_check()
    torch.set_num_threads(1)
    card_path = card_path.resolve(strict=True)
    card, card_data = frozen_card_player(card_path)
    tactical = ConservativeNumericTactical()
    candidates = {"tactical": (tactical, {})}
    panels = {"tactical": (tactical, {})}
    for prefix, paths, destination in (("bidder", bidders, candidates), ("history", opponents, panels)):
        for i, path in enumerate(paths, 1):
            destination[f"{prefix}{i}"] = load_bidder(path)
    ranges = [(1450000000, 600), *deal_ranges(card_data)]
    for _, source in [*candidates.values(), *panels.values()]:
        ranges.extend(source.get("deal_ranges", []))
    if any(seed < first + count and first < seed + episodes for first, count in ranges):
        raise ValueError("held-out evaluation overlaps a known training deal range")
    out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_text(json.dumps(dict(seed=seed, episodes=episodes,
        candidates={k: v[1] for k, v in candidates.items()}, panels={k: v[1] for k, v in panels.items()},
        card=str(card_path), card_sha256=sha(card_path), card_migration=card_data.get("migration"),
        code_sha256=code_hash(), paskrig_scale=paskrig_scale,
        card_routing="shared per-deal assignment; only focal declarer can use model",
        declaration="PartnerAwareTactical"), indent=2), encoding="utf-8")
    summary, paired = [], []
    eval_fields = [field for field in FIELDS if field not in ("loss", "ram_percent", "gpu_c", "vram_percent", "seconds")]
    with (out / "metrics.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["bidder", "opponent", *eval_fields])
        writer.writeheader()
        file.flush()
        for opponent, (policy, _) in panels.items():
            lineup = [(opponent, policy)] * 3
            tactical_rewards = []
            for name, (bidder, _) in candidates.items():
                group = []
                for i in range(episodes):
                    if i % 16 == 0:
                        resource_check()
                    row = game_episode(bidder, card, seed, i, paskrig_scale, lineup)
                    if isinstance(bidder, LearnedPolicy):
                        bidder.clear_transitions()
                    writer.writerow(dict(bidder=name, opponent=opponent, **row))
                    file.flush()
                    group.append(row)
                summary.extend(summarize(group, opponent, name))
                rewards = [r["standard_reward"] for r in group]
                if name == "tactical":
                    tactical_rewards = rewards
                    continue
                differences = [a - b for a, b in zip(rewards, tactical_rewards, strict=True)]
                delta = mean(differences)
                half_width = 1.96 * statistics.stdev(differences) / episodes**0.5 if episodes > 1 else None
                paired.append(dict(bidder=name, opponent=opponent, reference="tactical", n=episodes,
                                   difference=delta, ci95_low=None if half_width is None else delta - half_width,
                                   ci95_high=None if half_width is None else delta + half_width))
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired.csv", paired)
    plot(summary, out / "graphs" / "comparison.png")
    print(f"evaluated={episodes} paired deals; metrics={out / 'metrics.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card-checkpoint", type=Path, required=True)
    parser.add_argument("--bidder", type=Path, action="append", required=True)
    parser.add_argument("--opponent", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    args = parser.parse_args()
    evaluate(args.card_checkpoint, args.bidder, args.opponent, args.out, args.seed, args.episodes)


if __name__ == "__main__":
    main()
