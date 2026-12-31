"""Paired held-out bidder evaluation and diagnostic pass counterfactuals."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
import torch

from training.bidder_game import play_bidder_game
from training.holdout import check_holdout, deal_ranges
from whist_ai.model import LearnedPolicy, load_training_checkpoint
from whist_ai.policies import TacticalPolicy
from whist_ai.resources import _gpu_status


class FirstDecisionProbe:
    """Record first legal alternatives; optionally force the lowest numeric bid.

    This is an analysis intervention, not action repair or a deployed policy.
    Subsequent decisions and declaration remain the deterministic bidder's own.
    """
    def __init__(self, policy, force_bid=False):
        self.policy = policy
        self.force_bid = force_bid
        self.first_action = None
        self.alternative = None

    def choose_bid(self, observation, legal):
        chosen = self.policy.choose_bid(observation, legal)
        if self.first_action is None:
            self.first_action = chosen
            numeric = [bid for bid in legal if isinstance(bid, int)]
            self.alternative = min(numeric) if numeric else None
            if self.force_bid:
                if chosen != "pass" or self.alternative is None:
                    raise ValueError("counterfactual requires a pass and legal numeric bid")
                return self.alternative
        return chosen

    def choose_trump(self, observation, legal):
        return self.policy.choose_trump(observation, legal)

    def choose_partner(self, observation, legal):
        return self.policy.choose_partner(observation, legal)


def strength(hcp):
    return "0-9" if hcp < 10 else "10-14" if hcp < 15 else "15-19" if hcp < 20 else "20+"


def evaluate(bidder_checkpoint, card_checkpoint, output_dir, seed, episodes, solo_multiplier=1.0):
    if episodes <= 0 or seed < 0:
        raise ValueError("episodes must be positive and seed non-negative")
    torch.set_num_threads(1)
    bidder_network, data = load_training_checkpoint(bidder_checkpoint, device="cpu")
    config = data.get("config", {})
    if (data.get("policy_role") != "bidder_numeric_experiment" or
            config.get("reward_version") != "pairwise_illustrative_v1" or
            config.get("solo_multiplier") != solo_multiplier):
        raise ValueError("incompatible bidding model or utility")
    train_first = int(config["seed"])
    train_last = train_first + int(data.get("episode", 0)) - 1
    if seed <= train_last and seed + episodes - 1 >= train_first:
        raise ValueError("evaluation deals overlap bidder training deals")
    source = Path(card_checkpoint).resolve(strict=True)
    if hashlib.sha256(source.read_bytes()).hexdigest() != config.get("card_sha256"):
        raise ValueError("evaluation must use the same frozen card-play checkpoint")
    card_network, card_data = load_training_checkpoint(source, device="cpu")
    check_holdout(seed, episodes, deal_ranges(card_data))
    card_network.requires_grad_(False)
    bidder = LearnedPolicy(bidder_network.eval(), deterministic=True)
    card = LearnedPolicy(card_network.eval(), deterministic=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "manifest.json").write_text(json.dumps({
        "seed": seed, "episodes": episodes, "bidder_checkpoint": str(Path(bidder_checkpoint).resolve()),
        "bidder_sha256": hashlib.sha256(Path(bidder_checkpoint).read_bytes()).hexdigest(),
        "card_checkpoint": str(source), "card_sha256": config["card_sha256"],
        "training_config": config, "counterfactual": "lowest legal numeric bid at first learner pass",
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2), encoding="utf-8")
    fields = ["method", "episode", "deal_seed", "dealer", "actor", "hand_hcp", "hand_aces", "hand_longest",
              "bids", "first_bid", "contract", "declarer", "actor_role", "trump", "called_card", "solo",
              "declarer_team_tricks", "contract_success", "paskrig_actor_success", "raw_reward", "utility",
              "card_model_seats", "model_numeric_play_used", "model_card_decisions"]
    cf_fields = ["deal_seed", "actor", "hand_hcp", "alternative", "pass_utility", "bid_utility", "difference",
                 "pass_role", "bid_role", "bid_contract", "bid_success", "bid_solo"]
    groups = {"tactical": [], "bidder": []}
    counterfactuals = []
    with (output_dir / "metrics.csv").open("x", newline="", encoding="utf-8") as file, \
            (output_dir / "pass_counterfactuals.csv").open("x", newline="", encoding="utf-8") as cf_file:
        writer = csv.DictWriter(file, fieldnames=fields)
        cf_writer = csv.DictWriter(cf_file, fieldnames=cf_fields)
        writer.writeheader(); cf_writer.writeheader(); file.flush(); cf_file.flush()
        for episode in range(episodes):
            if episode % 16 == 0:
                temperature, vram = _gpu_status()
                ram = psutil.virtual_memory().percent
                if ram >= 80 or temperature >= 80 or vram >= 90:
                    raise RuntimeError(f"resource limit after {episode} deals: RAM={ram:.1f}%, GPU={temperature:.1f}C, VRAM={vram:.1f}%")
            probe = FirstDecisionProbe(bidder)
            for name, policy in (("tactical", TacticalPolicy()), ("bidder", probe)):
                try:
                    row = play_bidder_game(policy, card, seed, episode, "numeric", solo_multiplier)
                finally:
                    bidder.clear_transitions()
                row["method"] = name
                writer.writerow(row); file.flush()
                groups[name].append(row)
            if probe.first_action == "pass" and probe.alternative is not None:
                forced = FirstDecisionProbe(bidder, force_bid=True)
                try:
                    alternate = play_bidder_game(forced, card, seed, episode, "numeric", solo_multiplier)
                finally:
                    bidder.clear_transitions()
                if forced.alternative != probe.alternative:
                    raise RuntimeError("counterfactual did not reproduce first decision")
                cf = dict(deal_seed=row["deal_seed"], actor=row["actor"], hand_hcp=row["hand_hcp"],
                          alternative=probe.alternative, pass_utility=row["utility"], bid_utility=alternate["utility"],
                          difference=alternate["utility"] - row["utility"], pass_role=row["actor_role"],
                          bid_role=alternate["actor_role"], bid_contract=alternate["contract"],
                          bid_success=alternate["contract_success"], bid_solo=alternate["solo"])
                cf_writer.writerow(cf); cf_file.flush(); counterfactuals.append(cf)
    with (output_dir / "summary.csv").open("x", newline="", encoding="utf-8") as file:
        columns = ["method", "group", "n", "mean_utility", "mean_raw_reward", "pass_rate", "actor_declarer_rate",
                   "contract_success_rate_as_declarer", "declarer_success_n", "success_low_sample",
                   "numeric_success_rate", "numeric_success_n", "numeric_success_low_sample", "low_sample"]
        writer = csv.DictWriter(file, fieldnames=columns); writer.writeheader()
        for method, rows in groups.items():
            subsets = [("all", rows)]
            subsets += [("hcp:" + s, [r for r in rows if strength(r["hand_hcp"]) == s]) for s in ("0-9", "10-14", "15-19", "20+")]
            subsets += [("first:" + str(a), [r for r in rows if str(r["first_bid"]) == str(a)]) for a in ("pass", *range(7, 14))]
            subsets += [("declarer_contract:" + str(b), [r for r in rows if r["actor_role"] == "declarer" and r["contract"] == b]) for b in range(7, 14)]
            subsets += [("role:" + role, [r for r in rows if r["actor_role"] == role]) for role in ("declarer", "partner", "defender", "individual")]
            subsets += [("declarer_solo:" + str(s), [r for r in rows if r["actor_role"] == "declarer" and r["solo"] == s]) for s in (0, 1)]
            subsets += [("numeric_solo:" + str(s), [r for r in rows if isinstance(r["contract"], int) and r["solo"] == s]) for s in (0, 1)]
            for name, subset in subsets:
                n = len(subset)
                declarers = [r for r in subset if r["actor_role"] == "declarer"]
                numeric = [r for r in subset if isinstance(r["contract"], int)]
                writer.writerow(dict(method=method, group=name, n=n,
                    mean_utility=sum(r["utility"] for r in subset) / n if n else "",
                    mean_raw_reward=sum(r["raw_reward"] for r in subset) / n if n else "",
                    pass_rate=sum(r["first_bid"] == "pass" for r in subset) / n if n else "",
                    actor_declarer_rate=len(declarers) / n if n else "",
                    contract_success_rate_as_declarer=sum(r["contract_success"] for r in declarers) / len(declarers) if declarers else "",
                    declarer_success_n=len(declarers), success_low_sample=int(len(declarers) < 100),
                    numeric_success_rate=sum(r["contract_success"] for r in numeric) / len(numeric) if numeric else "",
                    numeric_success_n=len(numeric), numeric_success_low_sample=int(len(numeric) < 100), low_sample=int(n < 100)))
    with (output_dir / "pass_summary.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["group", "n", "mean_bid_minus_pass", "bid_better_fraction", "low_sample"])
        writer.writeheader()
        for label in ("all", "0-9", "10-14", "15-19", "20+"):
            subset = [r for r in counterfactuals if label == "all" or strength(r["hand_hcp"]) == label]
            n = len(subset)
            writer.writerow(dict(group=label, n=n, mean_bid_minus_pass=sum(r["difference"] for r in subset) / n if n else "",
                                 bid_better_fraction=sum(r["difference"] > 0 for r in subset) / n if n else "", low_sample=int(n < 100)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = ["tactical", "bidder"]
    axes[0].bar(labels, [sum(r["utility"] for r in groups[x]) / len(groups[x]) for x in labels])
    axes[0].axhline(0, color="black", linewidth=.8)
    axes[0].set_ylabel("Gennemsnitlig forsøgsreward")
    axes[1].bar(labels, [sum(r["first_bid"] == "pass" for r in groups[x]) / len(groups[x]) for x in labels])
    axes[1].set_ylim(0, 1); axes[1].set_ylabel("Andel pas i første melding")
    fig.suptitle(f"Parret meldetest — {episodes} givninger (* n<100 i CSV)")
    fig.tight_layout(); fig.savefig(output_dir / "comparison.png", dpi=120); plt.close(fig)
    print(f"evaluated={episodes} metrics={output_dir / 'metrics.csv'} summary={output_dir / 'summary.csv'}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bidder-checkpoint", type=Path, required=True)
    p.add_argument("--card-checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--solo-multiplier", type=float, default=1.0)
    a = p.parse_args()
    evaluate(a.bidder_checkpoint, a.card_checkpoint, a.out, a.seed, a.episodes, a.solo_multiplier)


if __name__ == "__main__":
    main()
