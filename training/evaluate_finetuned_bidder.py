"""Paired held-out evaluation of imitation and its reward-trained copies."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from training.bidder_candidates import ConservativeNumericTactical, PartnerAwareTactical
from training.bidder_game import uses_model
from training.bidder_investigation import ACTION_NAMES, hcp, make_game, play, resource_check
from training.finetune_bidder import ROLE, initial_model, set_background_priority, sha
from whist_ai.model import LearnedPolicy, load_training_checkpoint


def mean(values):
    return statistics.mean(values) if values else ""


def interval(values):
    if len(values) < 2:
        return "", ""
    v = statistics.mean(values); radius = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return v - radius, v + radius


def plot(rows, path):
    methods = list(dict.fromkeys(r["method"] for r in rows))
    if not methods:
        return
    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(methods)*1.3), 4.5))
    for ax, field, ylabel in ((axes[0], "utility", "Forsøgsreward (standard)"), (axes[1], "p_pass", "P(pas)")):
        vals = []
        for method in methods:
            data = [float(r[field]) for r in rows if r["method"] == method and r[field] != ""]
            vals.append(statistics.mean(data) if data else math.nan)
        axes[0 if field == "utility" else 1].bar(methods, vals)
        if field == "p_pass":
            for index, value in enumerate(vals):
                if math.isnan(value):
                    ax.text(index, .03, "ikke relevant", ha="center", va="bottom", rotation=90, fontsize=8)
        ax.tick_params(axis="x", labelrotation=35); ax.set_ylabel(ylabel)
    axes[0].axhline(0, color="black", linewidth=.8); axes[1].set_ylim(0, 1)
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=120); plt.close(fig)


def summarize(rows, out):
    methods = list(dict.fromkeys(r["method"] for r in rows))
    groups = []
    for method in methods:
        group = [r for r in rows if r["method"] == method]
        subsets = [("all", group)]
        subsets += [("seed:" + s, [r for r in group if str(r["seed"]) == s]) for s in sorted({str(r["seed"]) for r in group})]
        subsets += [("hcp:" + name, [r for r in group if lo <= int(r["hcp"]) < hi])
                    for name, lo, hi in (("0-9", 0, 10), ("10-14", 10, 15), ("15-19", 15, 20), ("20+", 20, 100))]
        subsets += [("first:" + str(a), [r for r in group if str(r["first"]) == str(a)]) for a in ACTION_NAMES]
        subsets += [("declarer:" + str(a), [r for r in group if r["actor_role"] == "declarer" and str(r["contract"]) == str(a)]) for a in range(7, 14)]
        subsets += [("declarer_solo:" + str(s), [r for r in group if r["actor_role"] == "declarer" and r["solo"] == s]) for s in (0, 1)]
        subsets += [("role:" + s, [r for r in group if r["actor_role"] == s]) for s in ("individual", "declarer", "partner", "defender")]
        for label, subset in subsets:
            declarers = [r for r in subset if r["actor_role"] == "declarer"]
            pp = [r["p_pass"] for r in subset if r["p_pass"] != ""]
            groups.append(dict(method=method, group=label, n=len(subset),
                               reward=mean([r["utility"] for r in subset]),
                               reward_paskrig_x05=mean([r["utility_x05"] for r in subset]),
                               reward_paskrig_x2=mean([r["utility_x2"] for r in subset]),
                               pass_rate=mean([int(r["first"] == "pass") for r in subset]),
                               p_pass=mean(pp), declarer_n=len(declarers),
                               declarer_success=mean([r["success"] for r in declarers]),
                               declarer_success_low_sample=int(len(declarers) < 100), low_sample=int(len(subset) < 100)))
    with (out / "summary.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(groups[0])); writer.writeheader(); writer.writerows(groups)
    refs = {r["seed_episode"]: r for r in rows if r["method"] == "imitation"}
    paired = []
    for method in methods:
        if method == "imitation":
            continue
        subset = [r for r in rows if r["method"] == method]
        for metric in ("utility", "utility_x05", "utility_x2"):
            differences = [r[metric] - refs[r["seed_episode"]][metric] for r in subset]
            low, high = interval(differences)
            paired.append(dict(method=method, reference="imitation", metric=metric, n=len(differences),
                               difference=mean(differences), ci95_low=low, ci95_high=high, low_sample=int(len(differences) < 100)))
    with (out / "paired.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(paired[0])); writer.writeheader(); writer.writerows(paired)
    plot(rows, out / "graphs" / "comparison.png")


def evaluate(init_path, card_path, checkpoints, out, seeds, episodes):
    if (not checkpoints or episodes <= 0 or not seeds or any(s < 0 for s in seeds) or
            any(abs(a-b) < episodes for i, a in enumerate(seeds) for b in seeds[i+1:])):
        raise ValueError("need checkpoints, positive episodes and non-overlapping non-negative seed ranges")
    if any(s <= 1450000599 and s + episodes - 1 >= 1450000000 for s in seeds):
        raise ValueError("evaluation overlaps imitation teacher data")
    set_background_priority(); resource_check(); torch.set_num_threads(1)
    init_path, card_path = Path(init_path).resolve(strict=True), Path(card_path).resolve(strict=True)
    init_hash, card_hash = sha(init_path), sha(card_path)
    init = initial_model(init_path).eval().requires_grad_(False)
    card_net, card_data = load_training_checkpoint(card_path, device="cpu")
    if card_data.get("policy_role") != "general_card_play" or card_data.get("config", {}).get("scenario_group") != "numeric":
        raise ValueError("incompatible card player")
    card = LearnedPolicy(card_net.eval().requires_grad_(False), deterministic=True)
    methods = [("imitation", LearnedPolicy(init, deterministic=True), "learned"),
               ("tactical", ConservativeNumericTactical(), "tactical")]
    manifest_ckpts = []
    for index, path in enumerate(checkpoints):
        network, data = load_training_checkpoint(path, device="cpu")
        config = data.get("config", {})
        if data.get("policy_role") != ROLE or config.get("init_sha256") != init_hash or config.get("card_sha256") != card_hash:
            raise ValueError("incompatible fine-tuned checkpoint")
        first, last = config["seed"], config["seed"] + data["episode"] - 1
        if any(s <= last and s + episodes - 1 >= first for s in seeds):
            raise ValueError("evaluation overlaps a training deal range")
        name = f"scale{config['paskrig_scale']:g}_seed{config['seed']}_{index}"
        methods.append((name, LearnedPolicy(network.eval().requires_grad_(False), deterministic=True), "learned"))
        manifest_ckpts.append(dict(name=name, path=str(Path(path).resolve()), sha256=sha(path),
                                   episode=data["episode"], config=config))
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_text(json.dumps({"seeds": seeds, "episodes_per_seed": episodes,
        "init": str(init_path), "init_sha256": init_hash, "card": str(card_path), "card_sha256": card_hash,
        "checkpoints": manifest_ckpts, "bid": "method-specific", "trump": "PartnerAwareTactical",
        "partner": "PartnerAwareTactical", "opponents": "PartnerAwareTactical auction, TacticalPolicy cards"}, indent=2), encoding="utf-8")
    fields = ["method", "seed", "episode", "seed_episode", "deal_seed", "dealer", "actor", "hcp", "first", "legal",
              *["p_" + str(a) for a in ACTION_NAMES], "contract", "actor_role", "success", "solo",
              "utility", "utility_x05", "utility_x2", "card_assigned", "card_actual", "model_card_decisions",
              "bid_policy", "trump_policy", "partner_policy"]
    rows = []
    with (out / "metrics.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader(); file.flush()
        for seed in seeds:
            for episode in range(episodes):
                if episode % 16 == 0:
                    resource_check()
                actor = (seed + episode) % 4
                assigned = uses_model(seed, episode)
                original = make_game(seed, episode)
                points = hcp(original.hands[actor])
                for name, policy, source in methods:
                    result = play(make_game(seed, episode), actor, assigned, card, policy, PartnerAwareTactical())
                    value = result["utility"]
                    paskrig = result["contract"] == "paskrig"
                    row = dict(method=name, seed=seed, episode=episode+1, seed_episode=f"{seed}:{episode+1}",
                               deal_seed=seed+episode, dealer=original.dealer, actor=actor, hcp=points,
                               first=result["first"], legal="|".join(map(str, result["legal"])),
                               contract=result["contract"], actor_role=result["actor_role"], success=result["success"],
                               solo=result["solo"], utility=value, utility_x05=value*(0.5 if paskrig else 1),
                               utility_x2=value*(2 if paskrig else 1),
                               card_assigned="numeric_model" if assigned else "tactical",
                               card_actual="numeric_model" if result["model_used"] else "tactical",
                               model_card_decisions=result["model_decisions"], bid_policy=source,
                               trump_policy="partner_aware_tactical", partner_policy="partner_aware_tactical")
                    probabilities = result["probabilities"] or {}
                    row.update({"p_" + str(a): probabilities.get(str(a), "") for a in ACTION_NAMES})
                    writer.writerow(row); file.flush(); rows.append(row)
    summarize(rows, out)
    print(f"evaluated={len(seeds)*episodes} deals; metrics={out / 'metrics.csv'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-from", type=Path, required=True)
    p.add_argument("--card-checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--episodes", type=int, required=True)
    a = p.parse_args()
    evaluate(a.init_from, a.card_checkpoint, a.checkpoint, a.out, a.seeds, a.episodes)


if __name__ == "__main__":
    main()
