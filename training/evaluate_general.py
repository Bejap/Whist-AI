"""Paired held-out card-play comparison by contract and role."""
import argparse
import csv
import hashlib
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
import torch

from training.holdout import check_holdout, deal_ranges
from training.general_scenarios import SEEDS_PER_SCENARIO, make_general_scenario, numeric_team_objective, scenario_outcome, scenarios_for
from whist_ai.model import OBSERVATION_VERSION, RULES_VERSION, LearnedPolicy, load_training_checkpoint
from whist_ai.policies import ContractFamilyRouter, NoloDeclarerRouter, RulePolicy, TacticalPolicy
from whist_ai.resources import _gpu_status
from whist_ai.simulator import GameController


def check_resources():
    temperature, vram = _gpu_status()
    ram = psutil.virtual_memory().percent
    if ram >= 80 or temperature >= 80 or vram >= 90:
        raise RuntimeError(f"resource limit: RAM={ram:.1f}%, GPU={temperature:.1f}C, VRAM={vram:.1f}%")


def evaluate(checkpoint, episodes, seed, metrics_path, graph_path, baseline="rule", challenger="checkpoint", table_opponents="rule", nolo_specialist=None, nolo_family_specialist=None, *, scenario_group="all"):
    torch.set_num_threads(1)
    summary_path = metrics_path.with_name(metrics_path.stem + "_summary.csv")
    paired_path = metrics_path.with_name(metrics_path.stem + "_paired.csv")
    outputs = (metrics_path, graph_path, summary_path, paired_path)
    if len({path.resolve() for path in outputs}) != len(outputs) or any(path.exists() for path in outputs):
        raise FileExistsError("evaluation paths already exist")
    scenarios = scenarios_for(scenario_group)
    if baseline not in ("rule", "tactical") or challenger not in ("checkpoint", "tactical") or table_opponents not in ("rule", "tactical"):
        raise ValueError("unknown baseline or challenger")
    ranges = []
    checkpoint_hash = special_hash = ""
    check_resources()
    if challenger == "checkpoint":
        if checkpoint is None:
            raise ValueError("checkpoint is required for a learned challenger")
        network, checkpoint_data = load_training_checkpoint(checkpoint, device="cpu")
        if checkpoint_data.get("policy_role") not in ("declarer_card_play", "general_card_play"):
            raise ValueError("expected a card-play checkpoint")
        trained_group = checkpoint_data.get("config", {}).get("scenario_group", "all")
        if scenario_group != "all" and trained_group not in ("all", scenario_group):
            raise ValueError("requested scenario group does not match the checkpoint's training family")
        ranges.extend(deal_ranges(checkpoint_data))
        checkpoint_hash = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        network.eval()
        learned = LearnedPolicy(network, deterministic=True)
        if nolo_specialist is not None and nolo_family_specialist is not None:
            raise ValueError("choose only one nolo specialist")
        special_path = nolo_specialist or nolo_family_specialist
        if special_path is not None:
            special_network, special_data = load_training_checkpoint(special_path, device="cpu")
            expected_group = "nolo-declarer" if nolo_specialist else "nolo"
            if special_data.get("policy_role") != "general_card_play" or special_data.get("config", {}).get("scenario_group") != expected_group:
                raise ValueError(f"expected a {expected_group} specialist checkpoint")
            ranges.extend(deal_ranges(special_data))
            special_hash = hashlib.sha256(Path(special_path).read_bytes()).hexdigest()
            special_network.eval()
            router = NoloDeclarerRouter if nolo_specialist else ContractFamilyRouter
            learned = router(learned, LearnedPolicy(special_network, deterministic=True))
    else:
        if checkpoint is not None or baseline != "rule" or nolo_specialist is not None or nolo_family_specialist is not None:
            raise ValueError("tactical challenger requires the rule baseline and no checkpoint")
        learned = None
    check_holdout(seed, episodes, ranges, stride=SEEDS_PER_SCENARIO)
    fields = ["checkpoint_sha256", "specialist_sha256", "bordlaegger_reveal", "scenario_group", "scenario_index", "deal_seed", "contract", "role", "learner_seat", "declarer", "policy", "policy_name", "table_opponents", "nolo_specialist", "reward", "success", "contract_success", "team_tricks", "own_team_tricks", "seven_trick_success", "team_tricks_reward", "decisions", "rules_version", "observation_version"]
    groups = defaultdict(list)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index in range(episodes):
            if index % 16 == 0:
                check_resources()
            for label in ("rule", "model"):
                game, learner, role, deal_seed = make_general_scenario(index, seed, scenarios=scenarios)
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
                trick_reward, seven_success, own_tricks = (numeric_team_objective(game, learner, role)
                                                          if isinstance(game.current_bid, int) else (None, None, None))
                row = dict(checkpoint_sha256=checkpoint_hash if label == "model" else "",
                           specialist_sha256=special_hash if label == "model" else "",
                           bordlaegger_reveal="after_opening_lead", scenario_group=scenario_group,
                           scenario_index=index, deal_seed=deal_seed, contract=game.current_bid,
                           role=role, learner_seat=learner, declarer=game.declarer, policy=label,
                           policy_name=(baseline if label == "rule" else challenger), table_opponents=table_opponents,
                           nolo_specialist=str(nolo_specialist or nolo_family_specialist or "") if label == "model" else "",
                           reward=reward, success=success,
                           contract_success=None if role == "individual" else (1 - success if role == "defender" else success),
                           team_tricks=tricks, own_team_tricks=own_tricks,
                           seven_trick_success=seven_success, team_tricks_reward=trick_reward, decisions=len(controller.decisions),
                           rules_version=RULES_VERSION, observation_version=OBSERVATION_VERSION)
                writer.writerow(row)
                file.flush()
                groups[(str(game.current_bid), role, label)].append(row)
    keys = list(dict.fromkeys((contract, role) for contract, role, _ in groups))
    with summary_path.open("x", newline="", encoding="utf-8") as file:
        summary = csv.DictWriter(file, fieldnames=["contract", "role", "policy", "n", "mean_reward", "success_rate", "mean_own_team_tricks", "seven_trick_success_rate", "low_sample"])
        summary.writeheader()
        for c, r in keys:
            for label in ("rule", "model"):
                items = groups[(c, r, label)]
                summary.writerow(dict(contract=c, role=r, policy=label, n=len(items),
                                      mean_reward=sum(x["reward"] for x in items) / len(items),
                                      success_rate=sum(x["success"] for x in items) / len(items),
                                      mean_own_team_tricks=(sum(x["own_team_tricks"] for x in items) / len(items) if items[0]["own_team_tricks"] is not None else ""),
                                      seven_trick_success_rate=(sum(x["seven_trick_success"] for x in items) / len(items) if items[0]["seven_trick_success"] is not None else ""),
                                      low_sample=int(len(items) < 100)))
    with paired_path.open("x", newline="", encoding="utf-8") as file:
        paired = csv.writer(file)
        paired.writerow(("contract", "role", "metric", "n", "model_minus_baseline", "ci95_low", "ci95_high"))
        for contract, role in keys:
            baseline_rows = groups[(contract, role, "rule")]
            model_rows = groups[(contract, role, "model")]
            for metric in ("reward", "success", "own_team_tricks"):
                if model_rows[0][metric] is None:
                    continue
                deltas = [model[metric] - base[metric] for model, base in zip(model_rows, baseline_rows, strict=True)]
                average = statistics.mean(deltas)
                width = 1.96 * statistics.stdev(deltas) / len(deltas)**0.5 if len(deltas) > 1 else None
                paired.writerow((contract, role, metric, len(deltas), average,
                                 average - width if width is not None else "", average + width if width is not None else ""))
    check_resources()
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(max(12, len(keys) * .55), 10), sharex=True)
    for label, offset in (("rule", -.2), ("model", .2)):
        for ax, metric in zip(axes, ("reward", "success")):
            values = [sum(row[metric] for row in groups[(c, r, label)]) / len(groups[(c, r, label)]) for c, r in keys]
            display = baseline if label == "rule" else challenger
            ax.bar([i + offset for i in range(len(keys))], values, width=.4, label=display)
        values = [(sum(row["own_team_tricks"] for row in groups[(c, r, label)]) / len(groups[(c, r, label)])
                   if groups[(c, r, label)][0]["own_team_tricks"] is not None else float("nan")) for c, r in keys]
        axes[2].bar([i + offset for i in range(len(keys))], values, width=.4)
    labels = [f"{c}\n{r}\nn={len(groups[(c,r,'model')])}" + ("*" if len(groups[(c,r,'model')]) < 100 else "") for c, r in keys]
    axes[0].set_ylabel("Mean engine reward")
    axes[1].set_ylabel("Learner success rate")
    axes[1].set_ylim(0, 1)
    axes[2].set_ylabel("Own team tricks (numeric)")
    axes[2].set_ylim(0, 13)
    axes[2].set_xticks(range(len(keys)), labels, rotation=75, ha="right", fontsize=7)
    axes[0].legend()
    fig.suptitle("Paired fixed-deal evaluation (* fewer than 100 examples)")
    fig.tight_layout()
    try:
        with graph_path.open("xb") as file:
            fig.savefig(file, format=graph_path.suffix.lstrip(".") or "png", dpi=120)
    finally:
        plt.close(fig)
    for c, r in keys:
        pieces = []
        for label in ("rule", "model"):
            items = groups[(c, r, label)]
            pieces.append(f"{label}: reward={sum(x['reward'] for x in items)/len(items):+.2f}, success={sum(x['success'] for x in items)/len(items):.1%}")
        print(f"contract={c} role={r} n={len(groups[(c,r,'model')])} {'; '.join(pieces)}", flush=True)
    print(f"metrics={metrics_path} summary={summary_path} paired={paired_path} graph={graph_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--baseline", choices=("rule", "tactical"), default="rule")
    parser.add_argument("--challenger", choices=("checkpoint", "tactical"), default="checkpoint")
    parser.add_argument("--table-opponents", choices=("rule", "tactical"), default="rule")
    parser.add_argument("--scenario-group", choices=("all", "numeric", "nolo"), default="all")
    parser.add_argument("--nolo-specialist", type=Path, help="optional nolo declarer specialist checkpoint")
    parser.add_argument("--nolo-family-specialist", type=Path, help="optional specialist for all nolo and paskrig roles")
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    evaluate(args.checkpoint, args.episodes, args.seed, args.metrics, args.graph, args.baseline, args.challenger,
             args.table_opponents, args.nolo_specialist, args.nolo_family_specialist, scenario_group=args.scenario_group)


if __name__ == "__main__":
    main()
