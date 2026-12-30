"""Summarize saved diagnostic rows without changing or rerunning the experiment."""

import argparse
import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def interval(values):
    if len(values) < 2:
        return ("", "")
    mean = statistics.mean(values)
    radius = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return mean-radius, mean+radius


def summarize(main, drift, conditional, out):
    rows = read(main / "paired_metrics.csv")
    counterfactual = read(conditional / "conditional.csv")
    probabilities = read(drift / "probabilities.csv")
    out.mkdir(parents=True, exist_ok=False)
    policies, hand_groups, deltas = [], [], []
    methods = list(dict.fromkeys(r["method"] for r in rows))
    for method in methods:
        sample = [r for r in rows if r["method"] == method]
        for label in ["all"] + sorted({r["seed"] for r in sample}):
            group = [r for r in sample if label == "all" or r["seed"] == label]
            declarers = [r for r in group if r["actor_role"] == "declarer"]
            solo = [r for r in declarers if r["solo"] == "1"]
            partner = [r for r in declarers if r["solo"] == "0"]
            policies.append(dict(method=method, group=label, n=len(group),
                mean_utility=statistics.mean(float(r["utility"]) for r in group),
                pass_rate=statistics.mean(r["first"] == "pass" for r in group),
                first_bids="|".join(f"{a}:{n}" for a, n in sorted(Counter(r["first"] for r in group).items())),
                declarer_n=len(declarers), declarer_success=sum(r["success"] == "1" for r in declarers),
                solo_n=len(solo), solo_success=sum(r["success"] == "1" for r in solo),
                partner_n=len(partner), partner_success=sum(r["success"] == "1" for r in partner),
                assigned=sum(r["model_assigned"] == "1" for r in group), used=sum(r["model_used"] == "1" for r in group),
                low_sample=int(len(group) < 100), declarer_low_sample=int(len(declarers) < 100)))
        for label, lo, hi in (("0-9", 0, 10), ("10-14", 10, 15), ("15-19", 15, 20), ("20+", 20, 100)):
            group = [r for r in sample if lo <= int(r["hcp"]) < hi]
            if group:
                pp = [float(r["p_pass"]) for r in group if r["p_pass"] != ""]
                hand_groups.append(dict(method=method, group=label, n=len(group),
                    pass_rate=statistics.mean(r["first"] == "pass" for r in group),
                    mean_pass_probability=statistics.mean(pp) if pp else "", low_sample=int(len(group) < 100)))
    for reference, candidate in (("pilot_fixed_declaration", "imitation"), ("tactical_old", "tactical_partner"),
                                 ("tactical_old", "imitation"), ("tactical_partner", "imitation"),
                                 ("tactical_conservative", "imitation")):
        baseline = {(r["seed"], r["episode"]): float(r["utility"]) for r in rows if r["method"] == reference}
        group = [r for r in rows if r["method"] == candidate]
        differences = [float(r["utility"]) - baseline[(r["seed"], r["episode"])] for r in group]
        low, high = interval(differences)
        deltas.append(dict(reference=reference, candidate=candidate, n=len(differences),
                           mean_difference=statistics.mean(differences), ci95_low=low, ci95_high=high,
                           low_sample=int(len(differences) < 100)))
    write(out / "policies.csv", list(policies[0]), policies)
    write(out / "hcp.csv", list(hand_groups[0]), hand_groups)
    write(out / "paired.csv", list(deltas[0]), deltas)
    sums = []
    for version in ("initial", "pilot200"):
        group = [r for r in probabilities if r["version"] == version]
        sums.append(dict(version=version, n=len(group), deterministic_pass=sum(r["choice"] == "pass" for r in group),
                         mean_p_pass=statistics.mean(float(r["p_pass"]) for r in group),
                         mean_p_7=statistics.mean(float(r["p_7"]) for r in group),
                         mean_p_8=statistics.mean(float(r["p_8"]) for r in group)))
    write(out / "probabilities.csv", list(sums[0]), sums)
    by_hand = defaultdict(list)
    for row in counterfactual:
        by_hand[row["hand_id"]].append(row)
    hand_means = [statistics.mean(float(r["difference"]) for r in group) for group in by_hand.values()]
    low, high = interval(hand_means)
    outcome = [dict(hands=len(by_hand), draws=len(counterfactual),
                    pilot_pass_hands=sum(group[0]["pilot_action"] == "pass" for group in by_hand.values()),
                    positive_hands=sum(x > 0 for x in hand_means), mean_difference=statistics.mean(hand_means),
                    ci95_low=low, ci95_high=high, low_sample=int(len(by_hand) < 100))]
    write(out / "conditional_summary.csv", list(outcome[0]), outcome)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, required=True)
    p.add_argument("--drift", type=Path, required=True)
    p.add_argument("--conditional", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    summarize(a.main, a.drift, a.conditional, a.out)
