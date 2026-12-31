"""Readable experiment diagnostics; these are not held-out strength estimates."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_bidder(metrics_path, graph_path):
    counts = Counter()
    buckets = defaultdict(lambda: [0, 0])
    timeline = defaultdict(lambda: [0, 0, 0, 0.0])
    contracts = defaultdict(lambda: [0, 0])
    with Path(metrics_path).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            counts[row["first_bid"]] += 1
            hcp = int(row["hand_hcp"])
            label = "0–9" if hcp < 10 else "10–14" if hcp < 15 else "15–19" if hcp < 20 else "20+"
            buckets[label][0] += 1
            buckets[label][1] += int(row["first_bid"] == "pass")
            episode = int(row["episode"])
            item = timeline[(episode - 1) // 1000]
            item[0] += 1
            item[1] += int(row["first_bid"] == "pass")
            item[2] = max(item[2], episode)
            item[3] += float(row["utility"])
            if row["actor_role"] == "declarer" and row["contract_success"] != "":
                result = contracts[row["contract"]]
                result[0] += 1
                result[1] += int(row["contract_success"])
    if not counts:
        raise ValueError("no bidding episodes")
    actions = [str(x) for x in range(7, 14)] + ["pass"]
    actions = [action for action in actions if action in counts]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    series = [timeline[key] for key in sorted(timeline)]
    axes[0].plot([x[2] for x in series], [x[3] / x[0] for x in series], marker=".")
    axes[0].axhline(0, color="black", linewidth=.8)
    axes[0].set_ylabel("Gennemsnitlig forsøgsreward")
    axes[0].set_xlabel("Træningsspil; blokke på op til 1.000")
    labels = [x for x in ("0–9", "10–14", "15–19", "20+") if x in buckets]
    axes[1].bar(labels, [buckets[x][1] / buckets[x][0] for x in labels])
    axes[1].set_xticks(range(len(labels)), [f"{x}\nn={buckets[x][0]}" + ("*" if buckets[x][0] < 100 else "") for x in labels])
    axes[1].set_ylabel("Andel pas")
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Honnørpoint på meldermodellens hånd")
    series = [timeline[key] for key in sorted(timeline)]
    axes[2].plot([x[2] for x in series], [x[1] / x[0] for x in series], marker=".")
    axes[2].set_ylim(0, 1)
    axes[2].set_xlabel("Træningsspil; blokke på op til 1.000")
    axes[2].set_ylabel("Andel pas i første melding")
    contract_labels = sorted(contracts, key=int)
    axes[3].bar(range(len(contract_labels)), [contracts[x][1] / contracts[x][0] for x in contract_labels])
    axes[3].set_xticks(range(len(contract_labels)), [f"{x}\nn={contracts[x][0]}" + ("*" if contracts[x][0] < 100 else "") for x in contract_labels])
    axes[3].set_ylabel("Kontraktsucces som melder")
    axes[3].set_xlabel("Endelig talkontrakt")
    axes[3].set_ylim(0, 1)
    fig.suptitle("Meldinger under træning — ikke en uafhængig styrketest (* n<100)")
    fig.tight_layout()
    graph_path = Path(graph_path)
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(graph_path, dpi=120)
    plt.close(fig)
