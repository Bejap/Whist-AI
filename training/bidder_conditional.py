"""Reproducible conditional-hand pass versus fixed-bid diagnostic."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from training.bidder_investigation import conditional, resource_check
from whist_ai.model import LearnedPolicy, load_training_checkpoint


def run(pilot_path, card_path, output, hands, draws):
    resource_check(); torch.set_num_threads(1)
    network, data = load_training_checkpoint(pilot_path, device="cpu")
    digest = hashlib.sha256(Path(card_path).read_bytes()).hexdigest()
    if digest != data["config"]["card_sha256"]:
        raise ValueError("wrong frozen card checkpoint")
    card_network, _ = load_training_checkpoint(card_path, device="cpu")
    network.requires_grad_(False); card_network.requires_grad_(False)
    pilot = LearnedPolicy(network.eval(), deterministic=True)
    card = LearnedPolicy(card_network.eval(), deterministic=True)
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps({"seed": 1970000000, "hands": hands, "draws": draws,
        "pilot_sha256": hashlib.sha256(Path(pilot_path).read_bytes()).hexdigest(), "card_sha256": digest}, indent=2), encoding="utf-8")
    conditional(output, 1970000000, hands, draws, pilot, card)
    groups = defaultdict(list)
    with (output / "conditional.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            groups[row["hand_id"]].append(float(row["difference"]))
    means = [statistics.mean(groups[k]) for k in sorted(groups, key=int)]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(range(len(means)), means); ax.axhline(0, color="black", linewidth=.8)
    ax.set_xlabel("Stærk åbningshånd")
    ax.set_ylabel("Estimeret forsøgsreward: melding minus pas")
    ax.set_title(f"{draws} tilfældige fuldførelser pr. hånd; små stikprøver")
    fig.tight_layout(); (output / "graphs").mkdir(); fig.savefig(output / "graphs" / "conditional.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--card", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hands", type=int, default=40)
    p.add_argument("--draws", type=int, default=16)
    a = p.parse_args()
    if a.hands <= 0 or a.draws <= 1:
        p.error("hands must be positive and draws at least two")
    run(a.pilot, a.card, a.out, a.hands, a.draws)
