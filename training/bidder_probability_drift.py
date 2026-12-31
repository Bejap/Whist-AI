"""Compare initial and pilot masked probabilities on identical legal observations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from training.bidder_candidates import PartnerAwareTactical
from training.bidder_game import BiddingAndCards
from training.bidder_investigation import ACTION_NAMES, INDEX, hcp, make_game, numeric_legal, resource_check
from whist_ai.model import PolicyNetwork, encode_observation, load_training_checkpoint
from whist_ai.policies import TacticalPolicy
from whist_ai.simulator import GameController


def probabilities(model, obs, legal):
    with torch.no_grad():
        logits, _ = model(torch.tensor(encode_observation(obs)), "bidding")
        mask = torch.full_like(logits, float("-inf"))
        mask[[INDEX[a] for a in legal]] = 0
        return torch.softmax(logits + mask, dim=0).numpy()


def run(pilot_path, output, seeds, episodes):
    resource_check(); torch.set_num_threads(1)
    final, data = load_training_checkpoint(pilot_path, device="cpu")
    if data.get("episode") != 200 or data.get("policy_role") != "bidder_numeric_experiment":
        raise ValueError("unexpected pilot checkpoint")
    torch.manual_seed(int(data["config"]["seed"]))
    initial = PolicyNetwork().eval()
    final.eval()
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps({"pilot": str(pilot_path),
        "sha256": hashlib.sha256(Path(pilot_path).read_bytes()).hexdigest(),
        "seeds": seeds, "episodes_per_seed": episodes, "initial_seed": data["config"]["seed"]}, indent=2), encoding="utf-8")
    fields = ["seed", "episode", "hcp", "legal", "version", "choice", *["p_" + str(a) for a in ACTION_NAMES]]
    records = []
    with (output / "probabilities.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader(); file.flush()
        for seed in seeds:
            for episode in range(episodes):
                if episode % 64 == 0:
                    resource_check()
                actor = (seed + episode) % 4
                game = make_game(seed, episode)
                controller = GameController(game, [BiddingAndCards(PartnerAwareTactical(), TacticalPolicy(), "numeric") for _ in range(4)])
                while game.current_player != actor and game.phase == "bidding":
                    controller.step()
                if game.phase != "bidding":
                    raise RuntimeError("actor did not get a bidding decision")
                obs = controller.observation(actor)
                legal = numeric_legal(game)
                for version, model in (("initial", initial), ("pilot200", final)):
                    probs = probabilities(model, obs, legal)
                    chosen = max(legal, key=lambda a: probs[INDEX[a]])
                    row = dict(seed=seed, episode=episode+1, hcp=hcp(obs["hand"]),
                               legal="|".join(map(str, legal)), version=version, choice=chosen)
                    row.update({"p_"+str(a): float(probs[INDEX[a]]) if a in legal else 0 for a in ACTION_NAMES})
                    writer.writerow(row); file.flush(); records.append(row)
    labels = ["initial", "pilot200"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, [np.mean([r["p_pass"] for r in records if r["version"] == x]) for x in labels])
    ax.set_ylim(0, 1); ax.set_ylabel("Gennemsnitlig sandsynlighed for pas")
    ax.set_title("Samme lovlige observationer")
    fig.tight_layout(); (output / "graphs").mkdir(); fig.savefig(output / "graphs" / "probabilities.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=200)
    a = p.parse_args()
    run(a.pilot, a.out, [1950000000, 1960000000], a.episodes)
