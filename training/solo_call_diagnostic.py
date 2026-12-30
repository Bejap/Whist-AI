"""Compare a deliberate solo call with a partner call on the same strong hand."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from training.bidder_candidates import PartnerAwareTactical
from training.bidder_game import uses_model
from training.bidder_investigation import resource_check
from training.bidder_objective import bidding_utility
from whist_ai.engine import WhistGame
from whist_ai.model import LearnedPolicy, load_training_checkpoint
from whist_ai.policies import TacticalPolicy
from whist_ai.simulator import GameController


def run(card_path, output, deals):
    resource_check(); torch.set_num_threads(1)
    network, data = load_training_checkpoint(card_path, device="cpu")
    if data.get("policy_role") != "general_card_play" or data.get("config", {}).get("scenario_group") != "numeric":
        raise ValueError("a numeric card model is required")
    network.requires_grad_(False)
    card = LearnedPolicy(network.eval(), deterministic=True)
    # A deliberately constructed 30-HCP hand: six trumps A/K/Q/J/10/9,
    # own aces in suits 1 and 2, and an unheld ace in suit 3.
    hand = tuple((0, r) for r in (12, 11, 10, 9, 8, 7)) + ((1, 12), (1, 11), (2, 12), (2, 11), (3, 11), (3, 10), (3, 9))
    own_suit = PartnerAwareTactical().choose_partner({"hand": hand, "trump_suit": 0}, (1, 2, 3))
    if (own_suit, 12) not in hand or (3, 12) in hand:
        raise RuntimeError("constructed hand does not demonstrate a choice")
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps({"deals": deals, "seed": 1980000000, "contract": 10,
        "trump": 0, "hand": hand, "solo_suit": own_suit, "partner_suit": 3,
        "card_sha256": hashlib.sha256(Path(card_path).read_bytes()).hexdigest()}, indent=2), encoding="utf-8")
    unseen = [(s, r) for s in range(4) for r in range(13) if (s, r) not in hand]
    records = []
    fields = ["deal", "method", "called_suit", "tricks", "success", "utility", "model_assigned", "model_used"]
    with (output / "metrics.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader(); file.flush()
        for i in range(deals):
            if i % 16 == 0:
                resource_check()
            pool = unseen.copy(); random.Random(1980000000 + i).shuffle(pool)
            selected = uses_model(1980000000, i)
            for name, suit in (("solo", own_suit), ("partner", 3)):
                game = WhistGame(seed=1980000000 + i, dealer=i % 4)
                game.hands[0] = list(hand)
                for seat in range(1, 4):
                    game.hands[seat] = sorted(pool[(seat - 1)*13:seat*13])
                game.start_fixed_contract(10, declarer=0, trump_suit=0, partner_suit=suit)
                controller = GameController(game, [card if selected else TacticalPolicy(), TacticalPolicy(), TacticalPolicy(), TacticalPolicy()])
                with torch.no_grad():
                    controller.run()
                count = len(card.transitions) if selected else 0
                card.clear_transitions()
                team = {game.declarer, game.partner_player}
                tricks = sum(game.tricks_won[s] for s in team)
                row = dict(deal=i, method=name, called_suit=suit, tricks=tricks, success=int(tricks >= 10),
                           utility=bidding_utility(game, 0, 1), model_assigned=int(selected), model_used=int(count > 0))
                writer.writerow(row); file.flush(); records.append(row)
    means = [sum(r["utility"] for r in records if r["method"] == name) / deals for name in ("solo", "partner")]
    fig, ax = plt.subplots(figsize=(6, 4)); ax.bar(("solo", "partner"), means)
    ax.axhline(0, color="black", linewidth=.8); ax.set_ylabel("Gennemsnitlig forsøgsreward")
    ax.set_title("Én konstrueret stærk hånd, samme skjulte fordelinger")
    fig.tight_layout(); (output / "graphs").mkdir(); fig.savefig(output / "graphs" / "solo.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--card", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--deals", type=int, default=100)
    a = p.parse_args()
    if a.deals <= 0:
        p.error("deals must be positive")
    run(a.card, a.out, a.deals)
