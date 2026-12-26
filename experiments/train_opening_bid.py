"""Small supervised opening-bid experiment from rollout labels, not production.

Only the separate bidding head is optimized; the card-play policy is frozen.
Train and test label files must have disjoint deal seeds.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import psutil
import torch
from experiments.rollout_opening_bid import play_action
from whist_ai.engine import BID_ORDER, WhistGame
from whist_ai.model import (ACTION_SPACE_VERSION, OBSERVATION_SIZE, OBSERVATION_VERSION,
                            RULES_VERSION, LearnedPolicy, encode_observation, load_training_checkpoint)
from whist_ai.policies import TacticalPolicy
from whist_ai.resources import _gpu_status
from whist_ai.simulator import GameController

ACTION_INDEX = {"pass": 0, **{bid: i + 1 for i, bid in enumerate(BID_ORDER)}}


def load_rollout_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["method"] == "rollout"]
    if not rows or len({r["deal_seed"] for r in rows}) != len(rows):
        raise ValueError("expected one rollout label per deal")
    return rows


def observation_for_row(row, base_seed):
    seed = int(row["deal_seed"])
    game = WhistGame(seed=seed, dealer=(seed - base_seed) % 4)
    actor = game.current_player
    if actor != int(row["actor"]):
        raise ValueError("dealer or actor does not match label")
    obs = GameController(game, [TacticalPolicy()] * 4).observation(actor)
    return game, actor, obs


def run(checkpoint, train_file, test_file, output_dir, train_seed, test_seed, epochs):
    torch.set_num_threads(1)
    temperature, vram = _gpu_status()
    if psutil.virtual_memory().percent >= 80 or temperature >= 80 or vram >= 90:
        raise RuntimeError("resource guard stopped experiment")
    train_rows, test_rows = load_rollout_rows(train_file), load_rollout_rows(test_file)
    if set(r["deal_seed"] for r in train_rows) & set(r["deal_seed"] for r in test_rows):
        raise ValueError("training and evaluation deals overlap")
    network, _ = load_training_checkpoint(checkpoint, device="cpu")
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    for parameter in network.heads["bidding"].parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(network.heads["bidding"].parameters(), lr=3e-4)
    inputs, labels = [], []
    for row in train_rows:
        _, _, obs = observation_for_row(row, train_seed)
        bid = int(row["bid"]) if row["bid"].isdigit() else row["bid"]
        if bid not in ACTION_INDEX:
            raise ValueError("unsupported bid")
        inputs.append(torch.from_numpy(encode_observation(obs)))
        labels.append(ACTION_INDEX[bid])
    inputs, labels = torch.stack(inputs), torch.tensor(labels)
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "training.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file); writer.writerow(("epoch", "loss", "label_accuracy"))
        for epoch in range(1, epochs + 1):
            logits, _ = network(inputs, "bidding")
            loss = torch.nn.functional.cross_entropy(logits, labels)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            writer.writerow((epoch, float(loss.detach()), float((logits.argmax(dim=-1) == labels).float().mean())))
            file.flush()
    weights = {"model": network.state_dict(), "optimizer": optimizer.state_dict(),
               "observation_size": OBSERVATION_SIZE, "observation_version": OBSERVATION_VERSION,
               "action_space_version": ACTION_SPACE_VERSION, "rules_version": RULES_VERSION,
               "policy_role": "opening_bid_experiment", "episode": len(train_rows), "epochs": epochs,
               "source_checkpoint": str(checkpoint), "source_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
               "train_labels": str(train_file), "train_seed": train_seed, "test_seed": test_seed}
    with (output_dir / "opening_bidder.pt").open("xb") as file:
        torch.save(weights, file)
    card_network, _ = load_training_checkpoint(checkpoint, device="cpu")
    card_policy = LearnedPolicy(card_network.eval(), deterministic=True)
    bidder = LearnedPolicy(network.eval(), deterministic=True)
    with (output_dir / "test.csv").open("x", newline="", encoding="utf-8") as file:
        fields = ["deal_seed", "actor", "method", "bid", "actual_reward", "actual_contract", "actual_declarer", "actual_role", "actual_success"]
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader()
        for i, row in enumerate(test_rows):
            if i % 10 == 0:
                temperature, vram = _gpu_status()
                if psutil.virtual_memory().percent >= 80 or temperature >= 80 or vram >= 90:
                    raise RuntimeError(f"resource guard stopped evaluation after {i} deals")
            game, actor, obs = observation_for_row(row, test_seed)
            bid = bidder.choose_bid(obs, game.legal_bids()); bidder.clear_transitions()
            reward, contract, declarer, role, success = play_action(game.hands, game.dealer, bid, card_policy)
            writer.writerow(dict(deal_seed=row["deal_seed"], actor=actor, method="learned", bid=bid,
                                 actual_reward=reward, actual_contract=contract, actual_declarer=declarer,
                                 actual_role=role, actual_success=success)); file.flush()
    print(f"training_deals={len(train_rows)} evaluation_deals={len(test_rows)} output={output_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-seed", type=int, required=True)
    p.add_argument("--test-seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=20)
    a = p.parse_args()
    if a.epochs <= 0:
        p.error("epochs must be positive")
    run(a.checkpoint, a.train, a.test, a.out, a.train_seed, a.test_seed, a.epochs)


if __name__ == "__main__":
    main()
