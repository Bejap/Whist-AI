"""Experimental opening-bid rollouts; no changes to the production policy.

Only the opening player's hand and dealer are used for sampling. Other hands
are drawn uniformly from unseen cards, not read from the actual test deal.
Results are exploratory, not a trained bidding model or calibrated odds.
"""
import argparse
import csv
import random
from pathlib import Path
import psutil
import torch
from training.general_scenarios import scenario_outcome
from whist_ai.engine import WhistGame
from whist_ai.model import LearnedPolicy, load_training_checkpoint
from whist_ai.policies import TacticalPolicy
from whist_ai.resources import _gpu_status
from whist_ai.simulator import Decision, GameController


def sample_hands(known_hand, actor, seed):
    known = tuple(known_hand)
    if len(known) != 13 or len(set(known)) != 13 or actor not in range(4):
        raise ValueError("a valid 13-card hand and seat are required")
    deck = [(s, r) for s in range(4) for r in range(13)]
    if not set(known).issubset(deck):
        raise ValueError("hand contains invalid cards")
    unseen = [card for card in deck if card not in known]
    random.Random(seed).shuffle(unseen)
    hands, offset = [None] * 4, 0
    hands[actor] = sorted(known)
    for seat in range(4):
        if seat != actor:
            hands[seat] = sorted(unseen[offset:offset + 13])
            offset += 13
    return hands


class FrozenCardPlayer(TacticalPolicy):
    def __init__(self, card_policy):
        super().__init__()
        self.card_policy = card_policy

    def choose_bid(self, observation, legal_bids):
        return "pass"  # Subsequent learner bids are fixed for this experiment.

    def choose_card(self, observation, legal_cards):
        return self.card_policy.choose_card(observation, legal_cards)


def play_action(hands, dealer, action, card_policy):
    game = WhistGame(seed=0, dealer=dealer)
    game.hands = [list(hand) for hand in hands]
    actor = game.current_player
    if action not in game.legal_bids():
        raise ValueError("opening action is not legal")
    if action == "pass":
        game.pass_bid(actor)
    else:
        game.bid(actor, action)
    policies = [TacticalPolicy() for _ in range(4)]
    policies[actor] = FrozenCardPlayer(card_policy)
    controller = GameController(game, policies)
    controller.decisions.append(Decision(actor, "bidding", action))
    try:
        with torch.no_grad():
            reward = controller.run()[actor]
    finally:
        card_policy.clear_transitions()
    if game.current_bid == "paskrig":
        role = "individual"
    elif actor == game.declarer:
        role = "declarer"
    elif actor == game.partner_player:
        role = "partner"
    else:
        role = "defender"
    success, _ = scenario_outcome(game, actor, role)
    return reward, game.current_bid, game.declarer, role, success


def run(checkpoint, output, deals, samples, seed):
    if deals <= 0 or samples <= 0:
        raise ValueError("deals and samples must be positive")
    torch.set_num_threads(1)
    network, _ = load_training_checkpoint(checkpoint, device="cpu")
    network.eval()
    policy = LearnedPolicy(network, deterministic=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["deal_seed", "actor", "method", "bid", "actual_reward", "actual_contract", "actual_declarer", "actual_role", "actual_success", "simulations_per_action"])
        writer.writeheader()
        for i in range(deals):
            temperature, vram = _gpu_status()
            if psutil.virtual_memory().percent >= 80 or temperature >= 80 or vram >= 90:
                raise RuntimeError(f"resource guard stopped before deal {i}")
            actual_seed = seed + i
            deal = WhistGame(seed=actual_seed, dealer=i % 4)
            actor = deal.current_player
            hand = tuple(deal.hands[actor])
            legal = deal.legal_bids()
            baseline_bid = TacticalPolicy().choose_bid({"hand": hand}, legal)
            sampled = [sample_hands(hand, actor, seed * 100000 + i * samples + j) for j in range(samples)]
            values = {}
            for action in legal:
                rewards = [play_action(h, deal.dealer, action, policy)[0] for h in sampled]
                values[action] = sum(rewards) / samples
            # Stable legal ordering resolves ties without consulting hidden cards.
            rollout_bid = max(legal, key=lambda a: values[a])
            for method, action in (("rule", baseline_bid), ("rollout", rollout_bid)):
                reward, contract, declarer, role, success = play_action(deal.hands, deal.dealer, action, policy)
                writer.writerow(dict(deal_seed=actual_seed, actor=actor, method=method, bid=action,
                                     actual_reward=reward, actual_contract=contract,
                                     actual_declarer=declarer, actual_role=role, actual_success=success,
                                     simulations_per_action=samples))
                file.flush()
            print(f"deal={i+1}/{deals} rule={baseline_bid} rollout={rollout_bid}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deals", type=int, default=20)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    run(args.checkpoint, args.output, args.deals, args.samples, args.seed)


if __name__ == "__main__":
    main()
