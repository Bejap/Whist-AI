"""One-auction bidding experiment with frozen, legally informed card players."""

from __future__ import annotations

import random

import torch

from training.bidder_objective import bidding_utility
from whist_ai.engine import WhistGame
from whist_ai.policies import TacticalPolicy
from whist_ai.simulator import GameController


def uses_model(seed, episode):
    """Exactly 3 of 10 bidder seats use the model; deterministic on resume."""
    if episode < 0:
        raise ValueError("invalid mixture assignment")
    generator = random.Random((seed << 32) ^ (episode // 10) ^ 0x5748495354)
    choices = [True] * 3 + [False] * 7
    generator.shuffle(choices)
    return choices[episode % 10]


class BiddingAndCards:
    def __init__(self, auction_policy, card_policy, coverage):
        if coverage not in ("numeric", "all"):
            raise ValueError("invalid auction coverage")
        self.auction_policy = auction_policy
        self.card_policy = card_policy
        self.coverage = coverage
        self.tactical = TacticalPolicy()
        self.model_card_decisions = 0

    def choose_bid(self, observation, legal_bids):
        legal = tuple(b for b in legal_bids if self.coverage == "all" or b == "pass" or isinstance(b, int))
        if not legal:
            raise ValueError("auction has no permitted actions")
        action = self.auction_policy.choose_bid(observation, legal)
        if action not in legal:
            raise ValueError("auction policy selected an illegal or excluded bid")
        return action

    def choose_trump(self, observation, legal_suits):
        action = self.auction_policy.choose_trump(observation, legal_suits)
        if action not in legal_suits:
            raise ValueError("auction policy selected an illegal trump")
        return action

    def choose_partner(self, observation, legal_suits):
        action = self.auction_policy.choose_partner(observation, legal_suits)
        if action not in legal_suits:
            raise ValueError("auction policy selected an illegal partner suit")
        return action

    def choose_card(self, observation, legal_cards):
        # The frozen model is trained for numeric play only; use the tactical
        # player for all nolo contracts and Paskrig, including full-coverage runs.
        policy = self.card_policy if isinstance(observation["current_bid"], int) else self.tactical
        action = policy.choose_card(observation, legal_cards)
        if action not in legal_cards:
            raise ValueError("card policy selected an illegal card")
        if policy is self.card_policy and policy is not self.tactical:
            self.model_card_decisions += 1
        return action


def play_bidder_game(bidder, frozen_card, seed, episode, coverage, solo_multiplier):
    if episode < 0:
        raise ValueError("episode must be non-negative")
    dealer = (seed + episode // 4) % 4
    actor = (seed + episode) % 4
    game = WhistGame(seed=seed + episode, dealer=dealer)
    hand = tuple(game.hands[actor])
    sources = [seat == actor and uses_model(seed, episode) for seat in range(4)]
    policies = []
    for seat in range(4):
        auction = bidder if seat == actor else TacticalPolicy()
        card = frozen_card if sources[seat] else TacticalPolicy()
        policies.append(BiddingAndCards(auction, card, coverage))
    controller = GameController(game, policies)
    try:
        with torch.no_grad():
            controller.run()
    finally:
        frozen_card.clear_transitions()
    bids = [str(d.action) for d in controller.decisions if d.player == actor and d.phase == "bidding"]
    team = {game.declarer, game.partner_player} - {None}
    numeric = isinstance(game.current_bid, int)
    solo = bool(numeric and game.declarer == game.partner_player)
    declarer_tricks = sum(game.tricks_won[s] for s in team) if numeric else None
    success = (int(declarer_tricks >= game.current_bid) if numeric else
               int(game.tricks_won[game.declarer] <= (1 if game.current_bid == "sol" else 0))
               if game.current_bid != "paskrig" else None)
    return {
        "episode": episode + 1, "deal_seed": seed + episode, "dealer": dealer, "actor": actor,
        "hand_hcp": sum({12: 4, 11: 3, 10: 2, 9: 1}.get(rank, 0) for _, rank in hand),
        "hand_aces": sum(rank == 12 for _, rank in hand),
        "hand_longest": max(sum(s == suit for s, _ in hand) for suit in range(4)),
        "bids": "|".join(bids), "first_bid": bids[0] if bids else "", "contract": game.current_bid,
        "declarer": game.declarer, "actor_role": ("individual" if game.current_bid == "paskrig" else
            "declarer" if actor == game.declarer else "partner" if actor == game.partner_player else "defender"),
        "trump": game.trump_suit, "called_card": "" if game.partner_card is None else str(game.partner_card),
        "solo": int(solo), "declarer_team_tricks": declarer_tricks, "contract_success": success,
        "paskrig_actor_success": (int(game.tricks_won[actor] == min(game.tricks_won))
                                  if game.current_bid == "paskrig" else None),
        "raw_reward": float(game.terminal_reward(actor)),
        "utility": bidding_utility(game, actor, solo_multiplier),
        "card_model_seats": "".join("1" if x else "0" for x in sources),
        "model_numeric_play_used": int(bool(sources[actor] and policies[actor].model_card_decisions)),
        "model_card_decisions": policies[actor].model_card_decisions if sources[actor] else 0,
    }
