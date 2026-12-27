"""Baseline policies implementing the phase-separated controller interface."""

from __future__ import annotations

import random
from typing import Any

from .engine import BID_ORDER, Card, WhistGame


class Policy:
    """Interface shared by random, rule, search, and learned policies."""

    def choose_bid(self, observation: dict[str, Any], legal_bids: tuple[Any, ...]) -> Any:
        raise NotImplementedError

    def choose_trump(self, observation: dict[str, Any], legal_suits: tuple[int, ...]) -> int:
        raise NotImplementedError

    def choose_partner(self, observation: dict[str, Any], legal_suits: tuple[int, ...]) -> int:
        raise NotImplementedError

    def choose_card(self, observation: dict[str, Any], legal_cards: tuple[Card, ...]) -> Card:
        raise NotImplementedError


class RandomPolicy(Policy):
    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def choose_bid(self, observation, legal_bids):
        return self.rng.choice(legal_bids)

    def choose_trump(self, observation, legal_suits):
        return self.rng.choice(legal_suits)

    def choose_partner(self, observation, legal_suits):
        return self.rng.choice(legal_suits)

    def choose_card(self, observation, legal_cards):
        return self.rng.choice(legal_cards)


class RulePolicy(Policy):
    """Deterministic competitive baseline with a graded bidding strategy."""

    def __init__(self, style: str = "balanced") -> None:
        if style not in {"conservative", "balanced", "aggressive"}:
            raise ValueError("style must be conservative, balanced, or aggressive")
        self.style = style

    def choose_bid(self, observation, legal_bids):
        hand = observation["hand"]
        points = sum(max(0, rank - 8) for _, rank in hand)
        aces = sum(rank == 12 for _, rank in hand)
        longest_suit = max(sum(card[0] == suit for card in hand) for suit in range(4))
        # Keep ordinary hands around 7-9; reserve high contracts for genuinely
        # strong hands instead of treating length as several extra tricks.
        strength = points + max(0, longest_suit - 4)
        # Check nolo before rejecting weak high-card hands: these are precisely
        # the hands that can plausibly avoid taking tricks.
        if aces == 0 and points <= 4 and longest_suit <= 4 and "sol" in legal_bids:
            return "sol"
        minimum_strength = {"conservative": 16, "balanced": 14, "aggressive": 12}[self.style]
        if strength < minimum_strength:
            return "pass" if "pass" in legal_bids else legal_bids[0]
        target = 7 + max(0, min(6, (strength - 12) // 2))
        if self.style == "conservative":
            target = max(7, target - 1)
        elif self.style == "aggressive":
            target = min(13, target + 1)

        numeric = [bid for bid in legal_bids if isinstance(bid, int) and bid <= target]
        if numeric:
            return max(numeric)
        return "pass" if "pass" in legal_bids else legal_bids[0]

    def choose_trump(self, observation, legal_suits):
        hand = observation["hand"]
        return max(legal_suits, key=lambda suit: sum(card[0] == suit for card in hand))

    def choose_partner(self, observation, legal_suits):
        hand = observation["hand"]
        return max(legal_suits, key=lambda suit: sum(card[0] == suit and card[1] >= 10 for card in hand))

    def choose_card(self, observation, legal_cards):
        return max(legal_cards, key=lambda card: card[1])


class ConservativePolicy(RulePolicy):
    """Rule baseline that only bids when the hand has substantial strength."""

    def choose_bid(self, observation, legal_bids):
        return super().choose_bid(observation, legal_bids)


class TacticalPolicy(RulePolicy):
    """Card-play baseline using only the player's public observation and hand.

    Its strength is an empirical question; it is not assumed to beat RulePolicy.
    """

    def choose_card(self, observation, legal_cards):
        if not legal_cards:
            raise ValueError("a card decision requires at least one legal card")
        trick = observation["trick_cards"]
        bid = observation["current_bid"]
        nolo = bid in {"sol", "ren sol", "bordlaegger", "paskrig"}
        player = observation["player"]
        declarer = observation["declarer"]
        avoid = bid == "paskrig" or (nolo and player == declarer)
        trump = observation["trump_suit"]

        def rank(card):
            return -1 if nolo and card[1] == 12 else card[1]

        def cost(card):
            return (int(trump is not None and card[0] == trump), rank(card), card[0])

        if not trick:
            if avoid:
                return min(legal_cards, key=cost)
            return max(legal_cards, key=lambda card: (rank(card), -int(card[0] == trump), -card[0]))
        lead = trick[0][1][0]

        def strength(card):
            suit = card[0]
            return (2 if trump is not None and suit == trump else 1 if suit == lead else 0, rank(card))

        winning_player, winning_card = max(trick, key=lambda item: strength(item[1]))
        winning_strength = strength(winning_card)
        winners = [card for card in legal_cards if strength(card) > winning_strength]
        losers = [card for card in legal_cards if strength(card) <= winning_strength]
        if avoid:
            return max(losers, key=cost) if losers else min(legal_cards, key=strength)

        partner = observation.get("partner_player")
        called = observation.get("called_card")
        if partner is None and called in observation["hand"]:
            partner = player
        team = {declarer, partner} - {None}
        # A player outside the declarer's team knows it only after the partner
        # is public or if they themselves hold the called card.
        known_team_winning = bool(not nolo and partner is not None and
                                  ((player in team and winning_player in team) or
                                   (player not in team and winning_player not in team)))
        if known_team_winning:
            return min(legal_cards, key=cost)
        return min(winners, key=cost) if winners else min(legal_cards, key=cost)


class NoloDeclarerRouter(Policy):
    """Use a separate model only when the acting player is the public nolo declarer."""
    def __init__(self, general, specialist):
        self.general = general
        self.specialist = specialist

    def choose_bid(self, observation, legal_bids):
        return self.general.choose_bid(observation, legal_bids)

    def choose_trump(self, observation, legal_suits):
        return self.general.choose_trump(observation, legal_suits)

    def choose_partner(self, observation, legal_suits):
        return self.general.choose_partner(observation, legal_suits)

    def choose_card(self, observation, legal_cards):
        use_specialist = (observation["current_bid"] in {"sol", "ren sol", "bordlaegger"}
                          and observation["player"] == observation["declarer"])
        policy = self.specialist if use_specialist else self.general
        return policy.choose_card(observation, legal_cards)

    def clear_transitions(self):
        self.general.clear_transitions()
        self.specialist.clear_transitions()


class ContractFamilyRouter(NoloDeclarerRouter):
    """Route using the public contract, never a private hand or partner identity."""
    def choose_card(self, observation, legal_cards):
        policy = (self.specialist if observation["current_bid"] in
                  {"sol", "ren sol", "bordlaegger", "paskrig"} else self.general)
        return policy.choose_card(observation, legal_cards)
