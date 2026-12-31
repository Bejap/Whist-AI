"""Deterministic card-play scenarios, balanced by contract and legal role.

Scenario construction may inspect the private deal to assign a learner seat;
the policy receives only the ordinary player observation from GameController.
"""
import random

from whist_ai.engine import WhistGame

SEEDS_PER_SCENARIO = 64
NUMERIC = tuple(range(7, 14))
NOLO = ("sol", "ren sol", "bordlaegger")
SCENARIOS = tuple((c, r) for c in NUMERIC for r in ("declarer", "partner", "defender")) + tuple(
    (c, r) for c in NOLO for r in ("declarer", "defender")
) + (("paskrig", "individual"),)


def scenarios_for(group):
    if group == "all":
        return SCENARIOS
    if group not in ("numeric", "nolo"):
        raise ValueError("unknown scenario group")
    return tuple(s for s in SCENARIOS if isinstance(s[0], int) == (group == "numeric"))


def suitability(hand, contract):
    """Heuristic scenario sampling score, not a legality rule or win probability."""
    if contract in NOLO:
        value = sum(4 if rank == 12 else max(0, 3 - rank) - max(0, rank - 8)
                    for _, rank in hand)
        for suit in range(4):
            ranks = [rank for s, rank in hand if s == suit and rank != 12]
            if ranks and min(ranks) >= 8:
                value -= 3
        return value
    if isinstance(contract, int):
        points = sum({12: 4, 11: 3, 10: 2, 9: 1}.get(rank, 0) for _, rank in hand)
        lengths = [sum(s == suit for s, _ in hand) for suit in range(4)]
        return points + 2 * max(lengths) + sum(max(0, 2 - length) for length in lengths)
    return 0


def make_general_scenario(index, seed, sampling="uniform", scenarios=SCENARIOS):
    if index < 0:
        raise ValueError("scenario index must be non-negative")
    if sampling not in ("uniform", "suitable"):
        raise ValueError("unknown deal sampling")
    if not scenarios or any(item not in SCENARIOS for item in scenarios):
        raise ValueError("invalid scenario group")
    contract, role = scenarios[index % len(scenarios)]
    # One fifth stays unfiltered; Paskrig is not conditioned on one hand.
    select = sampling == "suitable" and index % 5 != 0 and contract != "paskrig"
    candidate_count = (4 if contract <= 8 else 8 if contract <= 10 else 16) if isinstance(contract, int) else 8
    candidates = []
    # A non-overlapping 64-seed block per scenario makes retries reproducible.
    for attempt in range(SEEDS_PER_SCENARIO):
        deal_seed = seed + index * SEEDS_PER_SCENARIO + attempt
        rng = random.Random(deal_seed ^ 0x57484953)
        dealer, declarer, trump = (rng.randrange(4) for _ in range(3))
        game = WhistGame(seed=deal_seed, dealer=dealer)
        if select and isinstance(contract, int):
            trump = max(range(4), key=lambda s: (sum(1 for suit, _ in game.hands[declarer] if suit == s),
                                                  sum(rank for suit, rank in game.hands[declarer] if suit == s), -s))
        partner_suit = rng.randrange(4) if contract == 7 else (trump + rng.randrange(1, 4)) % 4
        if contract == 7:
            trump = None
        game.start_fixed_contract(contract, declarer=declarer, trump_suit=trump, partner_suit=partner_suit)
        if role == "partner" and game.partner_player == declarer:
            continue
        if role == "declarer":
            learner = declarer
        elif role == "partner":
            learner = game.partner_player
        elif role == "defender":
            learner = rng.choice([seat for seat in range(4) if seat not in {game.declarer, game.partner_player}])
        else:
            learner = rng.randrange(4)
        result = (game, learner, role, deal_seed)
        if not select:
            return result
        candidates.append((suitability(game.hands[declarer], contract), result))
        if len(candidates) == candidate_count:
            return max(candidates, key=lambda item: item[0])[1]
    raise RuntimeError("could not generate a partner scenario in 64 deterministic attempts")


def scenario_outcome(game, learner, role):
    """Return learner success and declarer-team tricks, without using reward sign."""
    if game.phase != "complete":
        raise ValueError("outcome requires a completed game")
    if game.current_bid == "paskrig":
        return int(game.tricks_won[learner] == min(game.tricks_won)), None
    team = {game.declarer, game.partner_player} - {None}
    team_tricks = sum(game.tricks_won[seat] for seat in team)
    if isinstance(game.current_bid, int):
        contract_success = team_tricks >= game.current_bid
    else:
        contract_success = game.tricks_won[game.declarer] <= (1 if game.current_bid == "sol" else 0)
    return int(contract_success if role in ("declarer", "partner") else not contract_success), team_tricks


def numeric_team_objective(game, learner, role):
    """Return centered own-side tricks and success at seven; valid after numeric play."""
    if game.phase != "complete" or not isinstance(game.current_bid, int):
        raise ValueError("team-tricks objective requires a completed numeric contract")
    team = {game.declarer, game.partner_player} - {None}
    if role not in ("declarer", "partner", "defender") or (learner in team) != (role in ("declarer", "partner")):
        raise ValueError("learner role is inconsistent with completed teams")
    if role == "declarer" and learner != game.declarer:
        raise ValueError("declarer role has the wrong player")
    if role == "partner" and (learner == game.declarer or learner != game.partner_player):
        raise ValueError("partner role has the wrong player")
    declarer_tricks = sum(game.tricks_won[seat] for seat in team)
    own_tricks = declarer_tricks if learner in team else 13 - declarer_tricks
    return own_tricks - 6.5, int(own_tricks >= 7), own_tricks
