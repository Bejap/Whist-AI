"""Deterministic card-play scenarios, balanced by contract and legal role.

Scenario construction may inspect the private deal to assign a learner seat;
the policy receives only the ordinary player observation from GameController.
"""
import random

from whist_ai.engine import WhistGame

NUMERIC = tuple(range(7, 14))
NOLO = ("sol", "ren sol", "bordlaegger")
SCENARIOS = tuple((c, r) for c in NUMERIC for r in ("declarer", "partner", "defender")) + tuple(
    (c, r) for c in NOLO for r in ("declarer", "defender")
) + (("paskrig", "individual"),)


def make_general_scenario(index, seed):
    if index < 0:
        raise ValueError("scenario index must be non-negative")
    contract, role = SCENARIOS[index % len(SCENARIOS)]
    # A non-overlapping 64-seed block per scenario makes retries reproducible.
    for attempt in range(64):
        deal_seed = seed + index * 64 + attempt
        rng = random.Random(deal_seed ^ 0x57484953)
        dealer, declarer, trump = (rng.randrange(4) for _ in range(3))
        partner_suit = (trump + rng.randrange(1, 4)) % 4
        game = WhistGame(seed=deal_seed, dealer=dealer)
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
        return game, learner, role, deal_seed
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
