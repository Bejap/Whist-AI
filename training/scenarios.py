"""Deterministic, balanced scenarios for numeric declarer card play."""

from math import gcd

from whist_ai.engine import WhistGame


def make_scenario(index: int, seed: int, contracts: tuple[int, ...]):
    """Balance contracts, seat, dealer, and applicable declaration choices."""
    if index < 0 or not contracts:
        raise ValueError("index must be non-negative and contracts non-empty")
    # Keep each contract equally frequent. With no trump on 7, each
    # (declarer, dealer, partner suit) occurs on three separate deals per cycle.
    grid_size = len(contracts) * 4 * 4 * 4 * 3
    stride = 113 if gcd(113, grid_size) == 1 else 1
    value = (index * stride) % grid_size
    contract = contracts[value % len(contracts)]
    value //= len(contracts)
    declarer = value % 4
    value //= 4
    dealer = value % 4
    value //= 4
    suit = value % 4
    value //= 4
    partner_offset = 1 + value % 3
    game = WhistGame(seed=seed + index, dealer=dealer)
    if contract == 7:
        game.start_fixed_contract(contract, declarer=declarer, partner_suit=suit)
    else:
        game.start_fixed_contract(contract, declarer=declarer, trump_suit=suit,
                                  partner_suit=(suit + partner_offset) % 4)
    return game, declarer


def declarer_team_tricks(game: WhistGame) -> int:
    return sum(game.tricks_won[seat] for seat in {game.declarer, game.partner_player})
