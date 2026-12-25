"""Deterministic, balanced scenarios for numeric declarer card play."""

from math import gcd

from whist_ai.engine import WhistGame


def make_scenario(index: int, seed: int, contracts: tuple[int, ...]):
    """Cycle independently through contract, seat, dealer, trump and partner suit."""
    if index < 0 or not contracts:
        raise ValueError("index must be non-negative and contracts non-empty")
    # Spread the early episodes across the grid, while visiting each
    # combination exactly once per cycle.
    grid_size = len(contracts) * 4 * 4 * 4 * 3
    stride = 113 if gcd(113, grid_size) == 1 else 1
    value = (index * stride) % grid_size
    contract = contracts[value % len(contracts)]
    value //= len(contracts)
    declarer = value % 4
    value //= 4
    dealer = value % 4
    value //= 4
    trump = value % 4
    value //= 4
    partner_offset = 1 + value % 3
    game = WhistGame(seed=seed + index, dealer=dealer)
    game.start_fixed_contract(contract, declarer=declarer, trump_suit=trump,
                              partner_suit=(trump + partner_offset) % 4)
    return game, declarer


def declarer_team_tricks(game: WhistGame) -> int:
    return sum(game.tricks_won[seat] for seat in {game.declarer, game.partner_player})
