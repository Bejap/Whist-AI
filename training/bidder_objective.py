"""Experimental terminal utility for bidding, not official score settlement."""

from __future__ import annotations

import math


def numeric_unit_utility(bid, tricks):
    """Experimental per-opponent stakes anchored to the user's 10-bid example."""
    if bid not in range(7, 14) or not isinstance(tricks, int) or tricks not in range(14):
        raise ValueError("invalid numeric contract or trick count")
    base = 2.0 * (bid - 6)
    if tricks >= bid:
        return base + tricks - bid
    misses = bid - tricks
    return -(1.75 * base + (misses - 1) * 0.5 * base)


def bidding_utility(game, player, solo_multiplier):
    """Score the actual outcome, including after pass, using experimental units.

    Numeric outcomes use pairwise transfers between opposite teams. A solo
    declarer faces three transfers; a defender faces one. An explicit extra
    solo stake multiplier defaults to one in the calling experiment. Nolo and
    Paskrig retain engine reward. None is claimed as official settlement.
    """
    if game.phase != "complete" or player not in range(4):
        raise ValueError("a completed game and valid player are required")
    if not math.isfinite(solo_multiplier) or solo_multiplier < 1:
        raise ValueError("solo multiplier must be finite and at least one")
    if not isinstance(game.current_bid, int):
        return float(game.terminal_reward(player))
    team = {game.declarer, game.partner_player} - {None}
    if not team or game.declarer is None:
        raise ValueError("numeric contract lacks a declarer")
    tricks = sum(game.tricks_won[seat] for seat in team)
    unit = numeric_unit_utility(game.current_bid, tricks)
    if len(team) == 1:
        unit *= solo_multiplier
    return unit * (4 - len(team)) if player in team else -unit * len(team)
