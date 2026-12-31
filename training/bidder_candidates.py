"""Explicit, observation-only candidate policies; legacy baselines stay intact."""

from whist_ai.policies import TacticalPolicy


class PartnerAwareTactical(TacticalPolicy):
    """Prefer an unheld called card unless a strict solo heuristic applies.

    The heuristic is deliberately conservative, not a claim of optimal play.
    Legal suits and the caller's own hand are the only private inputs.
    """

    def choose_partner(self, observation, legal_suits):
        hand = observation["hand"]
        trump = observation["trump_suit"]
        rank = 11 if all((suit, 12) in hand for suit in range(4)) else 12
        external = [s for s in legal_suits if (s, rank) not in hand]
        owned = [s for s in legal_suits if (s, rank) in hand]
        hcp = sum(max(0, r - 8) for _, r in hand)
        trump_cards = [r for s, r in hand if s == trump]
        deliberate_solo = (hcp >= 24 and len(trump_cards) >= 6 and
                           all(r in trump_cards for r in (10, 11, 12)))
        candidates = owned if deliberate_solo and owned else external or owned
        if not candidates:
            raise ValueError("no legal partner suit")
        return max(candidates, key=lambda s: (sum(max(0, r - 8) for suit, r in hand if suit == s),
                                               sum(suit == s for suit, _ in hand), -s))


class ConservativeNumericTactical(PartnerAwareTactical):
    """Experimental bidding teacher: temper the old tactical overbidding."""

    def choose_bid(self, observation, legal_bids):
        hand = observation["hand"]
        points = sum(max(0, r - 8) for _, r in hand)
        longest = max(sum(s == suit for s, _ in hand) for suit in range(4))
        strength = points + max(0, longest - 4)
        if strength < 14:
            return "pass"
        target = min(10, 7 + max(0, (strength - 18) // 4 + 1))
        numeric = [b for b in legal_bids if isinstance(b, int) and b <= target]
        return max(numeric) if numeric else "pass"
