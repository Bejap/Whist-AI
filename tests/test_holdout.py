import unittest

from training.holdout import LEGACY_BIDDER_RANGES, check_holdout, deal_ranges


class HoldoutTests(unittest.TestCase):
    def test_numeric_history_and_migrations_reserve_all_retries(self):
        migration = dict(kind="numeric_card", source_seed=230001, source_deals=3046656)
        for data in (dict(policy_role="general_card_play", config={"seed": 230001}, episode=3046656),
                     dict(migration=migration), dict(config={"card_migration": migration})):
            ranges = list(deal_ranges(data))
            for seed in (230001, 3276721, 195215984):
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    check_holdout(seed, 1, ranges)
            check_holdout(195215985, 1, ranges)
            check_holdout(2073200000, 192, ranges)

    def test_linear_bidder_and_inherited_opponents(self):
        source = dict(kind="bidder", source_seed=100, source_deals=10)
        data = dict(episode=2, config=dict(seed=50, inherited_deal_ranges=[(300, 5)],
                                         opponent_sources={"old": {"migration": source}}))
        ranges = list(deal_ranges(data))
        for seed in (51, 109, 304):
            with self.assertRaisesRegex(ValueError, "overlaps"):
                check_holdout(seed, 1, ranges)
        check_holdout(52, 48, ranges)
        check_holdout(110, 190, ranges)

    def test_evaluation_stride_and_legacy_parent(self):
        with self.assertRaisesRegex(ValueError, "overlaps"):
            check_holdout(1000, 2, [(1127, 1)], stride=64)
        check_holdout(1000, 2, [(1128, 1)], stride=64)
        for seed in (1200000199, 1450000599, 3276721, 195215984):
            with self.assertRaisesRegex(ValueError, "overlaps"):
                check_holdout(seed, 1, LEGACY_BIDDER_RANGES)

    def test_weight_only_card_transfers_keep_earlier_reservations(self):
        data = {"episode": 0, "initialization": {"deal_ranges": [(500, 60)]},
                "config": {"initialization": {"deal_ranges": [(900, 2)]}}}
        for seed in (559, 901):
            with self.assertRaisesRegex(ValueError, "overlaps"):
                check_holdout(seed, 1, deal_ranges(data))
