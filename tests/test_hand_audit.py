import unittest
from experiments.audit_hand_index import pair_auc


class HandAuditTests(unittest.TestCase):
    def test_pair_auc_uses_order_and_half_credit_for_ties(self):
        self.assertEqual(pair_auc([(3, 1), (1, 0)]), 1.0)
        self.assertEqual(pair_auc([(1, 1), (3, 0)]), 0.0)
        self.assertEqual(pair_auc([(1, 1), (1, 0)]), 0.5)
        self.assertIsNone(pair_auc([(1, 1)]))
