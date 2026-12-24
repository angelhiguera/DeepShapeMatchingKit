import unittest

import numpy as np

from scripts.report_partial_matching import measure


class PartialMatchingMetricTest(unittest.TestCase):
    def test_false_negative_does_not_contribute_its_dense_error(self):
        # Ordered as FN, FP, TP, TN. The rejected GT had a perfect dense match.
        gt = np.array([True, False, True, False])
        partial_map = np.array([-1, 0, 3, -1])
        dense_errors = np.array([0.0, 0.20])
        stats, (grid, geometry, partial) = measure(dense_errors, partial_map, gt)
        self.assertEqual(tuple(stats[key] for key in ("tp", "fp", "fn", "tn")), (1, 1, 1, 1))
        np.testing.assert_array_equal(partial, (grid >= 0.20) / 3)
        np.testing.assert_array_equal(geometry, 0.5 + 0.5 * (grid >= 0.20))


if __name__ == "__main__":
    unittest.main()
