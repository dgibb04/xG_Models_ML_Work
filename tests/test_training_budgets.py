"""Regression checks for reusable, nested shot samples."""

import unittest

import pandas as pd

from xg_utils.cross_validation import select_shots
from xg_utils.training_budgets import nested_ranks


class TrainingBudgetTest(unittest.TestCase):
    def test_samples_are_nested_stratified_and_preserve_the_first_sample_order(self):
        pool = pd.DataFrame({"goal": [int(i % 10 == 0) for i in range(100)]}, index=range(100, 200))
        first = select_shots(pool, 20, 4451)
        ranks = nested_ranks(pool, 4451, sample_sizes=(20, 50))
        self.assertEqual(sorted(ranks), list(range(1, 101)))
        small = ranks.loc[ranks.le(20)].sort_values().index
        large = ranks.loc[ranks.le(50)].sort_values().index
        self.assertTrue(small.equals(first.index))
        self.assertTrue(small.equals(large[:20]))
        self.assertEqual(pool.loc[small, "goal"].sum(), 2)
        self.assertEqual(pool.loc[large, "goal"].sum(), 5)
        pd.testing.assert_series_equal(ranks, nested_ranks(pool, 4451, sample_sizes=(20, 50)))


if __name__ == "__main__":
    unittest.main()
