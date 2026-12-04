"""Checks that saved random-search plans are reproducible and stay inside the stated ranges."""

import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "01_Code" / "02_models" / "make_random_draws.py"
spec = importlib.util.spec_from_file_location("make_random_draws", SCRIPT)
make_random_draws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_random_draws)


class RandomDrawsTest(unittest.TestCase):
    def test_draws_are_reproducible_distinct_and_in_range(self):
        space = make_random_draws.SEARCH_SPACES["xgboost"]
        first = make_random_draws.random_draws(space, 40, seed=4451)
        self.assertEqual(first, make_random_draws.random_draws(space, 40, seed=4451))
        self.assertNotEqual(first, make_random_draws.random_draws(space, 40, seed=1))
        self.assertEqual(len(first), 40)
        settings = [tuple(draw.values()) for draw in first.values()]
        self.assertEqual(len(set(settings)), 40)
        for draw in first.values():
            self.assertEqual(set(draw), set(space))
            for name, value in draw.items():
                self.assertIn(value, space[name])

    def test_cannot_ask_for_more_draws_than_the_grid_holds(self):
        with self.assertRaises(ValueError):
            make_random_draws.random_draws({"a": [1, 2]}, 3, seed=0)


if __name__ == "__main__":
    unittest.main()
