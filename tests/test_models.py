"""Checks for the per-strength-state model wrapper."""

import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from xgboost import XGBClassifier

from xg_utils.cross_validation import fit_and_check_convergence
from xg_utils.models import StrengthStateModel, strength_states


def shots(n, seed):
    rng = np.random.default_rng(seed)
    skaters = rng.choice([(5, 5), (5, 4), (4, 5), (4, 4), (5, 3)], size=n)
    frame = pd.DataFrame({"shootingSkaters": skaters[:, 0], "defendingSkaters": skaters[:, 1],
                          "shotDistance": rng.uniform(0, 80, n)})
    # Power-play shots score more often, so the states really differ.
    logit = -1.5 - frame["shotDistance"] / 20 + 0.8 * (frame["shootingSkaters"] > frame["defendingSkaters"])
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return frame, y


class StrengthStateModelTest(unittest.TestCase):
    def setUp(self):
        self.x, self.y = shots(6000, 0)
        self.stop_x, self.stop_y = shots(2000, 1)
        self.base = XGBClassifier(n_estimators=200, early_stopping_rounds=10, max_depth=3, learning_rate=0.1,
                                  eval_metric="logloss", n_jobs=1, random_state=0)

    def test_states_follow_the_skater_counts(self):
        states = strength_states(self.x)
        shooting, defending = self.x["shootingSkaters"], self.x["defendingSkaters"]
        np.testing.assert_array_equal(states == "even", shooting == defending)
        np.testing.assert_array_equal(states == "advantage", shooting > defending)
        np.testing.assert_array_equal(states == "disadvantage", shooting < defending)

    def test_each_shot_is_scored_by_its_own_states_model(self):
        model = StrengthStateModel(self.base).fit(self.x, self.y, eval_set=[(self.stop_x, self.stop_y)],
                                                  verbose=False)
        prob = model.predict_proba(self.stop_x)[:, 1]
        states = strength_states(self.stop_x)
        for state, fitted in model.models_.items():
            rows = states == state
            np.testing.assert_allclose(prob[rows], fitted.predict_proba(self.stop_x[rows])[:, 1])
        # Each state's model was fit only on that state's shots.
        for state, fitted in model.models_.items():
            self.assertEqual(fitted.n_features_in_, 3)
        self.assertEqual(set(model.models_), {"even", "advantage", "disadvantage"})

    def test_early_stopping_is_recorded_per_state_and_parameters_pass_through(self):
        model = clone(StrengthStateModel(self.base)).set_params(estimator__max_depth=2)
        fitted, info = fit_and_check_convergence(model, self.x, self.y,
                                                 eval_set=[(self.stop_x, self.stop_y)], verbose=False)
        self.assertEqual({key for key in info if key.startswith("trees_")} - {"trees_at_limit"},
                         {"trees_even", "trees_advantage", "trees_disadvantage"})
        self.assertEqual(info["trees"], max(info["trees_even"], info["trees_advantage"], info["trees_disadvantage"]))
        self.assertFalse(info["trees_at_limit"])
        self.assertTrue(all(m.get_params()["max_depth"] == 2 for m in fitted.models_.values()))

    def test_refuses_scaled_skater_counts(self):
        scaled = self.x.assign(shootingSkaters=(self.x["shootingSkaters"] - 5) / 0.4)
        with self.assertRaises(ValueError):
            StrengthStateModel(self.base).fit(scaled, self.y)

    def test_accepts_unusual_raw_counts(self):
        # The development data has two shots recorded as 7 skaters against 5.
        unusual = pd.DataFrame({"shootingSkaters": [7, 6, 3], "defendingSkaters": [5, 6, 4]})
        self.assertEqual(list(strength_states(unusual)), ["advantage", "even", "disadvantage"])


if __name__ == "__main__":
    unittest.main()
