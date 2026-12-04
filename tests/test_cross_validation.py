"""Regression checks for game splits and feature leakage."""

import unittest

import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC

from xg_utils import config
from xg_utils.cross_validation import (
    ModelSpec, assert_disjoint_games, early_stopping_cohorts, fitting_cohorts, fold_features, make_folds,
)
from xg_utils.features import KEYS, NUMERIC, TARGET


class CrossValidationTest(unittest.TestCase):
    def setUp(self):
        self.shots = pd.DataFrame(
            (season, game, i, i % 2)
            for season in config.TRAIN_SEASONS
            for game in range(30)
            for i in range(4)
        ).rename(columns={0: "season", 1: "game_id", 2: "shotID", 3: TARGET})

    def test_grouped_folds_hold_out_every_shot_once_and_reserve_calibration_games(self):
        observed = []
        spec = ModelSpec(LinearSVC(), fit_shots=20, calibration_shots=12)
        for fold, (train, test) in enumerate(make_folds(self.shots, "grouped"), start=1):
            fit, calibration = fitting_cohorts(self.shots.iloc[train], spec, config.RANDOM_STATE + fold)
            assert_disjoint_games({"fit": fit, "calibration": calibration, "oof": self.shots.iloc[test]})
            self.assertEqual(len(fit), 20)
            self.assertEqual(len(calibration), 12)
            observed.extend(test)
        self.assertEqual(fold, 5)
        self.assertEqual(sorted(observed), list(range(len(self.shots))))

    def test_early_stopping_games_match_the_calibration_games_and_keep_every_shot(self):
        spec = ModelSpec(LinearSVC(), fit_shots=None, calibration_shots=4)
        for fold, (train, _) in enumerate(make_folds(self.shots, "grouped"), start=1):
            outer = self.shots.iloc[train]
            fit, stop = early_stopping_cohorts(outer, config.RANDOM_STATE + fold)
            assert_disjoint_games({"fit": fit, "early_stop": stop})
            self.assertEqual(len(fit) + len(stop), len(outer))
            # The same seed holds out the same games as the SVM calibration cohort.
            _, calibration = fitting_cohorts(outer, spec, config.RANDOM_STATE + fold)
            games = lambda rows: set(rows[["season", "game_id"]].itertuples(index=False, name=None))
            self.assertTrue(games(calibration) <= games(stop))
            self.assertEqual(len(games(stop)), round(0.2 * len(games(outer))))

    def test_forward_fold_only_fits_earlier_seasons(self):
        for train, score in make_folds(self.shots, "forward"):
            self.assertLess(self.shots.iloc[train]["season"].max(), self.shots.iloc[score]["season"].min())
            assert_disjoint_games({"fit": self.shots.iloc[train], "oof": self.shots.iloc[score]})

    def test_categories_and_scaling_are_fit_only_and_future_fields_are_excluded(self):
        shots = pd.DataFrame({col: [1, 3, 100, 120] for col in NUMERIC})
        shots = shots.assign(
            shotID=[1, 2, 3, 4], game_id=[9, 9, 10, 11],
            season=config.TRAIN_SEASONS[0], goal=[0, 1, 0, 1],
            shotType=["WRIST", "SLAP", "FUTURE_ONLY", "CALIBRATION_ONLY"],
            lastEventCategory=["SHOT", "MISS", "SHOT", "SHOT"],
            time=[10, 20, 30, 40], timeUntilNextEvent=[2, 5, 2, 5],
            teamCode=["A", "B", "C", "D"], id=[10, 11, 12, 13],
            nextManpower=[5, 4, 5, 4], shotGeneratedRebound=[0, 1, 0, 0],
            xGoal=[0.02, 0.5, 0.04, 0.17],
        )
        fit = shots.iloc[:2]
        frames = fold_features(fit, {"fit": fit, "oof": shots.iloc[[2]], "calibration": shots.iloc[[3]]},
                               geometry_only=False, scaling="continuous")
        self.assertNotIn("shotType=FUTURE_ONLY", frames["fit"].columns)
        self.assertNotIn("shotType=CALIBRATION_ONLY", frames["fit"].columns)
        for role in ("oof", "calibration"):
            self.assertEqual(frames[role]["shotType=UNKNOWN"].iloc[0], 1)
        forbidden = set(KEYS + [
            TARGET, "id", "teamCode", "time", "timeUntilNextEvent", "nextManpower",
            "shotGeneratedRebound", "xGoal",
        ])
        for frame in frames.values():
            self.assertFalse(forbidden.intersection(frame.columns))
        np.testing.assert_allclose(frames["fit"]["timeSinceLastEvent"], [-1, 1])
        self.assertEqual(frames["oof"]["timeSinceLastEvent"].iloc[0], 98)
        ablation = fold_features(fit, {"fit": fit}, geometry_only=False, scaling="none",
                                 drop_features=["period"])
        self.assertNotIn("period", ablation["fit"].columns)


if __name__ == "__main__":
    unittest.main()
