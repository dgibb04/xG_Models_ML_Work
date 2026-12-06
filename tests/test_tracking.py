"""Checks for the tracking metrics used to find where models succeed or fail."""

import unittest

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.svm import SVC
from xgboost import XGBClassifier

from xg_utils.cross_validation import fit_and_check_convergence, svm_internals
from xg_utils.features import TARGET
from xg_utils.tracking import (
    logistic_recalibration, max_season_xg_error, outer_training_base_rates, paired_cv_comparison, review_flags,
    segment_table, tracking_metrics,
)


def simulated(n=60_000, seed=0):
    rng = np.random.default_rng(seed)
    true_logit = rng.normal(-2.7, 0.9, n)
    p = 1 / (1 + np.exp(-true_logit))
    return (rng.random(n) < p).astype(int), p


class TrackingMetricsTest(unittest.TestCase):
    def test_calibration_slope_detects_well_calibrated_and_overconfident_predictions(self):
        y, p = simulated()
        intercept, slope = logistic_recalibration(y, p)
        self.assertAlmostEqual(slope, 1, delta=0.06)
        self.assertAlmostEqual(intercept, 0, delta=0.2)
        logit = np.log(p / (1 - p))
        overconfident = 1 / (1 + np.exp(-(2 * logit + 2.7)))
        self.assertLess(logistic_recalibration(y, overconfident)[1], 0.6)

    def test_skill_scores_and_ranking_metrics(self):
        y, p = simulated()
        metrics = tracking_metrics(y, p, y.mean())
        self.assertGreater(metrics["log_loss_skill"], 0)
        self.assertGreater(metrics["top_decile_goal_share"], 0.1)
        constant = tracking_metrics(y, np.full(len(y), y.mean()), y.mean())
        self.assertAlmostEqual(constant["log_loss_skill"], 0, places=10)
        self.assertLess(constant["xg_p90"] - constant["xg_p10"], 1e-12)

    def test_flags_name_each_failure(self):
        row = {"auc": 0.4, "xg_p10": 0.06, "xg_p90": 0.07, "calibration_slope": 0.5, "xg_per_goal": 1.3,
               "fit_minus_oof_auc": 0.3, "platt_a_max": 0.6, "log_loss_skill": -0.01}
        flags = set(review_flags(row).split(";"))
        self.assertEqual(flags, {
            "auc_below_0.5", "narrow_prediction_range", "calibration_slope_below_0.8", "total_xg_off_by_10pct",
            "fit_auc_gap_over_0.05", "platt_slope_reversed", "no_better_than_constant",
        })
        healthy = {"auc": 0.76, "xg_p10": 0.01, "xg_p90": 0.17, "calibration_slope": 1.0, "xg_per_goal": 1.0,
                   "fit_minus_oof_auc": 0.001, "log_loss_skill": 0.1}
        self.assertEqual(review_flags(healthy), "")
        self.assertEqual(review_flags({**healthy, "folds_not_converged": 2}), "did_not_converge")

    def test_outer_training_rate_excludes_each_fold(self):
        development = pd.DataFrame({TARGET: [1, 0, 0, 0, 1, 1]})
        oof = pd.DataFrame({TARGET: [1, 0, 0, 0, 1, 1], "fold": [1, 1, 2, 2, 3, 3]})
        np.testing.assert_allclose(outer_training_base_rates(development, oof),
                                   [0.5, 0.5, 0.75, 0.75, 0.25, 0.25])

    def test_segment_table_covers_every_dimension(self):
        y, p = simulated(n=4000)
        rng = np.random.default_rng(1)
        shots = pd.DataFrame({
            TARGET: y, "shotDistance": rng.uniform(0, 80, len(y)),
            "shootingSkaters": 5, "defendingSkaters": rng.choice([4, 5], len(y)),
            "scoreDiff": rng.integers(-3, 4, len(y)), "period": rng.integers(1, 4, len(y)),
            "shotRebound": rng.integers(0, 2, len(y)), "shotRush": 0,
            "shotType": rng.choice(["WRIST", "SLAP"], len(y)),
        })
        table = segment_table(shots, {"model": p})
        self.assertEqual(set(table["dimension"]),
                         {"manpower", "score", "period", "rebound", "rush", "shot type", "distance"})
        for _, rows in table.groupby("dimension"):
            self.assertEqual(rows["n_shots"].sum(), len(shots))


class PairedComparisonTest(unittest.TestCase):
    def test_better_model_meets_the_improvement_rule_and_mismatched_shots_fail(self):
        y, p = simulated(n=20_000, seed=3)
        rows = pd.DataFrame({"shotID": range(len(y)), "game_id": np.arange(len(y)) // 40, "season": 2023,
                             TARGET: y, "fold": np.arange(len(y)) // 40 % 5 + 1})
        good, constant = rows.assign(pred=p), rows.assign(pred=y.mean())
        summary, folds = paired_cv_comparison(("good", good), ("constant", constant))
        self.assertTrue(summary["meets_improvement_rule"])
        self.assertEqual(summary["folds_improved"], 5)
        self.assertLess(summary["interval_high"], 0)
        reverse, _ = paired_cv_comparison(("constant", constant), ("good", good))
        self.assertFalse(reverse["meets_improvement_rule"])
        with self.assertRaises(ValueError):
            paired_cv_comparison(("good", good), ("constant", constant.iloc[1:]))


class ConvergenceTest(unittest.TestCase):
    def test_iteration_limit_is_recorded_instead_of_passing_silently(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(800, 3))
        y = (x[:, 0] + rng.normal(scale=1.0, size=800) > 1.2).astype(int)
        _, capped = fit_and_check_convergence(SVC(C=100, max_iter=5), x, y)
        self.assertFalse(capped["converged"])
        _, full = fit_and_check_convergence(SVC(C=1), x, y)
        self.assertTrue(full["converged"])
        self.assertGreater(full["solver_iterations"], 0)


class EarlyStoppingTest(unittest.TestCase):
    def test_tree_count_is_recorded_and_predictions_use_the_best_iteration(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(3000, 4))
        y = (rng.random(3000) < 1 / (1 + np.exp(-(x[:, 0] - 2.5)))).astype(int)
        model = XGBClassifier(n_estimators=500, early_stopping_rounds=10, learning_rate=0.3, max_depth=4,
                              eval_metric="logloss", n_jobs=1, random_state=0)
        fitted, info = fit_and_check_convergence(model, x[:2000], y[:2000],
                                                 eval_set=[(x[2000:], y[2000:])], verbose=False)
        self.assertEqual(info["trees"], fitted.best_iteration + 1)
        self.assertLess(info["trees"], 500)
        self.assertFalse(info["trees_at_limit"])
        np.testing.assert_allclose(
            fitted.predict_proba(x[2000:])[:, 1],
            fitted.predict_proba(x[2000:], iteration_range=(0, info["trees"]))[:, 1],
        )
        _, capped = fit_and_check_convergence(model.set_params(n_estimators=3), x[:2000], y[:2000],
                                              eval_set=[(x[2000:], y[2000:])], verbose=False)
        self.assertTrue(capped["trees_at_limit"])
        # Training reaches the limit before the patience runs out, even if the best tree is earlier.
        limit = info["trees"] + 5
        _, near = fit_and_check_convergence(model.set_params(n_estimators=limit), x[:2000], y[:2000],
                                            eval_set=[(x[2000:], y[2000:])], verbose=False)
        self.assertTrue(near["trees_at_limit"])

    def test_season_calibration_error_and_flag(self):
        scored = pd.DataFrame({"season": [2023, 2023, 2024, 2024], TARGET: [1, 0, 1, 0],
                               "pred": [0.6, 0.45, 0.5, 0.49]})
        # 2023: 1.05 xG for 1 goal (5% over); 2024: 0.99 for 1 (1% under).
        self.assertAlmostEqual(max_season_xg_error(scored), 0.05)
        healthy = {"auc": 0.76, "xg_p10": 0.01, "xg_p90": 0.17, "calibration_slope": 1.0, "xg_per_goal": 1.0,
                   "fit_minus_oof_auc": 0.01, "log_loss_skill": 0.1, "max_season_xg_error": 0.02}
        self.assertEqual(review_flags(healthy), "")
        self.assertEqual(review_flags({**healthy, "max_season_xg_error": 0.05}), "season_xg_off_by_3pct")

    def test_flag_when_early_stopping_never_triggered(self):
        healthy = {"auc": 0.76, "xg_p10": 0.01, "xg_p90": 0.17, "calibration_slope": 1.0, "xg_per_goal": 1.0,
                   "fit_minus_oof_auc": 0.01, "log_loss_skill": 0.1, "folds_trees_at_limit": 0}
        self.assertEqual(review_flags(healthy), "")
        self.assertEqual(review_flags({**healthy, "folds_trees_at_limit": 1}), "trees_at_limit")


class SvmInternalsTest(unittest.TestCase):
    def test_records_platt_direction_and_bounded_goal_support_vectors(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(600, 2))
        y = (x[:, 0] + rng.normal(scale=0.8, size=600) > 1.3).astype(int)
        for class_weight in (None, "balanced"):
            model = SVC(C=0.5, class_weight=class_weight).fit(x[:400], y[:400])
            calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(x[400:], y[400:])
            info = svm_internals(model, calibrated, pd.Series(y[:400]))
            self.assertLess(info["platt_a"], 0)
            self.assertEqual(info["support_goals"], int((y[:400][model.support_] == 1).sum()))
            self.assertGreater(info["bounded_support_goals"], 0)
            self.assertLessEqual(info["bounded_support_goals"], info["support_goals"])


if __name__ == "__main__":
    unittest.main()
