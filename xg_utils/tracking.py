"""Diagnostic metrics that show where a probability model succeeds or fails.

These add to `xg_utils.metrics.evaluate`, which stays unchanged so earlier outputs reproduce.
Every metric here uses the predicted probabilities. Nothing is converted to a goal/no-goal call.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from xg_utils.features import KEYS, TARGET, shot_states

EPS = 1e-6
DISTANCE_BANDS = [0, 10, 20, 30, 40, 60, np.inf]
SEGMENT_DIMENSIONS = ("manpower", "score", "period", "rebound", "rush", "shot type", "distance")
SEGMENT_COLUMNS = [
    "shotDistance", "shootingSkaters", "defendingSkaters", "scoreDiff", "period", "shotRebound", "shotRush",
]

# Heuristic review thresholds. A flag asks for a closer look; it is not a pass/fail test.
FLAG_RULES = {
    "auc_below_0.5": "held-out AUC is below chance, so the ranking is reversed",
    "narrow_prediction_range": "the 10th-90th percentile xG spread is under 0.02, so shots are barely separated",
    "calibration_slope_below_0.8": "predictions are too extreme on held-out shots, a typical overfitting sign",
    "calibration_slope_above_1.25": "predictions are too compressed toward the average",
    "total_xg_off_by_10pct": "total xG is more than 10% away from actual goals",
    "fit_auc_gap_over_0.05": "fitting-shot AUC exceeds held-out AUC by more than 0.05",
    "platt_slope_reversed": "the Platt sigmoid gives higher margins a lower goal probability",
    "no_better_than_constant": "log loss is no better than predicting the training goal rate for every shot",
    "did_not_converge": "the solver stopped at its iteration limit in at least one fold, so the fit is incomplete",
    "trees_at_limit": "early stopping never triggered in at least one fold, so more trees might still help",
    "season_xg_off_by_3pct": "total xG is more than 3% away from goals in at least one season (HockeyStats' criterion)",
}


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def logistic_recalibration(y, p, iterations=50):
    """Fit P(goal) = expit(a + b * logit(p)) by Newton's method and return (a, b).

    A slope b near 1 and intercept a near 0 mean the probabilities are well calibrated.
    b < 1 means predictions are too extreme; b > 1 means they are too compressed.
    """
    y = np.asarray(y, dtype=float)
    logit = np.log(_clip(p) / (1 - _clip(p)))
    design = np.column_stack([np.ones_like(logit), logit])
    beta = np.array([0.0, 1.0])
    for _ in range(iterations):
        mu = 1 / (1 + np.exp(-(design @ beta)))
        weight = mu * (1 - mu)
        hessian = design.T @ (design * weight[:, None])
        if np.linalg.cond(hessian) > 1e12:
            return np.nan, np.nan
        step = np.linalg.solve(hessian, design.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def binned_calibration_error(y, p, bins=10):
    """Shot-weighted mean |observed - predicted| goal rate over equal-count xG bins."""
    frame = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False)
    grouped = frame.groupby("bin").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((grouped["n"] * (grouped["y"] - grouped["p"]).abs()).sum() / grouped["n"].sum())


def _mean_log_loss(y, p):
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def tracking_metrics(y, p, base_rate):
    """Return distribution, ranking, calibration and skill metrics for one cohort.

    `base_rate` is the constant goal rate from the model's training rows, either one value
    or one value per shot. The skill scores compare against predicting that rate for every shot.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    base = np.broadcast_to(np.asarray(base_rate, dtype=float), y.shape)
    log_loss_value, null_log_loss = _mean_log_loss(y, p), _mean_log_loss(y, base)
    brier, null_brier = float(np.mean((y - p) ** 2)), float(np.mean((y - base) ** 2))
    order = np.argsort(-p, kind="stable")
    top = order[: max(1, len(p) // 10)]
    quantiles = np.quantile(p, [0.01, 0.10, 0.50, 0.90, 0.99])
    intercept, slope = logistic_recalibration(y, p)
    return {
        "xg_mean": float(p.mean()),
        "xg_sd": float(p.std()),
        "xg_p01": quantiles[0], "xg_p10": quantiles[1], "xg_p50": quantiles[2],
        "xg_p90": quantiles[3], "xg_p99": quantiles[4],
        "top_decile_goal_share": float(y[top].sum() / y.sum()) if y.sum() else np.nan,
        "top_decile_goal_rate": float(y[top].mean()),
        "null_log_loss": null_log_loss,
        "log_loss_skill": 1 - log_loss_value / null_log_loss,
        "brier_skill": 1 - brier / null_brier,
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "calibration_error_10bin": binned_calibration_error(y, p),
    }


def review_flags(row):
    """Return the names of the FLAG_RULES a summary row triggers, separated by semicolons."""
    def value(name):
        number = row.get(name, np.nan)
        return np.nan if number is None else float(number)

    checks = {
        "auc_below_0.5": value("auc") < 0.5,
        "narrow_prediction_range": value("xg_p90") - value("xg_p10") < 0.02,
        "calibration_slope_below_0.8": value("calibration_slope") < 0.8,
        "calibration_slope_above_1.25": value("calibration_slope") > 1.25,
        "total_xg_off_by_10pct": abs(value("xg_per_goal") - 1) > 0.10,
        "fit_auc_gap_over_0.05": value("fit_minus_oof_auc") > 0.05,
        "platt_slope_reversed": value("platt_a_max") > 0,
        "no_better_than_constant": value("log_loss_skill") <= 0,
        "did_not_converge": value("folds_not_converged") > 0,
        "trees_at_limit": value("folds_trees_at_limit") > 0,
        "season_xg_off_by_3pct": value("max_season_xg_error") > 0.03,
    }
    return ";".join(name for name, hit in checks.items() if hit is True or hit is np.True_)


def segment_labels(shots):
    """Label each shot by game state, shot type and distance band for the segment table."""
    states = shot_states(shots)[["manpower", "score", "period", "rebound", "rush"]]
    type_columns = [col for col in shots.columns if col.startswith("shotType=")]
    if "shotType" in shots:
        states["shot type"] = shots["shotType"].fillna("UNKNOWN").astype(str)
    elif type_columns:
        states["shot type"] = shots[type_columns].idxmax(axis=1).str.removeprefix("shotType=")
    states["distance"] = pd.cut(
        shots["shotDistance"], DISTANCE_BANDS, right=False,
        labels=[f"{lo:g}-{hi:g} ft" if np.isfinite(hi) else f"{lo:g}+ ft"
                for lo, hi in zip(DISTANCE_BANDS[:-1], DISTANCE_BANDS[1:])],
    ).astype(str)
    return states


def segment_table(shots, predictions, min_goals=20, *, labels=None):
    """Score every model within each segment so strengths and failures by situation are visible.

    `shots` carries KEYS, TARGET and SEGMENT_COLUMNS plus shotType one-hot columns.
    `predictions` maps a model name to an array aligned with `shots`.
    Segments with fewer than `min_goals` goals report counts and totals but no AUC or slope.
    """
    if labels is None:
        labels = segment_labels(shots)
    goals = shots[TARGET].to_numpy()
    rows = []
    for dimension in labels.columns:
        for state, index in labels.groupby(dimension).groups.items():
            positions = shots.index.get_indexer(index)
            y = goals[positions]
            for name, pred in predictions.items():
                p = np.asarray(pred, dtype=float)[positions]
                enough = y.sum() >= min_goals and (len(y) - y.sum()) >= min_goals
                intercept, slope = logistic_recalibration(y, p) if enough else (np.nan, np.nan)
                rows.append({
                    "dimension": dimension, "segment": state, "model": name,
                    "n_shots": len(y), "goals": int(y.sum()), "goal_rate": float(y.mean()),
                    "xg_mean": float(p.mean()),
                    "xg_per_goal": float(p.sum() / y.sum()) if y.sum() else np.nan,
                    "auc": roc_auc_score(y, p) if enough else np.nan,
                    "log_loss": _mean_log_loss(y, p),
                    "brier": float(np.mean((y - p) ** 2)),
                    "calibration_slope": slope,
                })
    table = pd.DataFrame(rows)
    # Rank models within each segment so the best and worst situations for each model stand out.
    table["log_loss_rank_in_segment"] = table.groupby(["dimension", "segment"])["log_loss"].rank(method="min")
    return table


def outer_training_base_rates(development, oof_scores):
    """Return each OOF shot's outer-training goal rate: all development shots outside its fold."""
    total_goals, total_shots = development[TARGET].sum(), len(development)
    fold_stats = oof_scores.groupby("fold")[TARGET].agg(["sum", "size"])
    rates = (total_goals - fold_stats["sum"]) / (total_shots - fold_stats["size"])
    return oof_scores["fold"].map(rates).to_numpy()


def max_season_xg_error(scored):
    """Largest relative gap between total xG and goals in any one season (0.03 means 3%)."""
    totals = scored.groupby("season")[["pred", TARGET]].sum()
    return float((totals["pred"] / totals[TARGET] - 1).abs().max())


def cv_tracking_table(development, scores, folds):
    """Summarize a saved CV run per candidate: pooled tracking metrics, fitting gaps, runtime and flags.

    `development` is the development cohort with KEYS and TARGET, `scores` the run's per-shot
    scores and `folds` its per-fold metrics. Works for runs saved before tracking was added.
    """
    oof = scores.loc[scores["split"].eq("oof")]
    auc_column = "calibrated_auc" if "calibrated_auc" in folds else "auc"
    rows = []
    for candidate, rows_c in oof.groupby("candidate", sort=False):
        y, p = rows_c[TARGET].to_numpy(), rows_c["pred"].to_numpy()
        per_fold = folds.loc[folds["candidate"].eq(candidate)].set_index(["fold", "split"])
        oof_fold, fit_fold = per_fold.xs("oof", level="split"), per_fold.xs("fit", level="split")
        row = {
            "candidate": candidate, "n_shots": len(y), "goals": int(y.sum()),
            "auc": roc_auc_score(y, p), "log_loss": _mean_log_loss(y, p),
            "brier": float(np.mean((y - p) ** 2)), "xg_per_goal": float(p.sum() / y.sum()),
            **tracking_metrics(y, p, outer_training_base_rates(development, rows_c)),
            "max_season_xg_error": max_season_xg_error(rows_c),
            "fit_minus_oof_auc": float((fit_fold[auc_column] - oof_fold[auc_column]).mean()),
            "oof_minus_fit_log_loss": float((oof_fold["log_loss"] - fit_fold["log_loss"]).mean()),
        }
        for name in ("fit_seconds", "calibration_seconds"):
            if name in oof_fold:
                row[f"mean_{name}_per_fold"] = float(oof_fold[name].mean())
        if "converged" in oof_fold:
            row["folds_not_converged"] = int((~oof_fold["converged"].astype(bool)).sum())
        if "solver_iterations" in oof_fold:
            row["max_solver_iterations"] = int(oof_fold["solver_iterations"].max())
        if "trees" in oof_fold:
            row["mean_trees"] = float(oof_fold["trees"].mean())
            row["max_trees"] = int(oof_fold["trees"].max())
            row["folds_trees_at_limit"] = int(oof_fold["trees_at_limit"].astype(bool).sum())
        if "platt_a" in oof_fold:
            row["platt_a_max"] = float(oof_fold["platt_a"].max())
        if "share_positive_margin" in oof_fold:
            row["oof_share_positive_margin"] = float(
                (oof_fold["share_positive_margin"] * oof_fold["n_shots"]).sum() / oof_fold["n_shots"].sum()
            )
        rows.append(row)
    table = pd.DataFrame(rows)
    table["flags"] = [review_flags(row) for row in table.to_dict("records")]
    return table.sort_values("log_loss", kind="stable")


def join_segment_columns(keys_and_scores, development):
    """Attach the segment columns to scored shots by shot key, checking that every shot matches."""
    columns = SEGMENT_COLUMNS + [
        col for col in development.columns if col == "shotType" or col.startswith("shotType=")
    ]
    joined = keys_and_scores.merge(development[KEYS + columns], on=KEYS, how="left",
                                   validate="many_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Some scored shots are missing from the development cohort.")
    return joined.drop(columns="_merge")


def paired_cv_comparison(challenger, reference):
    """Compare two candidates scored on the same out-of-fold shots with the same folds.

    Each argument is (label, oof rows with KEYS, TARGET, fold and pred). Returns per-fold
    log-loss differences (challenger minus reference) and one summary row. The summary applies
    the protocol's improvement rule: a lower log loss in at least four of five folds and a
    95% paired game-resampling interval entirely below zero.
    """
    from xg_utils.metrics import paired_game_intervals

    (name_a, rows_a), (name_b, rows_b) = challenger, reference
    merged = rows_a[KEYS + [TARGET, "fold", "pred"]].merge(
        rows_b[KEYS + [TARGET, "fold", "pred"]], on=KEYS, suffixes=("_a", "_b"), validate="one_to_one"
    )
    if len(merged) != len(rows_a) or len(merged) != len(rows_b):
        raise ValueError("The two candidates did not score the same shots.")
    if not merged[f"{TARGET}_a"].eq(merged[f"{TARGET}_b"]).all() or not merged["fold_a"].eq(merged["fold_b"]).all():
        raise ValueError("The two candidates disagree on labels or fold assignments.")
    y = merged[f"{TARGET}_a"].to_numpy()
    shots = merged[KEYS].assign(**{TARGET: y})
    predictions = pd.DataFrame({name_a: merged["pred_a"], name_b: merged["pred_b"]})
    interval = paired_game_intervals(shots, predictions, name_b).loc[name_a]

    folds = []
    for fold, index in merged.groupby("fold_a").groups.items():
        rows = merged.loc[index]
        target = rows[f"{TARGET}_a"].to_numpy()
        folds.append({
            "fold": fold,
            "log_loss_challenger": _mean_log_loss(target, rows["pred_a"].to_numpy()),
            "log_loss_reference": _mean_log_loss(target, rows["pred_b"].to_numpy()),
        })
    folds = pd.DataFrame(folds)
    folds["difference"] = folds["log_loss_challenger"] - folds["log_loss_reference"]
    difference = _mean_log_loss(y, merged["pred_a"].to_numpy()) - _mean_log_loss(y, merged["pred_b"].to_numpy())
    wins = int((folds["difference"] < 0).sum())
    summary = {
        "challenger": name_a, "reference": name_b, "n_shots": len(merged),
        "log_loss_difference": difference,
        "interval_low": float(interval["delta_ci_low"]), "interval_high": float(interval["delta_ci_high"]),
        "folds_improved": wins, "folds": len(folds),
        "meets_improvement_rule": bool(wins >= len(folds) - 1 and interval["delta_ci_high"] < 0),
    }
    return summary, folds
