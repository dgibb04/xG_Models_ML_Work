"""Common game-grouped evaluation with fold-local preprocessing."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from xg_utils import config
from xg_utils.features import FLAGS, GAME_KEYS, GEOMETRY, KEYS, NUMERIC, TARGET, category_levels, encode, feature_columns
from xg_utils.metrics import evaluate
from xg_utils.svm_diagnostics import score_svm_cohort
from xg_utils.tracking import tracking_metrics

N_FOLDS = 5
CALIBRATION_GAME_FRACTION = 0.2


@dataclass(frozen=True)
class ModelSpec:
    estimator: object
    geometry_only: bool = False
    fit_shots: int | None = None
    calibration_shots: int | None = None
    # Hold out whole games from each fold's training portion for early stopping (boosted trees).
    early_stopping: bool = False


def game_groups(shots):
    return shots.groupby(GAME_KEYS, sort=False).ngroup().to_numpy()


def make_folds(shots, protocol):
    """Yield outer fitting and assessment positions from the development seasons."""
    if set(shots["season"]) != set(config.TRAIN_SEASONS):
        raise ValueError("Cross-validation requires exactly the configured development seasons.")
    if protocol == "grouped":
        splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
        yield from splitter.split(shots, shots[TARGET], game_groups(shots))
    elif protocol == "forward":
        for season in sorted(config.TRAIN_SEASONS)[1:]:
            yield np.flatnonzero(shots["season"].lt(season)), np.flatnonzero(shots["season"].eq(season))
    else:
        raise ValueError(f"Unknown validation protocol: {protocol}")


def select_shots(shots, size, seed):
    if size is None:
        return shots
    if len(shots) < size:
        raise ValueError(f"Requested {size:,} shots from a pool of {len(shots):,}.")
    if len(shots) == size:
        return shots
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=size, random_state=seed)
    positions, _ = next(splitter.split(shots, shots[TARGET]))
    return shots.iloc[positions]


def fitting_cohorts(outer_train, spec, seed):
    if spec.fit_shots is None and spec.calibration_shots is None:
        return outer_train, None
    splitter = GroupShuffleSplit(n_splits=1, test_size=CALIBRATION_GAME_FRACTION, random_state=seed)
    fit_positions, cal_positions = next(splitter.split(outer_train, groups=game_groups(outer_train)))
    fit = select_shots(outer_train.iloc[fit_positions], spec.fit_shots, seed)
    calibration = None
    if spec.calibration_shots is not None:
        calibration = select_shots(outer_train.iloc[cal_positions], spec.calibration_shots, seed)
    return fit, calibration


def early_stopping_cohorts(outer_train, seed):
    """Split a fold's training shots into fitting games and held-out early-stopping games.

    Uses the same game split as the SVM calibration cohort (same seed and fraction), but keeps
    every shot in both parts: boosted trees are fit on all fitting shots.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=CALIBRATION_GAME_FRACTION, random_state=seed)
    fit_positions, stop_positions = next(splitter.split(outer_train, groups=game_groups(outer_train)))
    return outer_train.iloc[fit_positions], outer_train.iloc[stop_positions]


def fold_features(fit, cohorts, geometry_only, scaling, drop_features=()):
    """Fit categorical levels and any scaler on the actual estimator fitting rows."""
    if geometry_only:
        columns = [col for col in GEOMETRY if col not in drop_features]
        frames = {role: rows[columns].copy() for role, rows in cohorts.items()}
    else:
        levels = category_levels(fit)
        columns = [col for col in feature_columns(levels) if col not in drop_features]
        frames = {role: encode(rows, levels)[columns].copy() for role, rows in cohorts.items()}
    scale_columns = {
        "all": columns,
        "continuous": [col for col in columns if col in NUMERIC and col not in FLAGS],
        "none": [],
    }[scaling]
    if scale_columns:
        scaler = StandardScaler().fit(frames["fit"][scale_columns])
        for role, frame in frames.items():
            # Assign floating arrays per column. Pandas may reject float writes into integer columns.
            updates = pd.DataFrame(scaler.transform(frame[scale_columns]), index=frame.index, columns=scale_columns)
            for col in scale_columns:
                frame[col] = updates[col]
    return frames


def assert_disjoint_games(cohorts):
    seen = set()
    for role, shots in cohorts.items():
        games = set(shots[GAME_KEYS].itertuples(index=False, name=None))
        if seen.intersection(games):
            raise ValueError(f"{role} shares games with another cohort in this fold.")
        if shots[TARGET].nunique() != 2:
            raise ValueError(f"{role} must contain both goals and non-goals.")
        seen.update(games)


def fit_and_check_convergence(estimator, features, target, **fit_params):
    """Fit and record whether the solver converged instead of stopping at its iteration limit.

    Scikit-learn returns a partly trained model with only a ConvergenceWarning when a solver hits
    max_iter. Recording it lets the tracking table flag such candidates so none is selected unnoticed.
    `fit_params` pass through to `fit`, for example an early-stopping `eval_set`.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = estimator.fit(features, target, **fit_params)
    hit_limit = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    for warning in caught:
        if warning not in hit_limit:
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    info = {"converged": not hit_limit}
    iterations = getattr(model, "n_iter_", None)
    if iterations is not None:
        info["solver_iterations"] = int(np.max(iterations))
    if fit_params.get("eval_set") is not None:
        if hasattr(model, "early_stopping_info"):
            info.update(model.early_stopping_info())
        else:
            # Trees kept by early stopping. If training ran all the way to the tree limit, stopping never
            # triggered (the best tree can sit just below the limit), so more trees might still help.
            trained = model.get_booster().num_boosted_rounds()
            info.update({"trees": int(model.best_iteration) + 1,
                         "trees_at_limit": trained >= model.get_params()["n_estimators"]})
    return model, info


def svm_internals(model, calibrated, fit_target):
    """Record the Platt sigmoid and, for kernel SVMs, how many goals sit at the C bound."""
    calibrator = calibrated.calibrated_classifiers_[0].calibrators[0]
    # P(goal) = 1 / (1 + exp(a * margin + b)); a > 0 means higher margins get lower probabilities.
    info = {"platt_a": float(calibrator.a_), "platt_b": float(calibrator.b_)}
    if hasattr(model, "support_"):
        support_goal = np.asarray(fit_target)[model.support_] == 1
        bounded = np.isclose(np.abs(model.dual_coef_[0]), model.C * np.abs(
            np.where(support_goal, *_class_weights(model))), rtol=1e-6)
        info.update({
            "support_vectors": len(model.support_),
            "support_goals": int(support_goal.sum()),
            "bounded_support_goals": int((bounded & support_goal).sum()),
        })
    return info


def _class_weights(model):
    """Return the (goal, non-goal) multipliers SVC applied to C."""
    weights = dict(zip(model.classes_, model.class_weight_))
    return weights.get(1, 1.0), weights.get(0, 1.0)


def evaluate_candidates(shots, spec, candidates, protocol="grouped", scaling="all", drop_features=()):
    """Return per-fold metrics, per-shot predictions and reproducible cohort fingerprints."""
    metrics, predictions, fold_provenance = [], [], []
    for fold, (outer_fit, outer_score) in enumerate(make_folds(shots, protocol), start=1):
        early_stop = None
        if spec.early_stopping:
            fit, early_stop = early_stopping_cohorts(shots.iloc[outer_fit], config.RANDOM_STATE + fold)
            calibration = None
        else:
            fit, calibration = fitting_cohorts(shots.iloc[outer_fit], spec, config.RANDOM_STATE + fold)
        cohorts = {"fit": fit, "oof": shots.iloc[outer_score]}
        if calibration is not None:
            cohorts["calibration"] = calibration
        if early_stop is not None:
            cohorts["early_stop"] = early_stop
        assert_disjoint_games(cohorts)
        frames = fold_features(fit, cohorts, spec.geometry_only, scaling, drop_features)
        fold_provenance.append({
            "fold": fold,
            "cohorts": {
                role: {
                    "shots": len(rows), "games": rows[GAME_KEYS].drop_duplicates().shape[0],
                    "ordered_keys_sha256": sha256(rows[KEYS].to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
                }
                for role, rows in cohorts.items()
            },
        })
        outer_rate = shots.iloc[outer_fit][TARGET].mean()
        fit_params = {}
        if early_stop is not None:
            fit_params = {"eval_set": [(frames["early_stop"], early_stop[TARGET])], "verbose": False}
        for candidate, params in candidates.items():
            started = perf_counter()
            model, convergence = fit_and_check_convergence(
                clone(spec.estimator).set_params(**params), frames["fit"], fit[TARGET], **fit_params
            )
            run_info = {"fit_seconds": perf_counter() - started, "outer_training_goal_rate": outer_rate,
                        **convergence}
            calibrated = model
            if calibration is not None:
                started = perf_counter()
                calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
                calibrated.fit(frames["calibration"], calibration[TARGET])
                run_info["calibration_seconds"] = perf_counter() - started
                run_info.update(svm_internals(model, calibrated, fit[TARGET]))
            for role, rows in cohorts.items():
                started = perf_counter()
                prob = calibrated.predict_proba(frames[role])[:, 1]
                if calibration is None:
                    values = evaluate(rows[TARGET], prob)
                    values.pop("model")
                    if role == "oof":
                        predictions.append(rows[KEYS + [TARGET]].assign(split=role, pred=prob,
                                                                       fold=fold, candidate=candidate))
                else:
                    margins = model.decision_function(frames[role])
                    scores, values = score_svm_cohort(rows, role, margins, prob)
                    scores = scores.rename(columns={"calibrated_xg": "pred"})
                    predictions.append(scores.assign(fold=fold, candidate=candidate))
                    values.pop("split")
                    values["share_positive_margin"] = float((margins > 0).mean())
                values["score_seconds"] = perf_counter() - started
                values.update(tracking_metrics(rows[TARGET], prob, outer_rate))
                metrics.append({"candidate": candidate, "fold": fold, "split": role, **values, **run_info})
        print(f"Completed {protocol} fold {fold} for {len(candidates)} candidate(s).", flush=True)
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True), fold_provenance


def summarize_candidates(shots, scores, fold_metrics, protocol):
    """Check assessment coverage and report pooled and fold-level performance."""
    expected = shots if protocol == "grouped" else shots.loc[shots["season"].gt(min(config.TRAIN_SEASONS))]
    expected_keys = pd.MultiIndex.from_frame(expected[KEYS])
    summaries = []
    for candidate, rows in scores.loc[scores["split"].eq("oof")].groupby("candidate", sort=False):
        keys = pd.MultiIndex.from_frame(rows[KEYS])
        if not keys.is_unique or len(keys) != len(expected_keys) or not expected_keys.isin(keys).all():
            raise ValueError(f"{candidate} is missing assessment shots or scores some twice.")
        pooled = evaluate(rows[TARGET], rows["pred"], candidate)
        auc_column = "calibrated_auc" if "calibrated_auc" in fold_metrics else "auc"
        per_fold = fold_metrics.loc[fold_metrics["candidate"].eq(candidate) & fold_metrics["split"].eq("oof")]
        summaries.append({
            "candidate": pooled.pop("model"), "folds": len(per_fold), **pooled,
            "mean_fold_auc": per_fold[auc_column].mean(),
            "fold_log_loss_sd": per_fold["log_loss"].std(),
        })
    return pd.DataFrame(summaries).sort_values("log_loss", kind="stable")
