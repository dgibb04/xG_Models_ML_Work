"""Score the locked SVMs and XGBoost on the shared 2025–26 validation season."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from threadpoolctl import threadpool_limits

SCRIPT_PATH = Path(__file__).resolve()
sys.path[:0] = [str(SCRIPT_PATH.parents[3]), str(SCRIPT_PATH.parents[1])]
from development.cross_validate import checksum, load_development_cohort, model_spec
from development.cross_validate_linear_full import StoredMargins, calibration_margins, fit_svm
from scoring.score_mlp import save_outputs
from xg_utils import config
from xg_utils.cross_validation import (
    assert_disjoint_games, cohort_fingerprints, fit_and_check_convergence,
    fitting_cohorts, fold_features, split_games,
)
from xg_utils.data import load_model_split
from xg_utils.features import KEYS, TARGET, prepare_shots, read_shots
from xg_utils.metrics import evaluate
from xg_utils.tracking import segment_table, tracking_metrics


LOCKED_RUNS = {
    "xgboost": "xgb_unscaled",
    "polynomial_explicit_svm": "poly_explicit_full_overnight",
    "linear_full_svm": "linear_full_reference",
    "rbf_svm": "rbf_100k_after_restart",
}


def load_validation(source):
    raw = read_shots(config.RAW_DIR / source["file"])
    validation, _ = prepare_shots(raw.loc[raw["season"].isin(config.VAL_SEASONS)])
    validation = validation.reset_index(drop=True)
    if not validation[KEYS + [TARGET]].equals(load_model_split("val", [])[KEYS + [TARGET]]):
        raise ValueError("Validation shot keys or labels differ from the shared 2025–26 cohort.")
    return validation


def fit_linear(development, validation):
    cohorts = {"fit": development, "validation": validation}
    assert_disjoint_games(cohorts)
    margins, partitions = calibration_margins(development, fold=0)
    margin_column = margins.reshape(-1, 1)
    target = development[TARGET]
    calibrator = CalibratedClassifierCV(
        FrozenEstimator(StoredMargins().fit(margin_column, target)), method="sigmoid",
    ).fit(margin_column, target)
    frames = fold_features(development, cohorts, geometry_only=False, scaling="all")
    model = fit_svm(frames["fit"], target)
    result = model.decision_function(frames["validation"]).reshape(-1, 1)
    return calibrator.predict_proba(result)[:, 1], cohorts, {
        "converged": True, "calibration_folds": partitions,
    }


def fit_locked(name, locked, development, validation):
    if name == "linear_full_svm":
        return fit_linear(development, validation)
    spec = model_spec(name)
    parameters = locked["candidates"]["candidate_1"]
    if name == "polynomial_explicit_svm":
        # The manifest stores the pipeline objects as repr strings and their settings separately.
        parameters = {key: value for key, value in parameters.items() if "__" in key}
    estimator = spec.estimator.set_params(**parameters)
    fit_params = {}
    if spec.early_stopping:
        fit, stopping = split_games(development, locked["early_stopping_game_fraction"], config.RANDOM_STATE)
        cohorts = {"fit": fit, "early_stop": stopping, "validation": validation}
    else:
        spec = replace(spec, fit_shots=locked["fit_shots_per_fold"],
                       calibration_shots=locked["calibration_shots_per_fold"])
        fit, calibration = fitting_cohorts(development, spec, config.RANDOM_STATE)
        cohorts = {"fit": fit, "calibration": calibration, "validation": validation}
    assert_disjoint_games(cohorts)
    frames = fold_features(fit, cohorts, spec.geometry_only, locked["scaling"], locked["dropped_features"])
    if spec.early_stopping:
        fit_params = {"eval_set": [(frames["early_stop"], stopping[TARGET])], "verbose": False}
    print(f"{name}: fitting on {len(fit):,} development shots.", flush=True)
    model, training = fit_and_check_convergence(estimator, frames["fit"], fit[TARGET], **fit_params)
    if not training["converged"]:
        raise RuntimeError(f"{name} did not converge with the locked settings.")
    if not spec.early_stopping:
        model = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(
            frames["calibration"], calibration[TARGET],
        )
    print(f"{name}: scoring {len(validation):,} validation shots.", flush=True)
    return model.predict_proba(frames["validation"])[:, 1], cohorts, training


def score(name, development, validation, source):
    output = config.PRED_DIR / f"{name}_val.csv"
    record_path = config.METRICS_DIR / f"stage5_{name}_manifest.json"
    if output.exists() or record_path.exists():
        raise FileExistsError(f"Stage 5 output already exists for {name}.")
    manifest = config.METRICS_DIR / f"cv_{LOCKED_RUNS[name]}_manifest.json"
    locked = json.loads(manifest.read_text(encoding="utf-8"))
    if locked["source"] != source or locked["seed"] != config.RANDOM_STATE:
        raise ValueError(f"Historical source or seed differs from the lock in {manifest.name}.")

    started = perf_counter()
    with threadpool_limits(limits=4):
        probability, cohorts, training = fit_locked(name, locked, development, validation)
    if probability.shape != (len(validation),) or not (np.isfinite(probability) & (probability >= 0)
                                                       & (probability <= 1)).all():
        raise ValueError(f"{name} produced invalid validation probabilities.")
    predictions = validation[KEYS].assign(pred=probability)
    metrics = evaluate(validation[TARGET], probability, name)
    metrics.update(tracking_metrics(validation[TARGET], probability, development[TARGET].mean()))
    segments = segment_table(validation, {name: probability})
    record = {
        "locked_manifest": manifest.name,
        "locked_manifest_sha256": checksum(manifest),
        "scoring_script_sha256": checksum(Path(__file__)),
        "source": source,
        "split_seed": config.RANDOM_STATE,
        "cohorts": cohort_fingerprints(cohorts),
        "training": training,
        "metrics": metrics,
        "segments": json.loads(segments.to_json(orient="records", double_precision=15)),
        "elapsed_seconds": perf_counter() - started,
    }
    save_outputs(predictions, record, output, record_path)
    print(f"{name}: log loss {metrics['log_loss']:.5f}, AUC {metrics['auc']:.5f}, "
          f"calibration slope {metrics['calibration_slope']:.3f}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=LOCKED_RUNS, default=list(LOCKED_RUNS))
    args = parser.parse_args()
    development, source = load_development_cohort()
    validation = load_validation(source)
    for name in dict.fromkeys(args.models):
        score(name, development, validation, source)


if __name__ == "__main__":
    main()
