"""Run a named development CV experiment for one xG model family."""

import argparse
import atexit
import os
from dataclasses import replace
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xg_utils import config
from xg_utils.cross_validation import CALIBRATION_GAME_FRACTION, ModelSpec, evaluate_candidates, summarize_candidates
from xg_utils.data import load_model_split
from xg_utils.features import GEOMETRY, KEYS, NUMERIC, TARGET, prepare_shots, read_shots
from xg_utils.models import QuadraticKernelFeatures, StrengthStateModel
from xg_utils.tracking import cv_tracking_table, join_segment_columns, segment_table

# Kernel SVMs stop at this many solver iterations and record that they did not converge.
# Converged fits are identical to the earlier unlimited runs. The cache only affects speed.
KERNEL_MAX_ITER = 2_000_000
KERNEL_CACHE_MB = 2000

# Boosted trees: the tree count comes from early stopping on held-out games, capped at this limit.
BOOSTING_MAX_TREES = 2000
BOOSTING_PATIENCE = 50
BOOSTING_THREADS = 8
BOOSTING_MODELS = ("xgboost", "xgboost_by_strength")

MODELS = {
    "logistic_geometry": ModelSpec(LogisticRegression(C=0.001, max_iter=1000), geometry_only=True),
    "logistic": ModelSpec(LogisticRegression(C=0.1, max_iter=1000)),
    "logistic_matched": ModelSpec(LogisticRegression(C=0.1, max_iter=1000), fit_shots=20_000),
    "gaussian_nb": ModelSpec(GaussianNB(var_smoothing=10)),
    "random_forest": ModelSpec(RandomForestClassifier(
        n_estimators=500, n_jobs=4, random_state=config.RANDOM_STATE,
    )),
    "mlp": ModelSpec(MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=config.RANDOM_STATE),
                     default_scaling="continuous", early_stopping_game_fraction=0.2),
    "linear_svm": ModelSpec(LinearSVC(C=1, max_iter=10_000, random_state=config.RANDOM_STATE),
                           fit_shots=20_000, calibration_shots=5_000),
    "rbf_svm": ModelSpec(SVC(C=4, gamma=0.125, cache_size=KERNEL_CACHE_MB, max_iter=KERNEL_MAX_ITER),
                        fit_shots=20_000, calibration_shots=5_000),
    "polynomial_svm": ModelSpec(SVC(C=1, kernel="poly", degree=2, gamma="scale", coef0=1,
                                    cache_size=KERNEL_CACHE_MB, max_iter=KERNEL_MAX_ITER),
                               fit_shots=20_000, calibration_shots=5_000),
    "polynomial_explicit_svm": ModelSpec(Pipeline([
        ("quadratic", QuadraticKernelFeatures()),
        ("svm", LinearSVC(C=0.1, class_weight="balanced", dual=False, max_iter=10_000,
                          random_state=config.RANDOM_STATE)),
    ]), calibration_shots=5_000),
}


def model_spec(name):
    if name not in BOOSTING_MODELS:
        return MODELS[name]

    # Load XGBoost's native runtime only when running a boosted model.
    from xgboost import XGBClassifier

    # No class weights: reweighting distorts the probabilities an xG model must get right.
    estimator = XGBClassifier(
        n_estimators=BOOSTING_MAX_TREES, early_stopping_rounds=BOOSTING_PATIENCE, learning_rate=0.1,
        max_depth=6, objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        n_jobs=BOOSTING_THREADS, random_state=config.RANDOM_STATE,
    )
    if name == "xgboost_by_strength":
        # Strength-state routing uses unscaled skater counts. Candidate options use estimator__ prefixes.
        estimator = StrengthStateModel(estimator)
    return ModelSpec(estimator, early_stopping=True)


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_development_cohort():
    manifest_path = config.PROCESSED_DIR / "feature_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    filename = manifest["source"]
    if filename not in [f"{config.HISTORICAL_STEM}{suffix}" for suffix in (".zip", ".csv")]:
        raise ValueError("The development cohort must use the shared historical MoneyPuck file.")
    source = config.RAW_DIR / filename
    if checksum(source) != manifest["sha256"]:
        raise ValueError("The raw historical file differs from the prepared data manifest.")
    raw = read_shots(source)
    development, _ = prepare_shots(raw.loc[raw["season"].isin(config.TRAIN_SEASONS)])
    development = development.reset_index(drop=True)
    if not development[KEYS + [TARGET]].equals(load_model_split("train", [])[KEYS + [TARGET]]):
        raise ValueError("Development shot keys or labels differ from the shared training cohort.")
    return development, {"file": filename, "sha256": manifest["sha256"]}


def parse_candidate(text):
    if text.lstrip().startswith("{"):
        try:
            return json.loads(text)
        except json.JSONDecodeError as error:
            raise argparse.ArgumentTypeError(f"Invalid candidate JSON: {error.msg}.") from error
    overrides = {}
    for token in text.split(","):
        name, equals, value = token.partition("=")
        if not name or not equals or not value or name in overrides:
            raise argparse.ArgumentTypeError("Use distinct parameter=value pairs separated by commas.")
        try:
            overrides[name] = json.loads(value)
        except json.JSONDecodeError:
            overrides[name] = value
    return overrides


def output_paths(run_id):
    prefix = f"cv_{run_id}"
    outputs = {
        "summary": config.METRICS_DIR / f"{prefix}_summary.csv",
        "folds": config.METRICS_DIR / f"{prefix}_folds.csv",
        "manifest": config.METRICS_DIR / f"{prefix}_manifest.json",
        "tracking": config.METRICS_DIR / f"{prefix}_tracking.csv",
        "segments": config.METRICS_DIR / f"{prefix}_segments.csv",
        "scores": config.PRED_DIR / f"{prefix}_scores.csv",
    }
    if any(path.exists() for path in outputs.values()):
        raise ValueError("This run ID already has outputs. Choose a new ID to keep earlier results.")
    return outputs


def acquire_run_lock(run_id):
    """Refuse to start a run ID that another process is already running.

    Two processes with the same ID would both compute the run and the second would fail at the end.
    The lock is removed when the run exits. After a crash or a killed run, delete the stale lock
    file named in the error message.
    """
    lock = config.ROOT / "02_Data" / "logs" / f"cv_{run_id}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"Run {run_id} is already in progress ({lock.relative_to(config.ROOT)} exists). "
                         "If no run is active, delete that file and retry.") from None
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    atexit.register(lambda: lock.unlink(missing_ok=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODELS, *BOOSTING_MODELS), required=True)
    parser.add_argument("--run-id", required=True, help="A new identifier for the saved experiment.")
    parser.add_argument("--protocol", choices=("grouped", "forward"), default="grouped")
    parser.add_argument("--scaling", choices=("all", "continuous", "none"),
                        help="Standardize all inputs, numeric inputs excluding flags, or no inputs. "
                             "Defaults to continuous for the MLP and all for other models.")
    parser.add_argument("--fit-shots", type=int, help="Override the fitting sample size for a sampled model.")
    parser.add_argument("--drop-feature", action="append", choices=NUMERIC, default=[],
                        help="Remove a named numeric feature for an ablation. Repeat to remove more.")
    parser.add_argument("--candidate", action="append", type=parse_candidate,
                        help="One setting as parameter=value pairs or a JSON object. Repeat for a small grid.")
    parser.add_argument("--candidates-file", type=Path,
                        help="A saved search plan from make_random_draws.py. Its draws become the candidates.")
    args = parser.parse_args()
    if args.candidate and args.candidates_file:
        parser.error("Use --candidate or --candidates-file, not both.")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.run_id):
        parser.error("--run-id must use lowercase letters, digits, hyphens or underscores.")
    spec = model_spec(args.model)
    if args.scaling is None:
        args.scaling = spec.default_scaling
    if spec.geometry_only and not set(args.drop_feature).issubset(GEOMETRY):
        parser.error("Geometry models can drop only distance or angle.")
    if spec.geometry_only and set(args.drop_feature) == set(GEOMETRY):
        parser.error("A geometry model needs at least one feature.")
    if args.fit_shots is not None:
        if spec.fit_shots is None or args.fit_shots < 2:
            parser.error("--fit-shots needs a sampled model and a positive sample size of at least two.")
        spec = replace(spec, fit_shots=args.fit_shots)
    search_plan = None
    if args.candidates_file:
        search_plan = {"file": args.candidates_file.resolve().relative_to(config.ROOT).as_posix(),
                       "sha256": checksum(args.candidates_file)}
        candidates = json.loads(args.candidates_file.read_text(encoding="utf-8"))["candidates"]
    else:
        candidates = {f"candidate_{i}": params for i, params in enumerate(args.candidate or [{}], start=1)}
    allowed = spec.estimator.get_params()
    for params in candidates.values():
        if params.keys() - allowed.keys():
            parser.error(f"Unsupported settings for {args.model}: {sorted(params.keys() - allowed.keys())}")
        if params.get("probability"):
            parser.error("Calibrated SVMs use the separate game-held calibration cohort.")
    outputs = output_paths(args.run_id)
    acquire_run_lock(args.run_id)
    shots, source = load_development_cohort()
    with threadpool_limits(limits=4):
        folds, scores, cohorts = evaluate_candidates(
            shots, spec, candidates, args.protocol, args.scaling, args.drop_feature
        )
    summary = summarize_candidates(shots, scores, folds, args.protocol)
    tracking = cv_tracking_table(shots, scores, folds)
    oof = join_segment_columns(scores.loc[scores["split"].eq("oof")], shots)
    segments = pd.concat([
        segment_table(rows.reset_index(drop=True), {candidate: rows["pred"].to_numpy()})
        for candidate, rows in oof.groupby("candidate", sort=False)
    ], ignore_index=True)

    path = Path(__file__).resolve()
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=config.ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    code = [path, *(config.ROOT / "xg_utils" / name for name in (
        "config.py", "cross_validation.py", "data.py", "features.py", "metrics.py", "models.py",
        "svm_diagnostics.py", "tracking.py",
    ))]
    manifest = {
        "command": ["python", path.relative_to(config.ROOT).as_posix(), *sys.argv[1:]],
        "git_head_at_run": revision,
        "code_sha256": {item.relative_to(config.ROOT).as_posix(): checksum(item) for item in code},
        "source": source,
        "development_seasons": config.TRAIN_SEASONS,
        "seed": config.RANDOM_STATE,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl",
                                                          "xgboost")},
        "model": args.model,
        "protocol": args.protocol,
        "scaling": args.scaling,
        "dropped_features": args.drop_feature,
        "fit_shots_per_fold": spec.fit_shots,
        "calibration_shots_per_fold": spec.calibration_shots,
        "reserved_calibration_game_fraction": (
            CALIBRATION_GAME_FRACTION if spec.fit_shots is not None or spec.calibration_shots is not None else None
        ),
        "early_stopping_game_fraction": (
            CALIBRATION_GAME_FRACTION if spec.early_stopping else spec.early_stopping_game_fraction
        ),
        "search_plan": search_plan,
        "candidates": {name: {**allowed, **params} for name, params in candidates.items()},
        "folds": cohorts,
    }
    for output in outputs.values():
        output.parent.mkdir(parents=True, exist_ok=True)
    for name, frame in (("scores", scores), ("folds", folds), ("summary", summary),
                        ("tracking", tracking), ("segments", segments)):
        frame.to_csv(outputs[name], mode="x", index=False, float_format="%.8f" if name != "scores" else None)
    manifest["scores_sha256"] = checksum(outputs["scores"])
    with outputs["manifest"].open("x", encoding="utf-8") as stream:
        # default=str records nested estimators (e.g. inside StrengthStateModel) by their settings.
        json.dump(manifest, stream, indent=2, default=str)
        stream.write("\n")
    print(summary.to_string(index=False))
    print(tracking[["candidate", "log_loss_skill", "calibration_slope", "fit_minus_oof_auc", "flags"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
