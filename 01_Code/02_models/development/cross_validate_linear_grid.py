"""Compare full-data linear SVM settings on the reference game's folds."""

import argparse
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

SCRIPT_PATH = Path(__file__).resolve()
sys.path[:0] = [str(SCRIPT_PATH.parents[3]), str(SCRIPT_PATH.parents[1])]
from development.cross_validate import checksum, load_development_cohort, output_paths
from development.cross_validate_linear_full import StoredMargins, ordered_keys_hash
from xg_utils import config
from xg_utils.cross_validation import (
    N_FOLDS, assert_disjoint_games, fold_features, game_groups, make_folds, summarize_candidates,
)
from xg_utils.features import TARGET
from xg_utils.svm_diagnostics import score_svm_cohort

REFERENCE = "cv_linear_full_reference"


def fit_model(frames, target, strength):
    model = LinearSVC(C=strength, max_iter=10_000, random_state=config.RANDOM_STATE)
    model.fit(frames, target)
    if model.n_iter_ >= model.max_iter:
        raise RuntimeError(f"Linear SVM did not converge at C={strength:g}.")
    return model


def calibration_margins(fit, fold, candidates, reference):
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE + fold)
    scores = {name: np.full(len(fit), np.nan) for name in candidates}
    inner_splits = splitter.split(fit, fit[TARGET], game_groups(fit))
    for (fit_idx, score_idx), expected in zip(inner_splits, reference, strict=True):
        inner = {"fit": fit.iloc[fit_idx], "calibration": fit.iloc[score_idx]}
        assert_disjoint_games(inner)
        if {role: ordered_keys_hash(rows) for role, rows in inner.items()} != expected:
            raise ValueError("Calibration games differ from the C=1 reference.")
        frames = fold_features(inner["fit"], inner, geometry_only=False, scaling="all")
        for name, strength in candidates.items():
            model = fit_model(frames["fit"], inner["fit"][TARGET], strength)
            if np.isfinite(scores[name][score_idx]).any():
                raise ValueError("A calibration shot was assigned to more than one inner fold.")
            scores[name][score_idx] = model.decision_function(frames["calibration"])
    if not all(np.isfinite(margin).all() for margin in scores.values()):
        raise ValueError("Some fitting shots did not receive an out-of-fold calibration margin.")
    return scores


def run_grid(shots, candidates, reference, stream):
    metrics, assessments = [], []
    for fold, ((fit_idx, assess_idx), expected) in enumerate(
        zip(make_folds(shots, "grouped"), reference["folds"], strict=True), start=1
    ):
        started = perf_counter()
        fit, assess = shots.iloc[fit_idx], shots.iloc[assess_idx]
        cohorts = {"fit": fit, "oof": assess}
        assert_disjoint_games(cohorts)
        if {role: ordered_keys_hash(rows) for role, rows in cohorts.items()} != expected["outer_ordered_keys_sha256"]:
            raise ValueError("Outer training or assessment shots differ from the C=1 reference.")
        margins = calibration_margins(fit, fold, candidates, expected["inner_ordered_keys_sha256"])
        frames = fold_features(fit, cohorts, geometry_only=False, scaling="all")
        fold_losses = []
        for name, strength in candidates.items():
            margin_x = margins[name].reshape(-1, 1)
            calibrator = CalibratedClassifierCV(
                FrozenEstimator(StoredMargins().fit(margin_x, fit[TARGET])), method="sigmoid"
            ).fit(margin_x, fit[TARGET])
            model = fit_model(frames["fit"], fit[TARGET], strength)
            for role, rows, raw in (
                ("fit", fit, model.decision_function(frames["fit"])),
                ("calibration_oof", fit, margins[name]),
                ("oof", assess, model.decision_function(frames["oof"])),
            ):
                prob = calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
                detail, summary = score_svm_cohort(rows, role, raw, prob)
                detail = detail.rename(columns={"calibrated_xg": "pred"}).assign(candidate=name, fold=fold)
                detail.to_csv(stream, index=False, header=not metrics)
                metrics.append({"candidate": name, "C": strength, "fold": fold, **summary})
                if role == "oof":
                    assessments.append(detail)
                    fold_losses.append(f"C={strength:g}: {summary['log_loss']:.6f}")
        print(f"Fold {fold} in {perf_counter() - started:.1f}s | {', '.join(fold_losses)}", flush=True)
    return pd.DataFrame(metrics), pd.concat(assessments, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="linear_full_c_grid")
    parser.add_argument("--c", nargs="+", type=float, default=[0.001, 0.01, 0.1],
                        help="Positive C values. C=1 is included from the reference run.")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.run_id):
        parser.error("--run-id must use lowercase letters, digits, hyphens or underscores.")
    if len(set(args.c)) != len(args.c) or any(not np.isfinite(c) or c <= 0 or c == 1 for c in args.c):
        parser.error("Provide distinct, finite, positive C values other than the saved C=1 reference.")
    candidates = {f"linear_full_c{value:g}": value for value in args.c}
    paths = output_paths(args.run_id)
    paths["scores"] = config.PROCESSED_DIR / "experiments" / f"cv_{args.run_id}_scores.csv.gz"
    if paths["scores"].exists():
        raise ValueError("Scores already exist for this run ID.")
    reference_path = config.METRICS_DIR / f"{REFERENCE}_manifest.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    reference_summary_path = config.METRICS_DIR / f"{REFERENCE}_summary.csv"
    reference_summary = pd.read_csv(reference_summary_path).assign(C=1.0)
    started = perf_counter()
    shots, source = load_development_cohort()
    paths["scores"].parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=paths["scores"].parent) as temporary:
        scratch = Path(temporary) / "scores.csv.gz"
        with gzip.open(scratch, "wt", encoding="utf-8", newline="", compresslevel=1) as stream:
            with threadpool_limits(limits=4):
                folds, assessments = run_grid(shots, candidates, reference, stream)
        summary = summarize_candidates(shots, assessments, folds, "grouped")
        summary.insert(1, "C", summary["candidate"].map(candidates))
        summary = pd.concat([summary, reference_summary], ignore_index=True).sort_values("log_loss", kind="stable")
        summary["selected"] = summary["log_loss"].eq(summary["log_loss"].min())
        with scratch.open("rb") as source_file, paths["scores"].open("xb") as target_file:
            shutil.copyfileobj(source_file, target_file)

    folds.to_csv(paths["folds"], mode="x", index=False, float_format="%.8f")
    summary.to_csv(paths["summary"], mode="x", index=False, float_format="%.8f")
    path = Path(__file__).resolve()
    code = [path, path.with_name("cross_validate.py"), path.with_name("cross_validate_linear_full.py"),
            *(config.ROOT / "xg_utils" / name for name in (
                "config.py", "cross_validation.py", "data.py", "features.py", "metrics.py", "svm_diagnostics.py"
            ))]
    manifest = {
        "command": ["python", path.relative_to(config.ROOT).as_posix(), *sys.argv[1:]],
        "code_sha256": {item.relative_to(config.ROOT).as_posix(): checksum(item) for item in code},
        "source": source,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl")},
        "seed": config.RANDOM_STATE,
        "candidates": candidates,
        "reference_sha256": {item.relative_to(config.ROOT).as_posix(): checksum(item)
                             for item in (reference_path, reference_summary_path)},
        "calibration": reference["calibration"],
        "scores_file": paths["scores"].relative_to(config.ROOT).as_posix(),
        "scores_sha256": checksum(paths["scores"]),
        "elapsed_seconds": perf_counter() - started,
    }
    with paths["manifest"].open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(summary.to_string(index=False))
    print(f"Grid wall time: {manifest['elapsed_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
