"""Fit linear SVM on every outer-training shot and calibrate on inner out-of-fold scores."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import sys

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

SCRIPT_PATH = Path(__file__).resolve()
sys.path[:0] = [str(SCRIPT_PATH.parents[3]), str(SCRIPT_PATH.parents[1])]
from development.cross_validate import checksum, load_development_cohort, output_paths
from xg_utils import config
from xg_utils.cross_validation import (
    N_FOLDS, assert_disjoint_games, fold_features, game_groups, make_folds, summarize_candidates,
)
from xg_utils.features import KEYS, TARGET
from xg_utils.svm_diagnostics import score_svm_cohort

CANDIDATE = "linear_full_c1"
REFERENCE = "cv_logistic_reference_manifest.json"


class StoredMargins(ClassifierMixin, BaseEstimator):
    """Expose already-computed margins to sklearn's sigmoid calibrator."""

    def fit(self, margins, target):
        self.classes_ = np.unique(target)
        return self

    def decision_function(self, margins):
        return np.asarray(margins)[:, 0]

    def predict(self, margins):
        positive = self.decision_function(margins) >= 0
        return self.classes_[positive.astype(int)]


def fit_svm(features, target):
    model = LinearSVC(C=1, max_iter=10_000, random_state=config.RANDOM_STATE).fit(features, target)
    if model.n_iter_ >= model.max_iter:
        raise RuntimeError("Linear SVM did not converge.")
    return model


def ordered_keys_hash(shots):
    from hashlib import sha256

    return sha256(shots[KEYS].to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def calibration_margins(outer_fit, fold):
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE + fold)
    margins = np.full(len(outer_fit), np.nan)
    partitions = []
    for inner_fit, inner_score in splitter.split(outer_fit, outer_fit[TARGET], game_groups(outer_fit)):
        fit, score = outer_fit.iloc[inner_fit], outer_fit.iloc[inner_score]
        cohorts = {"fit": fit, "calibration": score}
        assert_disjoint_games(cohorts)
        frames = fold_features(fit, cohorts, geometry_only=False, scaling="all")
        model = fit_svm(frames["fit"], fit[TARGET])
        if np.isfinite(margins[inner_score]).any():
            raise ValueError("A calibration shot was assigned to more than one inner fold.")
        margins[inner_score] = model.decision_function(frames["calibration"])
        partitions.append({role: ordered_keys_hash(rows) for role, rows in cohorts.items()})
    if not np.isfinite(margins).all():
        raise ValueError("Some outer-training shots did not receive an out-of-fold calibration margin.")
    return margins, partitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.run_id):
        parser.error("--run-id must use lowercase letters, digits, hyphens or underscores.")
    paths = output_paths(args.run_id)
    reference_path = config.METRICS_DIR / REFERENCE
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    shots, source = load_development_cohort()

    metrics, scores, fold_info = [], [], []
    with threadpool_limits(limits=4):
        folds = make_folds(shots, "grouped")
        for fold, ((fit_idx, test_idx), benchmark) in enumerate(zip(folds, reference["folds"], strict=True), 1):
            fit, assess = shots.iloc[fit_idx], shots.iloc[test_idx]
            roles = {"fit": fit, "oof": assess}
            assert_disjoint_games(roles)
            hashes = {role: ordered_keys_hash(rows) for role, rows in roles.items()}
            if any(digest != benchmark["cohorts"][role]["ordered_keys_sha256"]
                   for role, digest in hashes.items()):
                raise ValueError("Outer fitting or assessment shots differ from full-cohort logistic.")

            margin, partitions = calibration_margins(fit, fold)
            margin_x = margin.reshape(-1, 1)
            calibrator = CalibratedClassifierCV(FrozenEstimator(StoredMargins().fit(margin_x, fit[TARGET])),
                                                method="sigmoid")
            calibrator.fit(margin_x, fit[TARGET])
            frames = fold_features(fit, roles, geometry_only=False, scaling="all")
            model = fit_svm(frames["fit"], fit[TARGET])
            for role, rows, raw in (
                ("fit", fit, model.decision_function(frames["fit"])),
                ("calibration_oof", fit, margin),
                ("oof", assess, model.decision_function(frames["oof"])),
            ):
                prob = calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
                detail, summary = score_svm_cohort(rows, role, raw, prob)
                scores.append(detail.rename(columns={"calibrated_xg": "pred"}).assign(candidate=CANDIDATE, fold=fold))
                metrics.append({"candidate": CANDIDATE, "fold": fold, **summary})
            fold_info.append({"fold": fold, "outer_ordered_keys_sha256": hashes,
                              "fit_shots": len(fit), "assessment_shots": len(assess),
                              "inner_ordered_keys_sha256": partitions})
            print(f"Fold {fold}: fitted on {len(fit):,} shots and assessed {len(assess):,}.", flush=True)

    scores, metrics = pd.concat(scores, ignore_index=True), pd.DataFrame(metrics)
    summary = summarize_candidates(shots, scores, metrics, "grouped")
    for name, frame in (("scores", scores), ("folds", metrics), ("summary", summary)):
        frame.to_csv(paths[name], mode="x", index=False, float_format=None if name == "scores" else "%.8f")
    file = Path(__file__).resolve()
    code = [file, file.with_name("cross_validate.py"), *(config.ROOT / "xg_utils" / name for name in (
        "config.py", "cross_validation.py", "data.py", "features.py", "metrics.py", "svm_diagnostics.py"
    ))]
    manifest = {
        "command": ["python", file.relative_to(config.ROOT).as_posix(), *sys.argv[1:]],
        "code_sha256": {path.relative_to(config.ROOT).as_posix(): checksum(path) for path in code},
        "source": source,
        "development_seasons": config.TRAIN_SEASONS,
        "seed": config.RANDOM_STATE,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl")},
        "model": {"name": "LinearSVC", "C": 1, "max_iter": 10_000},
        "calibration": "sigmoid on five inner game-grouped out-of-fold margins",
        "fitting_reference": str(reference_path.relative_to(config.ROOT).as_posix()),
        "reference_sha256": checksum(reference_path),
        "folds": fold_info,
        "scores_sha256": checksum(paths["scores"]),
    }
    with paths["manifest"].open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
