"""Replay the initial winning RBF run and save scores across all historical cohorts."""

from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SCRIPT_PATH = Path(__file__).resolve()
sys.path[:0] = [str(SCRIPT_PATH.parents[3]), str(SCRIPT_PATH.parents[1])]
from svm_experiments.probe_svm_higher_gamma import PREFIX as GAMMA_PREFIX, sha256
from svm_experiments.tune_svm import training_samples
from xg_utils import config
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import GAME_KEYS, KEYS, TARGET
from xg_utils.svm_diagnostics import score_svm_cohort

PREFIX = "svm_rbf_generalization"


def main():
    prior_path = config.METRICS_DIR / f"{GAMMA_PREFIX}_manifest.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    for name, expected in prior["prepared_sha256"].items():
        if sha256(config.PROCESSED_DIR / name) != expected:
            raise ValueError(f"{name} differs from the recorded RBF fitting inputs.")

    columns = load_feature_columns()
    train = load_model_split("train", columns)
    val = load_model_split("val", columns)
    fit, calibration = training_samples(train)
    sample_path = config.ROOT / prior["samples"]["ordered_keys_file"]
    expected_samples = pd.read_csv(sample_path)
    samples = pd.concat([
        fit[KEYS].assign(sample="fit"), calibration[KEYS].assign(sample="calibration")
    ], ignore_index=True)
    if sha256(sample_path) != prior["samples"]["sha256"] or not expected_samples.equals(samples):
        raise ValueError("Fitting or calibration shot keys differ from the original RBF run.")
    if pd.MultiIndex.from_frame(fit[GAME_KEYS]).isin(pd.MultiIndex.from_frame(calibration[GAME_KEYS])).any():
        raise ValueError("Fitting and calibration games overlap.")

    trials_path = config.METRICS_DIR / "svm_val_trials.csv"
    trials = pd.read_csv(trials_path)
    initial, = trials.loc[trials["selected"]].itertuples(index=False)
    prediction_path = config.PRED_DIR / "svm_val.csv"
    original = pd.read_csv(prediction_path, float_precision="round_trip")
    if not original[KEYS].equals(val[KEYS]):
        raise ValueError("The original validation prediction keys differ from the prepared cohort.")

    scaler = StandardScaler().fit(fit[columns])
    fit_x, cal_x, val_x = (scaler.transform(shots[columns]) for shots in (fit, calibration, val))
    started = perf_counter()
    model = SVC(C=initial.C, gamma=initial.gamma, kernel="rbf", cache_size=512).fit(fit_x, fit[TARGET])
    if model.fit_status_ != 0 or len(model.support_) != initial.support_vectors:
        raise RuntimeError("The replay did not reproduce the original RBF support-vector count.")
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
    calibrated.fit(cal_x, calibration[TARGET])

    scores, summary = [], []
    for split, shots, matrix in (
        ("fit", fit, fit_x), ("calibration", calibration, cal_x), ("validation", val, val_x)
    ):
        margins = model.decision_function(matrix)
        probabilities = calibrated.predict_proba(matrix)[:, 1]
        rows, metrics = score_svm_cohort(shots, split, margins, probabilities)
        scores.append(rows)
        summary.append(metrics)
        print(f"{split}: raw AUC {metrics['raw_margin_auc']:.6f}, "
              f"calibrated AUC {metrics['calibrated_auc']:.6f}", flush=True)
    elapsed = perf_counter() - started
    max_difference = float(np.abs(probabilities - original["pred"].to_numpy()).max())
    if max_difference > 1e-12:
        raise ValueError(f"Replayed validation probabilities differ from the original by {max_difference:g}.")

    scores_path = config.PRED_DIR / f"{PREFIX}_scores.csv"
    pd.concat(scores, ignore_index=True).to_csv(scores_path, index=False)
    metrics = pd.DataFrame(summary)
    metrics.to_csv(config.METRICS_DIR / f"{PREFIX}_metrics.csv", index=False, float_format="%.8f")

    path = Path(__file__).resolve()
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=config.ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    inputs = [prior_path, sample_path, trials_path, prediction_path]
    code = [path, path.with_name("test_svm_higher_gamma.py"), path.with_name("tune_svm.py")]
    code += [config.ROOT / "xg_utils" / name for name in (
        "config.py", "data.py", "features.py", "metrics.py", "svm_diagnostics.py"
    )]
    manifest = {
        "command": f"python {path.relative_to(config.ROOT).as_posix()}",
        "git_head_at_run": revision,
        "code_sha256": {item.relative_to(config.ROOT).as_posix(): sha256(item) for item in code},
        "inputs_sha256": {item.relative_to(config.ROOT).as_posix(): sha256(item) for item in inputs},
        "historical_source": prior["historical_source"],
        "prepared_sha256": prior["prepared_sha256"],
        "samples": prior["samples"],
        "seed": config.RANDOM_STATE,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"
        )},
        "model": model.get_params(),
        "calibration": "sigmoid on the original calibration sample",
        "max_abs_validation_probability_difference": max_difference,
        "scores_sha256": sha256(scores_path),
        "elapsed_seconds": elapsed,
    }
    (config.METRICS_DIR / f"{PREFIX}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
