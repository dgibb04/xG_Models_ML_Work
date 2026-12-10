"""Compare one calibrated LinearSVC with matched logistic and the original RBF SVM."""

from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

SCRIPT_PATH = Path(__file__).resolve()
sys.path[:0] = [str(SCRIPT_PATH.parents[3]), str(SCRIPT_PATH.parents[1])]
from svm_experiments.probe_svm_higher_gamma import INITIAL, MATCHED, PREFIX as PRIOR_PREFIX, aligned_predictions, sha256
from svm_experiments.tune_svm import training_samples
from xg_utils import config
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import GAME_KEYS, KEYS, TARGET
from xg_utils.metrics import evaluate, paired_game_intervals

PREFIX = "svm_linear_probe"
LINEAR = "linear_svm"


def main():
    prior_manifest_path = config.METRICS_DIR / f"{PRIOR_PREFIX}_manifest.json"
    prior_manifest = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
    for name, expected in prior_manifest["prepared_sha256"].items():
        if sha256(config.PROCESSED_DIR / name) != expected:
            raise ValueError(f"{name} differs from the matched-sample logistic run.")

    columns = load_feature_columns()
    train = load_model_split("train", columns)
    val = load_model_split("val", columns)
    fit, calibration = training_samples(train)
    sample_path = config.ROOT / prior_manifest["samples"]["ordered_keys_file"]
    saved_samples = pd.read_csv(sample_path)
    expected_samples = pd.concat([
        fit[KEYS].assign(sample="fit"), calibration[KEYS].assign(sample="calibration")
    ], ignore_index=True)
    if sha256(sample_path) != prior_manifest["samples"]["sha256"] or not saved_samples.equals(expected_samples):
        raise ValueError("Fitting or calibration shot keys differ from the prior experiment.")
    if pd.MultiIndex.from_frame(fit[GAME_KEYS]).isin(pd.MultiIndex.from_frame(calibration[GAME_KEYS])).any():
        raise ValueError("Fitting and calibration games overlap.")

    matched_path = config.PRED_DIR / f"{PRIOR_PREFIX}_predictions.csv"
    matched = pd.read_csv(matched_path, usecols=KEYS + [MATCHED], float_precision="round_trip")
    matched = val[KEYS].merge(matched, on=KEYS, how="left", sort=False, validate="one_to_one")[MATCHED]
    predictions = pd.DataFrame({MATCHED: matched, INITIAL: aligned_predictions(val, "svm")})
    prior_trials_path = config.METRICS_DIR / f"{PRIOR_PREFIX}_trials.csv"
    prior_trials = pd.read_csv(prior_trials_path).set_index("model")
    for name in predictions:
        if abs(evaluate(val[TARGET], predictions[name])["log_loss"] - prior_trials.loc[name, "log_loss"]) > 1e-8:
            raise ValueError(f"{name} predictions differ from the prior experiment.")

    scaler = StandardScaler().fit(fit[columns])
    fit_x, cal_x, val_x = (scaler.transform(shots[columns]) for shots in (fit, calibration, val))
    with threadpool_limits(limits=4):
        started = perf_counter()
        model = LinearSVC(C=1.0, random_state=config.RANDOM_STATE, max_iter=10_000).fit(fit_x, fit[TARGET])
        if model.n_iter_ >= model.max_iter:
            raise RuntimeError("LinearSVC did not converge.")
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
        calibrated.fit(cal_x, calibration[TARGET])
        predictions[LINEAR] = calibrated.predict_proba(val_x)[:, 1]
        elapsed = perf_counter() - started

    trials = pd.DataFrame([evaluate(val[TARGET], predictions[name], name) for name in predictions]).set_index("model")
    for reference in (MATCHED, INITIAL):
        trials[f"delta_vs_{reference}"] = trials["log_loss"] - trials.loc[reference, "log_loss"]
        bounds = paired_game_intervals(val, predictions, reference)
        trials = trials.join(bounds.add_suffix(f"_vs_{reference}"))
    ids = val[KEYS].assign(pred=predictions[LINEAR])
    ids.to_csv(config.PRED_DIR / f"{PREFIX}_predictions.csv", index=False)
    trials.to_csv(config.METRICS_DIR / f"{PREFIX}_trials.csv", float_format="%.8f")

    path = Path(__file__).resolve()
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=config.ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    inputs = [prior_manifest_path, prior_trials_path, matched_path, config.PRED_DIR / "svm_val.csv", sample_path]
    code = [
        path, path.with_name("test_svm_higher_gamma.py"), path.with_name("tune_svm.py"),
        *(config.ROOT / "xg_utils" / name for name in ("config.py", "data.py", "features.py", "metrics.py")),
    ]
    manifest = {
        "command": f"python {path.relative_to(config.ROOT).as_posix()}",
        "git_head_at_run": revision,
        "code_sha256": {item.relative_to(config.ROOT).as_posix(): sha256(item) for item in code},
        "inputs_sha256": {item.relative_to(config.ROOT).as_posix(): sha256(item) for item in inputs},
        "historical_source": prior_manifest["historical_source"],
        "prepared_sha256": prior_manifest["prepared_sha256"],
        "samples": prior_manifest["samples"],
        "seed": config.RANDOM_STATE,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"
        )},
        "model": model.get_params(),
        "calibration": "sigmoid on the original calibration sample",
        "iterations": int(model.n_iter_),
        "fit_calibrate_score_seconds": elapsed,
    }
    (config.METRICS_DIR / f"{PREFIX}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(trials.to_string())
    print(f"Linear SVM fit, calibration, and scoring took {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
