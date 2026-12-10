"""Test one degree-2 polynomial SVM against the matched linear models."""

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
from sklearn.svm import SVC

SCRIPT_PATH = Path(__file__).resolve()
sys.path[:0] = [str(SCRIPT_PATH.parents[3]), str(SCRIPT_PATH.parents[1])]
from svm_experiments.probe_svm_higher_gamma import MATCHED, PREFIX as GAMMA_PREFIX, sha256
from svm_experiments.probe_svm_linear import LINEAR, PREFIX as LINEAR_PREFIX
from svm_experiments.tune_svm import training_samples
from xg_utils import config
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import GAME_KEYS, KEYS, TARGET
from xg_utils.metrics import evaluate, paired_game_intervals

PREFIX = "svm_polynomial_probe"
POLYNOMIAL = "polynomial_svm_degree_2"


def main():
    linear_manifest_path = config.METRICS_DIR / f"{LINEAR_PREFIX}_manifest.json"
    linear_manifest = json.loads(linear_manifest_path.read_text(encoding="utf-8"))
    for name, expected in linear_manifest["prepared_sha256"].items():
        if sha256(config.PROCESSED_DIR / name) != expected:
            raise ValueError(f"{name} differs from the linear SVM run.")

    columns = load_feature_columns()
    train = load_model_split("train", columns)
    val = load_model_split("val", columns)
    fit, calibration = training_samples(train)
    sample_path = config.ROOT / linear_manifest["samples"]["ordered_keys_file"]
    saved_samples = pd.read_csv(sample_path)
    current_samples = pd.concat([
        fit[KEYS].assign(sample="fit"), calibration[KEYS].assign(sample="calibration")
    ], ignore_index=True)
    if sha256(sample_path) != linear_manifest["samples"]["sha256"] or not saved_samples.equals(current_samples):
        raise ValueError("Fitting or calibration shot keys differ from the linear SVM run.")
    if pd.MultiIndex.from_frame(fit[GAME_KEYS]).isin(pd.MultiIndex.from_frame(calibration[GAME_KEYS])).any():
        raise ValueError("Fitting and calibration games overlap.")

    references = {
        MATCHED: (config.PRED_DIR / f"{GAMMA_PREFIX}_predictions.csv", MATCHED),
        LINEAR: (config.PRED_DIR / f"{LINEAR_PREFIX}_predictions.csv", "pred"),
    }
    linear_trials_path = config.METRICS_DIR / f"{LINEAR_PREFIX}_trials.csv"
    prior_trials = pd.read_csv(linear_trials_path).set_index("model")
    predictions = pd.DataFrame(index=val.index)
    for name, (path, column) in references.items():
        saved = pd.read_csv(path, usecols=KEYS + [column], float_precision="round_trip")
        aligned = val[KEYS].merge(saved, on=KEYS, how="left", sort=False, validate="one_to_one")[column]
        if len(saved) != len(val) or not aligned.between(0, 1).all():
            raise ValueError(f"{name} predictions must cover exactly the validation shots.")
        if abs(evaluate(val[TARGET], aligned)["log_loss"] - prior_trials.loc[name, "log_loss"]) > 1e-8:
            raise ValueError(f"{name} predictions differ from the prior experiment.")
        predictions[name] = aligned

    scaler = StandardScaler().fit(fit[columns])
    fit_x, cal_x, val_x = (scaler.transform(shots[columns]) for shots in (fit, calibration, val))
    started = perf_counter()
    model = SVC(kernel="poly", degree=2, C=1.0, gamma="scale", coef0=1.0, cache_size=512)
    model.fit(fit_x, fit[TARGET])
    if model.fit_status_ != 0:
        raise RuntimeError("Polynomial SVM did not converge.")
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
    calibrated.fit(cal_x, calibration[TARGET])
    predictions[POLYNOMIAL] = calibrated.predict_proba(val_x)[:, 1]
    elapsed = perf_counter() - started
    print(f"Polynomial SVM fit, calibration, and scoring took {elapsed:.2f}s.", flush=True)

    trials = pd.DataFrame([evaluate(val[TARGET], predictions[name], name) for name in predictions]).set_index("model")
    for reference in (LINEAR, MATCHED):
        trials[f"delta_vs_{reference}"] = trials["log_loss"] - trials.loc[reference, "log_loss"]
        bounds = paired_game_intervals(val, predictions, reference)
        trials = trials.join(bounds.add_suffix(f"_vs_{reference}"))
    val[KEYS].assign(pred=predictions[POLYNOMIAL]).to_csv(
        config.PRED_DIR / f"{PREFIX}_predictions.csv", index=False
    )
    trials.to_csv(config.METRICS_DIR / f"{PREFIX}_trials.csv", float_format="%.8f")

    path = Path(__file__).resolve()
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=config.ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    inputs = [linear_manifest_path, linear_trials_path, sample_path, *(file for file, _ in references.values())]
    code = [path, *(path.with_name(name) for name in (
        "test_svm_linear.py", "test_svm_higher_gamma.py", "tune_svm.py"
    )), *(config.ROOT / "xg_utils" / name for name in ("config.py", "data.py", "features.py", "metrics.py"))]
    manifest = {
        "command": f"python {path.relative_to(config.ROOT).as_posix()}",
        "git_head_at_run": revision,
        "code_sha256": {item.relative_to(config.ROOT).as_posix(): sha256(item) for item in code},
        "inputs_sha256": {item.relative_to(config.ROOT).as_posix(): sha256(item) for item in inputs},
        "historical_source": linear_manifest["historical_source"],
        "prepared_sha256": linear_manifest["prepared_sha256"],
        "samples": linear_manifest["samples"],
        "seed": config.RANDOM_STATE,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"
        )},
        "model": model.get_params(),
        "effective_gamma": float(1 / (fit_x.shape[1] * fit_x.var())),
        "calibration": "sigmoid on the original calibration sample",
        "support_vectors": len(model.support_),
        "fit_calibrate_score_seconds": elapsed,
    }
    (config.METRICS_DIR / f"{PREFIX}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(trials.to_string())


if __name__ == "__main__":
    main()
