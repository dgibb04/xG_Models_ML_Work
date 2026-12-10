"""Probe a higher RBF gamma and compare with logistic on the original SVM fit sample."""

from hashlib import file_digest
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

SCRIPT_PATH = Path(__file__).resolve()
sys.path[:0] = [str(SCRIPT_PATH.parents[3]), str(SCRIPT_PATH.parents[1])]
from svm_experiments.tune_svm import training_samples
from xg_utils import config
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import GAME_KEYS, KEYS, TARGET
from xg_utils.metrics import evaluate, paired_game_intervals

PREFIX = "svm_higher_gamma"
INITIAL = "rbf_initial"
MATCHED = "logistic_20k"
HIGHER = "rbf_higher_gamma"
FULL = "logistic_full"
GAMMA = 0.25


def aligned_predictions(val, model):
    pred = pd.read_csv(config.PRED_DIR / f"{model}_val.csv", usecols=KEYS + ["pred"])
    aligned = val[KEYS].merge(pred, on=KEYS, how="left", sort=False, validate="one_to_one")["pred"]
    if len(pred) != len(val) or not aligned.between(0, 1).all():
        raise ValueError(f"{model} predictions must cover exactly the validation shots.")
    return aligned


def sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def write_manifest(samples_path, sample_counts, initial):
    path = Path(__file__).resolve()
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=config.ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None

    code = [path, path.with_name("tune_svm.py")]
    code += [config.ROOT / "xg_utils" / name for name in ("config.py", "data.py", "features.py", "metrics.py")]
    data = config.PROCESSED_DIR
    references = [config.PRED_DIR / name for name in ("svm_val.csv", "logistic_val.csv")]
    references.append(config.METRICS_DIR / "svm_val_trials.csv")
    manifest = {
        "command": f"python {path.relative_to(config.ROOT).as_posix()}",
        "git_head_at_run": revision,
        "code_sha256": {item.relative_to(config.ROOT).as_posix(): sha256(item) for item in code},
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"
        )},
        "historical_source": json.loads((data / "feature_manifest.json").read_text(encoding="utf-8")),
        "prepared_sha256": {name: sha256(data / name) for name in ("train.csv", "val.csv")},
        "reference_sha256": {item.relative_to(config.ROOT).as_posix(): sha256(item) for item in references},
        "seed": config.RANDOM_STATE,
        "samples": {
            "selection": "Use training_samples from tune_svm.py against the prepared training split.",
            "ordered_keys_file": samples_path.relative_to(config.ROOT).as_posix(),
            "sha256": sha256(samples_path),
            **sample_counts,
        },
        "models": {
            INITIAL: {"C": float(initial.C), "gamma": float(initial.gamma)},
            HIGHER: {"C": float(initial.C), "gamma": GAMMA, "kernel": "rbf", "class_weight": None,
                     "cache_size_mb": 512, "calibration": "sigmoid on the original calibration sample"},
            MATCHED: {"C": 0.1, "solver": "lbfgs", "max_iter": 1000, "regularization": "L2"},
        },
    }
    (config.METRICS_DIR / f"{PREFIX}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main():
    columns = load_feature_columns()
    train = load_model_split("train", columns)
    val = load_model_split("val", columns)
    grid = pd.read_csv(config.METRICS_DIR / "svm_val_trials.csv")
    initial, = grid.loc[grid["selected"]].itertuples(index=False)
    if initial.C != 4 or initial.gamma != 0.125:
        raise ValueError("This experiment requires the original RBF reference at C=4, gamma=0.125.")
    predictions = pd.DataFrame({
        INITIAL: aligned_predictions(val, "svm"),
        FULL: aligned_predictions(val, "logistic"),
    })
    initial_score = evaluate(val[TARGET], predictions[INITIAL])
    if abs(initial_score["log_loss"] - initial.log_loss) > 1e-8:
        raise ValueError("Saved RBF predictions do not match the original grid winner.")

    fit, calibration = training_samples(train)
    fit_games = pd.MultiIndex.from_frame(fit[GAME_KEYS])
    calibration_games = pd.MultiIndex.from_frame(calibration[GAME_KEYS])
    if fit_games.isin(calibration_games).any():
        raise ValueError("RBF fitting and calibration games overlap.")
    sample_counts = {
        "fit_shots": len(fit), "fit_goals": int(fit[TARGET].sum()),
        "calibration_shots": len(calibration), "calibration_goals": int(calibration[TARGET].sum()),
    }
    if any(value != getattr(initial, name) for name, value in sample_counts.items()):
        raise ValueError("Recreated samples do not match the counts recorded for the original grid.")

    scaler = StandardScaler().fit(fit[columns])
    fit_x, cal_x, val_x = (scaler.transform(shots[columns]) for shots in (fit, calibration, val))
    with threadpool_limits(limits=4):
        started = perf_counter()
        logistic = LogisticRegression(C=0.1, max_iter=1000).fit(fit_x, fit[TARGET])
        predictions[MATCHED] = logistic.predict_proba(val_x)[:, 1]
        logistic_seconds = perf_counter() - started
    print(f"Matched logistic fit and score completed in {logistic_seconds:.1f}s.", flush=True)

    started = perf_counter()
    svm = SVC(C=initial.C, gamma=GAMMA, kernel="rbf", cache_size=512).fit(fit_x, fit[TARGET])
    calibrated = CalibratedClassifierCV(FrozenEstimator(svm), method="sigmoid")
    calibrated.fit(cal_x, calibration[TARGET])
    predictions[HIGHER] = calibrated.predict_proba(val_x)[:, 1]
    svm_seconds = perf_counter() - started

    trials = pd.DataFrame([
        {"C": strength, "gamma": gamma, "fit_shots": n_fit, "calibration_shots": n_cal,
         "fit_calibrate_score_seconds": elapsed, **evaluate(val[TARGET], predictions[name], name)}
        for name, strength, gamma, n_fit, n_cal, elapsed in (
            (INITIAL, initial.C, initial.gamma, len(fit), len(calibration), None),
            (HIGHER, initial.C, GAMMA, len(fit), len(calibration), svm_seconds),
            (MATCHED, 0.1, None, len(fit), 0, logistic_seconds),
            (FULL, 0.1, None, len(train), 0, None),
        )
    ]).set_index("model")
    for reference in (INITIAL, MATCHED):
        trials[f"delta_vs_{reference}"] = trials["log_loss"] - trials.loc[reference, "log_loss"]
        bounds = paired_game_intervals(val, predictions, reference)
        trials = trials.join(bounds.add_suffix(f"_vs_{reference}"))

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    trials.to_csv(config.METRICS_DIR / f"{PREFIX}_trials.csv", float_format="%.8f")
    pd.concat([val[KEYS], predictions[[HIGHER, MATCHED]]], axis=1).to_csv(
        config.PRED_DIR / f"{PREFIX}_predictions.csv", index=False
    )
    samples_path = config.PRED_DIR / f"{PREFIX}_samples.csv"
    pd.concat([fit[KEYS].assign(sample="fit"), calibration[KEYS].assign(sample="calibration")]).to_csv(
        samples_path, index=False
    )
    write_manifest(samples_path, sample_counts, initial)
    print(trials.to_string())


if __name__ == "__main__":
    main()
