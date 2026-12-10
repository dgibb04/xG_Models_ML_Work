"""Stage 0 kernel SVM checks: replay the original RBF and polynomial fits and record why they underperform.

The script reuses the original 20,000 fitting and 5,000 calibration shots and the original settings.
It checks that each replay reproduces the saved validation predictions, then records:

- the share of shots each SVM classifies as goals on every split,
- support-vector counts by class and how many sit at the C bound,
- the fitted Platt sigmoid, whose slope sign shows whether margins rank goals the right way,
- raw-margin AUC and margin spread for goals and non-goals on every split,
- the largest standardized value of every input column, to show which columns dominate kernel distances.

It writes only new files under the svm_kernel_diagnostics prefix and never changes earlier outputs.
"""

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

PREFIX = "svm_kernel_diagnostics"
MODELS = {
    # Each entry: estimator settings, saved validation predictions, and the probability column to compare.
    "rbf_initial": (
        {"kernel": "rbf", "C": 4.0, "gamma": 0.125},
        "svm_val.csv", "pred",
    ),
    "polynomial_svm_degree_2": (
        {"kernel": "poly", "degree": 2, "C": 1.0, "gamma": "scale", "coef0": 1.0},
        "svm_polynomial_probe_predictions.csv", "pred",
    ),
}
REPLAY_TOLERANCE = 1e-12


def output_paths():
    outputs = {
        "splits": config.METRICS_DIR / f"{PREFIX}_splits.csv",
        "models": config.METRICS_DIR / f"{PREFIX}_models.csv",
        "scaling": config.METRICS_DIR / f"{PREFIX}_scaling.csv",
        "manifest": config.METRICS_DIR / f"{PREFIX}_manifest.json",
    }
    if any(path.exists() for path in outputs.values()):
        raise ValueError(f"{PREFIX} outputs already exist. Move them aside to rerun; earlier results are kept.")
    return outputs


def sigmoid_parameters(calibrated):
    """Return Platt's (a, b), where P(goal) = 1 / (1 + exp(a * margin + b))."""
    calibrator = calibrated.calibrated_classifiers_[0].calibrators[0]
    return float(calibrator.a_), float(calibrator.b_)


def scaling_audit(columns, fit, cohorts, scaler):
    rows = []
    for position, column in enumerate(columns):
        values = fit[column]
        binary = set(np.unique(values)).issubset({0, 1})
        row = {
            "column": column,
            "binary": binary,
            "fit_mean": scaler.mean_[position],
            "fit_sd": scaler.scale_[position],
        }
        for split, matrix in cohorts.items():
            row[f"max_abs_z_{split}"] = float(np.abs(matrix[:, position]).max())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("max_abs_z_fit", ascending=False, kind="stable")


def main():
    outputs = output_paths()
    prior_path = config.METRICS_DIR / f"{GAMMA_PREFIX}_manifest.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    for name, expected in prior["prepared_sha256"].items():
        if sha256(config.PROCESSED_DIR / name) != expected:
            raise ValueError(f"{name} differs from the recorded SVM fitting inputs.")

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
        raise ValueError("Fitting or calibration shot keys differ from the original SVM runs.")
    if pd.MultiIndex.from_frame(fit[GAME_KEYS]).isin(pd.MultiIndex.from_frame(calibration[GAME_KEYS])).any():
        raise ValueError("Fitting and calibration games overlap.")

    scaler = StandardScaler().fit(fit[columns])
    matrices = {
        "fit": scaler.transform(fit[columns]),
        "calibration": scaler.transform(calibration[columns]),
        "validation": scaler.transform(val[columns]),
    }
    shots_by_split = {"fit": fit, "calibration": calibration, "validation": val}
    scaling = scaling_audit(columns, fit, matrices, scaler)

    split_rows, model_rows, replay_inputs = [], [], []
    for name, (params, prediction_file, column) in MODELS.items():
        started = perf_counter()
        model = SVC(cache_size=512, **params).fit(matrices["fit"], fit[TARGET])
        if model.fit_status_ != 0:
            raise RuntimeError(f"{name} did not converge.")
        fit_seconds = perf_counter() - started
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
        calibrated.fit(matrices["calibration"], calibration[TARGET])
        platt_a, platt_b = sigmoid_parameters(calibrated)

        prediction_path = config.PRED_DIR / prediction_file
        saved = pd.read_csv(prediction_path, usecols=KEYS + [column], float_precision="round_trip")
        saved = val[KEYS].merge(saved, on=KEYS, how="left", sort=False, validate="one_to_one")[column]
        replay_inputs.append(prediction_path)

        for split, shots in shots_by_split.items():
            matrix = matrices[split]
            margins = model.decision_function(matrix)
            probabilities = calibrated.predict_proba(matrix)[:, 1]
            if split == "validation":
                difference = float(np.abs(probabilities - saved.to_numpy()).max())
                if not difference <= REPLAY_TOLERANCE:
                    raise ValueError(f"{name} replay differs from its saved predictions by {difference:g}.")
            _, metrics = score_svm_cohort(shots, split, margins, probabilities)
            goals = shots[TARGET].to_numpy() == 1
            split_rows.append({
                "model": name, **metrics,
                "share_classified_goal": float((margins > 0).mean()),
                "goals_classified_goal": float((margins[goals] > 0).mean()),
                "margin_mean_goals": float(margins[goals].mean()),
                "margin_mean_non_goals": float(margins[~goals].mean()),
                "margin_sd": float(margins.std()),
                "calibrated_xg_min": float(probabilities.min()),
                "calibrated_xg_max": float(probabilities.max()),
            })

        support_class = fit[TARGET].to_numpy()[model.support_]
        bounded = np.isclose(np.abs(model.dual_coef_[0]), model.C, rtol=1e-6)
        model_rows.append({
            "model": name,
            "kernel": params["kernel"],
            "C": model.C,
            "effective_gamma": float(model._gamma),
            "degree": params.get("degree"),
            "coef0": params.get("coef0"),
            "fit_goals": int(fit[TARGET].sum()),
            "support_vectors": len(model.support_),
            "support_goals": int((support_class == 1).sum()),
            "support_non_goals": int((support_class == 0).sum()),
            "bounded_support_goals": int((bounded & (support_class == 1)).sum()),
            "bounded_support_non_goals": int((bounded & (support_class == 0)).sum()),
            "intercept": float(model.intercept_[0]),
            "platt_a": platt_a,
            "platt_b": platt_b,
            "margin_slope_sign": "goals rank higher" if platt_a < 0 else "goals rank lower",
            "fit_seconds": fit_seconds,
        })
        print(f"Finished {name} in {perf_counter() - started:.1f}s.", flush=True)

    splits = pd.DataFrame(split_rows)
    models = pd.DataFrame(model_rows)
    splits.to_csv(outputs["splits"], mode="x", index=False, float_format="%.8f")
    models.to_csv(outputs["models"], mode="x", index=False, float_format="%.8f")
    scaling.to_csv(outputs["scaling"], mode="x", index=False, float_format="%.6f")

    path = Path(__file__).resolve()
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=config.ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    inputs = [prior_path, sample_path, *replay_inputs]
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
        "models": {name: params for name, (params, _, _) in MODELS.items()},
        "calibration": "sigmoid on the original calibration sample",
        "replay_tolerance": REPLAY_TOLERANCE,
        "outputs_sha256": {
            item.relative_to(config.ROOT).as_posix(): sha256(item)
            for key, item in outputs.items() if key != "manifest"
        },
    }
    outputs["manifest"].write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(models.to_string(index=False))
        print(splits.to_string(index=False))
        print(scaling.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
