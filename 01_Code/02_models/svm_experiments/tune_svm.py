"""Tune an equally weighted RBF SVM with Platt calibration on disjoint training games."""

from itertools import product
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from xg_utils import config
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import GAME_KEYS, KEYS, TARGET
from xg_utils.metrics import evaluate, paired_game_intervals

C_VALUES = (0.25, 1, 4)
GAMMA_FACTORS = (0.25, 1, 4)
FIT_SIZE, CALIBRATION_SIZE = 20_000, 5_000
REFERENCE = "logistic"


def training_samples(train):
    groups = train.groupby(GAME_KEYS).ngroup()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=config.RANDOM_STATE)
    fit_pool, cal_pool = next(splitter.split(train, groups=groups))
    samples = []
    for pool, size in ((fit_pool, FIT_SIZE), (cal_pool, CALIBRATION_SIZE)):
        sample = StratifiedShuffleSplit(n_splits=1, train_size=size, random_state=config.RANDOM_STATE)
        positions, _ = next(sample.split(pool, train[TARGET].iloc[pool]))
        samples.append(train.iloc[pool[positions]])
    return samples


def reference_predictions(val):
    pred = pd.read_csv(config.PRED_DIR / f"{REFERENCE}_val.csv", usecols=KEYS + ["pred"])
    aligned = val[KEYS].merge(pred, on=KEYS, how="left", sort=False, validate="one_to_one")["pred"]
    if len(pred) != len(val) or not aligned.between(0, 1).all():
        raise ValueError("Full-feature logistic predictions must cover all validation shots.")
    return aligned


def plot_grid(trials, reference_loss):
    grid = trials.pivot(index="gamma_factor", columns="C", values="log_loss")
    values = grid.to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
    mesh = ax.imshow(values, cmap="Blues", aspect="auto", origin="lower")
    for row, col in np.ndindex(values.shape):
        loss = values[row, col]
        color = "white" if mesh.norm(loss) >= 0.62 else "#15222F"
        ax.text(col, row, f"{loss:.5f}", ha="center", va="center", color=color)
    best_row, best_col = np.unravel_index(values.argmin(), values.shape)
    ax.add_patch(Rectangle((best_col - .5, best_row - .5), 1, 1, fill=False,
                           edgecolor="#BF552C", linewidth=2.2))
    ax.set_xticks(range(len(grid.columns)), [f"{value:g}" for value in grid.columns])
    ax.set_yticks(range(len(grid.index)), [f"{value:g}×" for value in grid.index])
    ax.set(xlabel="C", ylabel="Multiplier on training-derived gamma",
           title=f"RBF SVM on 2025–26 validation shots\nFull-feature logistic log loss {reference_loss:.5f}")
    fig.colorbar(mesh, ax=ax, label="Validation log loss")
    fig.savefig(config.FIG_DIR / "svm_tuning.png", dpi=170)
    plt.close(fig)


def main():
    columns = load_feature_columns()
    train = load_model_split("train", columns)
    val = load_model_split("val", columns)
    reference_pred = reference_predictions(val)
    fit, calibration = training_samples(train)
    scaler = StandardScaler().fit(fit[columns])
    fit_x = scaler.transform(fit[columns])
    cal_x = scaler.transform(calibration[columns])
    val_x = scaler.transform(val[columns])
    gamma_scale = 1 / (fit_x.shape[1] * fit_x.var())

    predictions, results = {}, []
    for strength, factor in product(C_VALUES, GAMMA_FACTORS):
        started = perf_counter()
        trial = f"c_{strength:g}_gamma_{factor:g}"
        gamma = factor * gamma_scale
        svm = SVC(C=strength, gamma=gamma, kernel="rbf", cache_size=512)
        svm.fit(fit_x, fit[TARGET])
        calibrated = CalibratedClassifierCV(FrozenEstimator(svm), method="sigmoid")
        calibrated.fit(cal_x, calibration[TARGET])
        pred = calibrated.predict_proba(val_x)[:, 1]
        predictions[trial] = pred
        score = evaluate(val[TARGET], pred, trial)
        results.append({
            "trial": score.pop("model"), "C": strength, "gamma_factor": factor, "gamma": gamma,
            "fit_shots": len(fit), "fit_goals": int(fit[TARGET].sum()),
            "calibration_shots": len(calibration), "calibration_goals": int(calibration[TARGET].sum()),
            "support_vectors": len(svm.support_), **score,
        })
        print(f"{trial}: log loss {score['log_loss']:.6f}, AUC {score['auc']:.6f}, "
              f"{perf_counter() - started:.1f}s", flush=True)

    predictions = pd.DataFrame(predictions)
    trials = pd.DataFrame(results)
    reference_loss = evaluate(val[TARGET], reference_pred)["log_loss"]
    trials["delta_log_loss"] = trials["log_loss"] - reference_loss
    intervals = paired_game_intervals(val, predictions.assign(logistic=reference_pred), REFERENCE)
    trials = trials.join(intervals, on="trial")
    best_row = trials["log_loss"].idxmin()
    trials["selected"] = trials.index == best_row
    best_trial = trials.loc[best_row, "trial"]

    for directory in (config.PRED_DIR, config.METRICS_DIR, config.FIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    pd.concat([val[KEYS], predictions], axis=1).to_csv(config.PRED_DIR / "svm_grid_predictions.csv", index=False)
    val[KEYS].assign(pred=predictions[best_trial]).to_csv(config.PRED_DIR / "svm_val.csv", index=False)
    trials.to_csv(config.METRICS_DIR / "svm_val_trials.csv", index=False, float_format="%.8f")
    plot_grid(trials, reference_loss)
    print(trials.loc[[best_row]].to_string(index=False))


if __name__ == "__main__":
    main()
