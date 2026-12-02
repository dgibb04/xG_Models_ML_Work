"""Compare validation predictions and plot ROC, calibration, and shot location."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xg_utils import config
from xg_utils.data import load_model_split
from xg_utils.features import KEYS, TARGET, shot_states
from xg_utils.metrics import evaluate

STATE_COLUMNS = [
    "shootingSkaters", "defendingSkaters", "scoreDiff", "period", "shotRebound", "shotRush",
]


def load_predictions(shots):
    expected = pd.MultiIndex.from_frame(shots[KEYS])
    predictions = {}
    for path in sorted(config.PRED_DIR.glob("*_val.csv")):
        rows = pd.read_csv(path, usecols=KEYS + ["pred"]).set_index(KEYS)
        if not rows.index.is_unique or len(rows) != len(expected) or not expected.isin(rows.index).all():
            raise ValueError(f"{path.name} does not cover exactly the validation shots.")
        pred = rows["pred"].reindex(expected).to_numpy()
        if not np.isfinite(pred).all() or not ((0 <= pred) & (pred <= 1)).all():
            raise ValueError(f"{path.name} contains invalid probabilities.")
        predictions[path.stem.removesuffix("_val")] = pred
    if not predictions:
        raise ValueError("No validation predictions found. Run train_models.py first.")
    return predictions


def plot_calibration(target, predictions):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    maximum = 0
    for name, pred in predictions.items():
        observed, expected = calibration_curve(target, pred, n_bins=10, strategy="quantile")
        ax.plot(expected, observed, marker="o", ms=4, label=name.replace("_", " "))
        maximum = max(maximum, expected.max(), observed.max())
    ax.plot([0, maximum], [0, maximum], linestyle="--", color="0.5", label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed goal rate",
           title="Calibration on 2025–26 validation shots")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "validation_calibration.png", dpi=160)
    plt.close(fig)


def plot_roc(target, predictions, metrics):
    fig, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
    for row in metrics.itertuples():
        pred = np.clip(predictions[row.model], 1e-6, 1 - 1e-6)
        false_positive, true_positive, _ = roc_curve(target, pred)
        name = row.model.replace("_", " ")
        ax.plot(false_positive, true_positive, label=f"{name} (AUC {row.auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curves on 2025–26 validation shots", xlim=(0, 1), ylim=(0, 1))
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(config.FIG_DIR / "validation_roc.png", dpi=160)
    plt.close(fig)


def plot_location(shots, predictions, best_name):
    names = list(dict.fromkeys(name for name in ("logistic_geometry", "logistic", best_name) if name in predictions))
    panels = {"Observed goal rate": shots[TARGET], **{name.replace("_", " "): predictions[name] for name in names}}
    bins = (np.arange(0, 105, 5), np.arange(-45, 50, 5))
    x, y = shots["xCordAdjusted"], shots["yCordAdjusted"]
    counts, x_edges, y_edges = np.histogram2d(x, y, bins=bins)
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels) + 1, 4),
                             sharey=True, layout="constrained")
    for ax, (title, weights) in zip(axes, panels.items()):
        total, _, _ = np.histogram2d(x, y, bins=bins, weights=weights)
        rates = np.divide(total, counts, out=np.full_like(total, np.nan), where=counts >= 30)
        mesh = ax.pcolormesh(x_edges, y_edges, rates.T, shading="auto", vmin=0, vmax=.40, cmap="viridis")
        ax.scatter(89, 0, marker="+", color="white")
        ax.set(title=title, xlabel="Adjusted x (ft)", aspect="equal")
    axes[0].set_ylabel("Adjusted y (ft)")
    fig.colorbar(mesh, ax=axes, label="Goal probability", extend="max", shrink=.7)
    fig.suptitle("2025–26 shot location, cells with 30 or more shots")
    fig.savefig(config.FIG_DIR / "validation_location.png", dpi=160)
    plt.close(fig)


def compare_by_state(shots, predictions):
    states = shot_states(shots)
    rows = []
    for dimension in ("manpower", "score", "period", "rebound", "rush"):
        for state, group in shots.groupby(states[dimension]):
            target = group[TARGET]
            if target.nunique() != 2:
                continue
            for name, pred in predictions.items():
                rows.append({
                    "dimension": dimension, "state": state,
                    "goals": int(target.sum()), "goal_rate": target.mean(),
                    **evaluate(target, pred[group.index], name),
                })
    return pd.DataFrame(rows)


def main():
    shots = load_model_split("val", ["xCordAdjusted", "yCordAdjusted", *STATE_COLUMNS])
    predictions = load_predictions(shots)
    metrics = pd.DataFrame(
        evaluate(shots[TARGET], pred, name) for name, pred in predictions.items()
    ).sort_values("log_loss")
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(config.METRICS_DIR / "validation_comparison.csv", index=False, float_format="%.8f")
    compare_by_state(shots, predictions).to_csv(
        config.METRICS_DIR / "validation_by_state.csv", index=False, float_format="%.8f"
    )
    plot_calibration(shots[TARGET], predictions)
    plot_roc(shots[TARGET], predictions, metrics)
    plot_location(shots, predictions, metrics.iloc[0]["model"])
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
