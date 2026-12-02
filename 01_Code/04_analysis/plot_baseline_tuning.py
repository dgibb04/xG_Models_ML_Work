"""Plot completed baseline trials without fitting models or reading shot data."""

import json
from math import log, log1p
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullLocator
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xg_utils import config


MODELS = [
    ("logistic_geometry", "Distance and angle logistic", "C", "%.5f"),
    ("logistic", "Full-feature logistic", "C", "%.4f"),
    ("gaussian_nb", "Gaussian Naive Bayes", "var_smoothing", "%.2f"),
]


def constant_prediction_loss():
    rates = pd.read_csv(config.METRICS_DIR / "data_audit.csv").set_index("split")["goal_rate"]
    train, val = rates.loc["train"], rates.loc["val"]
    return -val * log(train) - (1 - val) * log1p(-train)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), layout="constrained")
    for ax, (model, title, parameter, number_format) in zip(axes, MODELS):
        trials = pd.read_csv(config.METRICS_DIR / f"{model}_val_trials.csv")
        trials["value"] = trials["parameters"].map(lambda params: json.loads(params)[parameter])
        trials = trials.sort_values("value")
        best = trials.loc[trials["selected"]]
        ax.plot(trials["value"], trials["log_loss"], "-o", color="#245B78", label="Completed trial")
        ax.scatter(best["value"], best["log_loss"], s=85, color="#C05327",
                   edgecolor="white", linewidth=1.2, label="Selected setting", zorder=3)
        ax.set(xscale="log", title=title, xlabel=f"{parameter} (log scale)",
               ylabel="Validation log loss")
        ax.set_xticks(trials["value"], labels=[f"{value:g}" for value in trials["value"]])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FormatStrFormatter(number_format))
        ax.grid(axis="y", color="#DCE4EA", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=.14, y=.15)
        if model == "gaussian_nb":
            ax.axhline(constant_prediction_loss(), color="#656565", linestyle="--",
                       label="Training goal rate")
            ax.legend(loc="upper right", frameon=False, fontsize=9)

    fig.suptitle("Completed baseline tuning on 2025–26 validation shots", fontsize=15)
    fig.supxlabel("Lower log loss is better. Vertical scales differ by panel.", fontsize=10)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / "baseline_tuning.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
