"""Compare L1 and L2 on the distance-and-angle logistic baseline."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xg_utils import config
from xg_utils.data import load_model_split
from xg_utils.features import GEOMETRY, KEYS, TARGET
from xg_utils.metrics import evaluate, paired_game_intervals

C_VALUES = (0.0005, 0.00075, 0.001, 0.0015)
PENALTIES = {"L1": 1.0, "L2": 0.0}
REFERENCE = "l2_c_0.001"


def plot_trials(trials):
    fig, (curve, intervals) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for penalty, color in (("L1", "#A54A20"), ("L2", "#245B78")):
        rows = trials.loc[trials["penalty"].eq(penalty)]
        curve.plot(rows["C"], rows["log_loss"], "-o", color=color, label=penalty)
        intervals.hlines(rows.index, rows["delta_ci_low"], rows["delta_ci_high"], color=color)
        intervals.scatter(rows["delta_log_loss"], rows.index, color=color, s=26, zorder=3)

    curve.set(xscale="log", xlabel="C (log scale)", ylabel="Validation log loss")
    curve.set_xticks(C_VALUES, labels=[f"{value:g}" for value in C_VALUES])
    curve.xaxis.set_minor_locator(NullLocator())
    curve.legend(frameon=False)
    intervals.axvline(0, color="#666666", linestyle="--", linewidth=1)
    intervals.set_yticks(trials.index, labels=[f"{row.penalty}, C={row.C:g}" for row in trials.itertuples()])
    intervals.invert_yaxis()
    intervals.set_xlabel("Log-loss difference from L2 at C=0.001\n95% paired game bootstrap interval")
    for ax in (curve, intervals):
        ax.grid(axis="y", color="#DCE4EA")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Distance and angle logistic regression on 2025–26 validation shots")
    fig.savefig(config.FIG_DIR / "geometry_regularization.png", dpi=170)
    plt.close(fig)


def main():
    train = load_model_split("train", GEOMETRY)
    val = load_model_split("val", GEOMETRY)
    scaler = StandardScaler().fit(train[GEOMETRY])
    train_x, val_x = scaler.transform(train[GEOMETRY]), scaler.transform(val[GEOMETRY])
    train_y, val_y = train[TARGET].to_numpy(), val[TARGET].to_numpy()

    metrics, predictions = [], {}
    for penalty, l1_ratio in PENALTIES.items():
        for strength in C_VALUES:
            trial = f"{penalty.lower()}_c_{strength:g}"
            model = LogisticRegression(
                C=strength, l1_ratio=l1_ratio, solver="saga",
                tol=1e-7, max_iter=1000, random_state=config.RANDOM_STATE,
            ).fit(train_x, train_y)
            if model.n_iter_.max() >= model.max_iter:
                raise RuntimeError(f"{trial} did not converge.")
            predictions[trial] = model.predict_proba(val_x)[:, 1]
            score = evaluate(val_y, predictions[trial], trial)
            metrics.append({
                "trial": score.pop("model"), "penalty": penalty, "C": strength,
                "solver": model.solver, "iterations": int(model.n_iter_[0]),
                "distance_coef": model.coef_[0, 0], "angle_coef": model.coef_[0, 1], **score,
            })

    predictions = pd.DataFrame(predictions)
    trials = pd.DataFrame(metrics)
    reference_loss = trials.set_index("trial").loc[REFERENCE, "log_loss"]
    trials["delta_log_loss"] = trials["log_loss"] - reference_loss
    trials = trials.join(paired_game_intervals(val, predictions, REFERENCE), on="trial")
    for directory in (config.PRED_DIR, config.METRICS_DIR, config.FIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    pd.concat([val[KEYS], predictions], axis=1).to_csv(
        config.PRED_DIR / "geometry_regularization_trials.csv", index=False
    )
    trials.to_csv(config.METRICS_DIR / "geometry_regularization_trials.csv", index=False, float_format="%.8f")
    plot_trials(trials)
    print(trials.sort_values("log_loss").to_string(index=False))


if __name__ == "__main__":
    main()
