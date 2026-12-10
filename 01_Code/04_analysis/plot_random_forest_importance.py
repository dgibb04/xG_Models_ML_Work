"""Plot the locked forest's feature importance using the training split."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "01_Code" / "02_models")]
from scoring.score_random_forest import fit_locked_forest
from xg_utils import config
from xg_utils.data import load_feature_columns, load_model_split

LABELS = {
    "shotDistance": "Shot distance",
    "shotAngleAbs": "Absolute shot angle",
    "xCordAdjusted": "Rink position (x)",
    "yCordAdjusted": "Rink position (y)",
    "timeSinceLastEvent": "Time since previous event",
    "distanceFromLastEvent": "Distance from previous event",
    "speedFromLastEvent": "Speed from previous event",
    "shotRebound": "Rebound",
    "shotRush": "Rush flag",
    "offWing": "Off wing",
    "shootingSkaters": "Shooting skaters",
    "defendingSkaters": "Defending skaters",
    "scoreDiff": "Score differential",
    "period": "Period",
    "shooterTimeOnIce": "Shooter shift time",
    "shotType": "Shot type",
    "lastEventCategory": "Previous event type",
}


def main():
    columns = load_feature_columns()
    train = load_model_split("train", columns)
    forest = fit_locked_forest(train, columns)
    # Sum the importance of one-hot columns for the same categorical feature.
    names = [column.split("=", 1)[0] for column in columns]
    importance = pd.Series(forest.feature_importances_, index=names)
    importance = importance.groupby(level=0).sum().sort_values().rename(index=LABELS)

    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    bars = ax.barh(importance.index, importance, color="#245B78")
    ax.bar_label(bars, labels=[f"{value:.1%}" for value in importance], padding=4, fontsize=9)
    ax.set(title=f"Random forest feature importance · {len(train):,} training shots",
           xlabel="Share of training impurity decrease", xlim=(0, importance.max() * 1.18))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DCE4EA", linewidth=.8)
    ax.spines[["top", "right"]].set_visible(False)

    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    output = config.FIG_DIR / "random_forest_importance.png"
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(importance.nlargest(5).to_string(float_format="{:.2%}".format))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
