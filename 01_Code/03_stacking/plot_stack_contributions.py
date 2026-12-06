"""Plot the validation log-loss cost of removing each input from a fitted xG stack."""

import argparse
from pathlib import Path
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xg_utils import config


MODEL_LABELS = {
    "money_lightgbm": "LightGBM", "xgboost": "XGBoost", "random_forest": "Random forest",
    "mlp": "MLP", "logistic": "Logistic", "polynomial_explicit_svm": "Polynomial SVM",
    "rbf_svm": "RBF SVM", "linear_full_svm": "Linear SVM", "all_svms": "All SVMs",
}
DIMENSIONS = ("overall", "manpower", "rebound", "quick follow-up", "distance", "rink area", "shot type")
STATE_LABELS = {"advantage": "Power play", "disadvantage": "Short-handed",
                "even": "Even strength", "0": "Non-rebounds", "1": "Rebounds",
                "BACK": "Backhand", "DEFL": "Deflections", "SLAP": "Slap shots",
                "SNAP": "Snap shots", "TIP": "Tips", "WRAP": "Wraparounds", "WRIST": "Wrist shots"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="stack_v1")
    parser.add_argument("--stack", choices=("stack_global", "stack_context"), default="stack_context")
    parser.add_argument("--overwrite", action="store_true", help="Replace an earlier render of the same chart.")
    args = parser.parse_args()
    metrics = pd.read_csv(config.METRICS_DIR / args.run_id / "leave_one_out.csv", dtype={"segment": str})
    selected = metrics.loc[metrics["stack"].eq(args.stack) & metrics["dimension"].isin(DIMENSIONS)]
    if selected.empty:
        parser.error("No contribution data for that stack.")
    selected = selected.assign(group=pd.Categorical(selected["dimension"], DIMENSIONS, ordered=True))
    selected = selected.sort_values("group", kind="stable")
    order = selected[["dimension", "segment"]].drop_duplicates()
    index = pd.MultiIndex.from_frame(order)
    effect = selected.pivot(index=["dimension", "segment"], columns="omitted", values="delta_log_loss_without")
    effect = effect.reindex(index=index, columns=[name for name in MODEL_LABELS if name in effect])
    strong = selected.assign(positive=selected["delta_ci_low"].gt(0)).pivot(
        index=["dimension", "segment"], columns="omitted", values="positive",
    ).reindex(index=effect.index, columns=effect.columns)
    scaled = effect.to_numpy() * 1000
    bound = max(abs(scaled).max(), 0.01)
    figure, axis = plt.subplots(figsize=(11.6, max(8.4, 2.0 + 0.28 * len(effect))), layout="constrained")
    norm = SymLogNorm(linthresh=0.15, vmin=-bound, vmax=bound)
    heatmap = axis.imshow(scaled, aspect="auto", cmap="PuOr", norm=norm)
    axis.set_xticks(range(len(effect.columns)), [MODEL_LABELS[name] for name in effect.columns],
                    rotation=29, ha="left")
    axis.xaxis.tick_top()
    axis.set_yticks(range(len(effect)), [STATE_LABELS.get(state, state.capitalize())
                                       for _, state in effect.index])
    axis.tick_params(length=0, labelsize=10)
    for (i, j), value in pd.DataFrame(scaled).stack().items():
        marker = "*" if strong.iat[i, j] else ""
        axis.text(j, i, f"{value:+.2f}{marker}", ha="center", va="center", fontsize=8,
                  color="white" if abs(norm(value) - 0.5) > 0.36 else "#282323")
    for i in range(1, len(effect)):
        if effect.index[i][0] != effect.index[i - 1][0]:
            axis.axhline(i - 0.5, color="white", linewidth=2.5)
    colorbar = figure.colorbar(heatmap, ax=axis, fraction=0.04, pad=0.025)
    colorbar.set_label("Change in log loss × 1,000 after removal (symlog scale)")
    title = "Context-aware stack" if args.stack == "stack_context" else "Global stack"
    figure.suptitle(f"{title} · Model contributions on 2025–26", fontsize=16, fontweight="bold")
    axis.set_xlabel("Positive values favor keeping the input. * Paired 95% interval is above zero.", labelpad=14)
    output = config.FIG_DIR / f"{args.run_id}_{args.stack}_contributions.png"
    if output.exists() and not args.overwrite:
        parser.error(f"{output} already exists.")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=170, facecolor="white")
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
