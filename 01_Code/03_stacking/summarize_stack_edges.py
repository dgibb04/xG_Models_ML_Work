"""Show each category's base-model winner, stack inputs, and share of the stack's gain."""

import argparse
import json
from pathlib import Path
import re
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xg_utils import config
from xg_utils.data import load_model_split
from xg_utils.features import KEYS
from xg_utils.metrics import paired_game_intervals


def category_summary(segments, omissions, weights, models, reference, total_shots):
    rows = []
    for (dimension, state), group in segments.groupby(["dimension", "segment"], sort=False):
        indexed = group.set_index("model")
        ranked = indexed.loc[models, "log_loss"].sort_values(kind="stable")
        shots = int(group["n_shots"].iloc[0])
        for stack in ("stack_global", "stack_context"):
            changes = omissions.loc[omissions["stack"].eq(stack) & omissions["dimension"].eq(dimension)
                                    & omissions["segment"].eq(state) & omissions["omitted"].isin(models)]
            most_helpful = changes.loc[changes["delta_log_loss_without"].idxmax()]
            if stack == "stack_global":
                coefficients = weights.loc[weights["stack"].eq(stack)]
            else:
                coefficients = weights.loc[weights["stack"].eq(stack) & weights["dimension"].eq(dimension)
                                           & weights["segment"].eq(state)]
            largest = coefficients.loc[coefficients["logit_coefficient"].idxmax()]
            gain = indexed.at[reference, "log_loss"] - indexed.at[stack, "log_loss"]
            rows.append({
                "stack": stack, "dimension": dimension, "segment": state,
                "n_shots": shots, "goals": int(group["goals"].iloc[0]), "shot_share": shots / total_shots,
                "best_standalone_model": ranked.index[0], "best_standalone_log_loss": ranked.iloc[0],
                "runner_up": ranked.index[1], "runner_up_log_loss": ranked.iloc[1],
                "largest_stack_coefficient_model": largest["model"],
                "largest_stack_coefficient": largest["logit_coefficient"],
                "largest_removal_cost_model": most_helpful["omitted"],
                "largest_removal_cost": most_helpful["delta_log_loss_without"],
                "removal_ci_low": most_helpful["delta_ci_low"], "removal_ci_high": most_helpful["delta_ci_high"],
                "reference": reference, "reference_log_loss": indexed.at[reference, "log_loss"],
                "stack_log_loss": indexed.at[stack, "log_loss"],
                "stack_log_loss_gain": gain,
                "contribution_to_overall_log_loss_gain": gain * shots / total_shots,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="stack_v1")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.run_id):
        parser.error("Invalid run ID.")
    folder = config.METRICS_DIR / args.run_id
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(folder / "validation_summary.csv").set_index("model")
    reference = summary.loc[["money_lightgbm", "money_lightgbm_recalibrated"], "log_loss"].idxmin()
    read_segments = lambda name: pd.read_csv(folder / name, dtype={"segment": str})
    shots = load_model_split("val", [])
    categories = category_summary(
        read_segments("validation_segments.csv"), read_segments("leave_one_out.csv"),
        read_segments("weights.csv"), manifest["model_order"], reference, len(shots),
    )
    predictions = pd.read_csv(config.PRED_DIR / f"{args.run_id}_validation_predictions.csv")
    if not predictions[KEYS].equals(shots[KEYS]):
        raise ValueError("Stack predictions differ from the shared validation shot keys.")
    compare = [reference, "stack_original", "stack_global", "stack_context"]
    intervals = paired_game_intervals(shots, predictions[compare], reference)
    intervals.insert(0, "reference", reference)
    intervals.insert(1, "delta_log_loss", summary.loc[compare, "log_loss"] - summary.at[reference, "log_loss"])
    categories.to_csv(folder / "category_summary.csv", index=False, mode="x")
    intervals.rename_axis("model").reset_index().to_csv(
        folder / "vs_best_standalone.csv", index=False, mode="x",
    )
    print(intervals.to_string())


if __name__ == "__main__":
    main()
