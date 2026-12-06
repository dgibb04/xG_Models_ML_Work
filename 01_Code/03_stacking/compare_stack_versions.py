"""Compare two LightGBM and stack versions on the same 2025–26 shots."""

import argparse
import json
import re

import pandas as pd

from build_prediction_matrix import checksum
from xg_utils import config
from xg_utils.data import load_model_split
from xg_utils.features import KEYS, TARGET
from xg_utils.metrics import evaluate, paired_game_intervals


def load_predictions(run_id, shots):
    manifest_path = config.METRICS_DIR / run_id / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    path = config.PRED_DIR / f"{run_id}_validation_predictions.csv"
    if checksum(path) != manifest["predictions_sha256"]:
        raise ValueError(f"{run_id} prediction checksum differs from its manifest.")
    predictions = pd.read_csv(path)
    if not predictions[KEYS].equals(shots[KEYS]):
        raise ValueError(f"{run_id} did not score the shared validation shots in order.")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("challenger")
    args = parser.parse_args()
    if args.reference == args.challenger or any(
        not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) for name in (args.reference, args.challenger)
    ):
        parser.error("Provide different valid run IDs.")
    shots = load_model_split("val", [])
    reference = load_predictions(args.reference, shots)
    challenger = load_predictions(args.challenger, shots)
    rows = []
    for model in ("money_lightgbm", "stack_global", "stack_context"):
        pair = pd.DataFrame({"reference": reference[model], "challenger": challenger[model]})
        reference_scores = evaluate(shots[TARGET], pair["reference"], args.reference)
        challenger_scores = evaluate(shots[TARGET], pair["challenger"], args.challenger)
        bounds = paired_game_intervals(shots, pair, "reference").loc["challenger"]
        rows.append({
            "model": model, "reference_run": args.reference, "challenger_run": args.challenger,
            "n_shots": len(shots), "reference_log_loss": reference_scores["log_loss"],
            "challenger_log_loss": challenger_scores["log_loss"],
            "delta_log_loss": challenger_scores["log_loss"] - reference_scores["log_loss"],
            "delta_ci_low": bounds["delta_ci_low"], "delta_ci_high": bounds["delta_ci_high"],
            "reference_auc": reference_scores["auc"], "challenger_auc": challenger_scores["auc"],
            "reference_xg_per_goal": reference_scores["xg_per_goal"],
            "challenger_xg_per_goal": challenger_scores["xg_per_goal"],
        })
    comparison = pd.DataFrame(rows)
    output = config.METRICS_DIR / args.challenger / f"paired_vs_{args.reference}.csv"
    comparison.to_csv(output, index=False, mode="x")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
