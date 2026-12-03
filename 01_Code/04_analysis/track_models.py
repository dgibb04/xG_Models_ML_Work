"""Write tracking metrics that show where each model succeeds or fails.

Two sources, both read-only:

- `--cv-run ID` (repeatable) reads a saved development CV run (cv_<ID>_scores/folds) and writes
  cv_<ID>_tracking.csv and cv_<ID>_segments.csv. Runs made before tracking existed work too.
  Existing tracking files are never overwritten.
- `--validation` reads every 03_Results/predictions/*_val.csv on the 2025-26 validation season and
  writes validation_tracking.csv and validation_by_segment.csv. These are regenerated like
  validation_comparison.csv; the older comparison and state files are left alone.
- `--compare RUN:CANDIDATE RUN:CANDIDATE` compares a challenger with a reference on the same
  out-of-fold shots and writes cv_compare_<challenger>_vs_<reference>.csv with per-fold log-loss
  differences, a paired game-resampling interval and the protocol's improvement verdict.

Run from the repository root, for example:
    python 01_Code/04_analysis/track_models.py --validation --cv-run logistic_reference --cv-run linear_reference
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xg_utils import config
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import KEYS, TARGET
from xg_utils.metrics import evaluate
from xg_utils.tracking import (
    FLAG_RULES, SEGMENT_COLUMNS, cv_tracking_table, join_segment_columns, paired_cv_comparison, review_flags,
    segment_table, tracking_metrics,
)

COMPARISON_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(COMPARISON_DIR))
from compare_models import load_predictions  # noqa: E402  (shared exact-coverage checks)


def segment_columns():
    return SEGMENT_COLUMNS + [col for col in load_feature_columns() if col.startswith("shotType=")]


def track_cv_run(run_id, development):
    prefix = config.METRICS_DIR / f"cv_{run_id}"
    outputs = {"tracking": Path(f"{prefix}_tracking.csv"), "segments": Path(f"{prefix}_segments.csv")}
    if any(path.exists() for path in outputs.values()):
        print(f"Skipping {run_id}: tracking outputs already exist.")
        return
    scores = pd.read_csv(config.PRED_DIR / f"cv_{run_id}_scores.csv")
    folds = pd.read_csv(f"{prefix}_folds.csv")
    tracking = cv_tracking_table(development, scores, folds)
    oof = join_segment_columns(scores.loc[scores["split"].eq("oof")], development)
    segments = pd.concat([
        segment_table(rows.reset_index(drop=True), {candidate: rows["pred"].to_numpy()})
        for candidate, rows in oof.groupby("candidate", sort=False)
    ], ignore_index=True)
    tracking.insert(0, "run_id", run_id)
    segments.insert(0, "run_id", run_id)
    tracking.to_csv(outputs["tracking"], mode="x", index=False, float_format="%.8f")
    segments.to_csv(outputs["segments"], mode="x", index=False, float_format="%.8f")
    print(tracking[["run_id", "candidate", "log_loss", "log_loss_skill", "calibration_slope",
                    "fit_minus_oof_auc", "flags"]].to_string(index=False))


def load_candidate(spec):
    run_id, _, candidate = spec.partition(":")
    scores = pd.read_csv(config.PRED_DIR / f"cv_{run_id}_scores.csv")
    oof = scores.loc[scores["split"].eq("oof")]
    if not candidate:
        names = oof["candidate"].unique()
        if len(names) != 1:
            raise ValueError(f"{run_id} has several candidates; name one as {run_id}:<candidate>.")
        candidate = names[0]
    rows = oof.loc[oof["candidate"].eq(candidate)]
    if rows.empty:
        raise ValueError(f"{run_id} has no candidate named {candidate}.")
    return f"{run_id}:{candidate}", rows


def compare_runs(challenger_spec, reference_spec):
    challenger, reference = load_candidate(challenger_spec), load_candidate(reference_spec)
    summary, folds = paired_cv_comparison(challenger, reference)
    safe = lambda name: name.replace(":", "-")
    path = config.METRICS_DIR / f"cv_compare_{safe(challenger[0])}_vs_{safe(reference[0])}.csv"
    if path.exists():
        print(f"Skipping {path.name}: it already exists.")
    else:
        folds.assign(**summary).to_csv(path, mode="x", index=False, float_format="%.8f")
    print(pd.Series(summary).to_string())


def track_validation():
    train_rate = load_model_split("train", [])[TARGET].mean()
    shots = load_model_split("val", segment_columns())
    predictions = load_predictions(shots)
    rows = []
    for name, pred in predictions.items():
        row = {**evaluate(shots[TARGET], pred, name), **tracking_metrics(shots[TARGET], pred, train_rate)}
        rows.append(row)
    tracking = pd.DataFrame(rows)
    tracking["flags"] = [review_flags(row) for row in tracking.to_dict("records")]
    tracking = tracking.sort_values("log_loss", kind="stable")
    segments = segment_table(shots, predictions)
    tracking.to_csv(config.METRICS_DIR / "validation_tracking.csv", index=False, float_format="%.8f")
    segments.to_csv(config.METRICS_DIR / "validation_by_segment.csv", index=False, float_format="%.8f")
    print(tracking[["model", "log_loss", "log_loss_skill", "auc", "top_decile_goal_share",
                    "calibration_slope", "xg_p10", "xg_p90", "flags"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cv-run", action="append", default=[], help="A saved CV run ID, e.g. linear_reference.")
    parser.add_argument("--validation", action="store_true", help="Track the 2025-26 validation predictions.")
    parser.add_argument("--list-flags", action="store_true", help="Print what each review flag means.")
    parser.add_argument("--compare", nargs=2, action="append", default=[], metavar=("CHALLENGER", "REFERENCE"),
                        help="Two RUN:CANDIDATE specs scored on the same folds. Repeat for more pairs.")
    args = parser.parse_args()
    if args.list_flags:
        for name, meaning in FLAG_RULES.items():
            print(f"{name}: {meaning}")
    if not args.cv_run and not args.validation and not args.compare:
        if not args.list_flags:
            parser.error("Give --validation, --cv-run or --compare.")
        return
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    if args.cv_run:
        development = load_model_split("train", segment_columns())
        if not np.isfinite(development[SEGMENT_COLUMNS].to_numpy(dtype=float)).all():
            raise ValueError("Segment columns contain missing values.")
        for run_id in args.cv_run:
            track_cv_run(run_id, development)
    if args.validation:
        track_validation()
    for challenger, reference in args.compare:
        compare_runs(challenger, reference)


if __name__ == "__main__":
    main()
