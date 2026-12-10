"""Fit the locked MLP and save probabilities for the 2025-26 validation season."""

import argparse
import json
from pathlib import Path
import sys

from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

SCRIPT_PATH = Path(__file__).resolve()
sys.path[:0] = [str(SCRIPT_PATH.parents[3]), str(SCRIPT_PATH.parents[1])]
from development.cross_validate import checksum, load_development_cohort
from xg_utils import config
from xg_utils.cross_validation import (
    assert_disjoint_games, cohort_fingerprints, fit_mlp_with_early_stopping, fold_features,
    scale_fold_features, split_games,
)
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import KEYS, TARGET
from xg_utils.metrics import evaluate
from xg_utils.report_staging import staging_directory

LOCKED_MANIFEST = "cv_mlp_refine_manifest.json"
LOCKED_CANDIDATE = "candidate_4"


def save_outputs(predictions, record, output, run_record):
    output.parent.mkdir(parents=True, exist_ok=True)
    run_record.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(output.parent) as pred_dir, staging_directory(run_record.parent) as run_dir:
        staged_predictions = Path(pred_dir) / output.name
        staged_record = Path(run_dir) / run_record.name
        predictions.to_csv(staged_predictions, index=False)
        record["predictions_sha256"] = checksum(staged_predictions)
        staged_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        output.hardlink_to(staged_predictions)
        try:
            run_record.hardlink_to(staged_record)
        except OSError:
            output.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore-predictions", action="store_true",
                        help="Recover the missing prediction CSV using the saved validation manifest.")
    args = parser.parse_args()
    output = config.PRED_DIR / "mlp_val.csv"
    run_record = config.METRICS_DIR / "mlp_validation_manifest.json"
    if output.exists():
        parser.error(f"Validation output already exists at {output}.")
    if args.restore_predictions != run_record.exists():
        parser.error("Use --restore-predictions only when the validation manifest already exists.")

    path = config.METRICS_DIR / LOCKED_MANIFEST
    locked = json.loads(path.read_text(encoding="utf-8"))
    if locked["model"] != "mlp" or locked["scaling"] != "continuous" or locked["dropped_features"]:
        raise ValueError(f"Unexpected model or feature setup in {path.name}.")
    parameters = locked["candidates"][LOCKED_CANDIDATE]
    scaling = locked["scaling"]
    fraction = locked["early_stopping_game_fraction"]

    development, source = load_development_cohort()
    inner_fit, stopping = split_games(development, fraction, config.RANDOM_STATE)
    inner_cohorts = {"fit": inner_fit, "stop": stopping}
    assert_disjoint_games(inner_cohorts)
    inner_frames = fold_features(inner_fit, inner_cohorts, geometry_only=False, scaling=scaling)

    columns = load_feature_columns()
    train = load_model_split("train", columns)
    val = load_model_split("val", columns)
    frames = scale_fold_features({"fit": train[columns], "val": val[columns]}, scaling)
    with threadpool_limits(limits=4):
        model, training = fit_mlp_with_early_stopping(
            MLPClassifier(**parameters),
            (inner_frames["fit"].to_numpy(), inner_fit[TARGET]),
            (inner_frames["stop"].to_numpy(), stopping[TARGET]),
            (frames["fit"].to_numpy(), train[TARGET]),
        )
        probability = model.predict_proba(frames["val"].to_numpy())[:, 1]

    predictions = val[KEYS].assign(pred=probability)
    record = {
        "locked_manifest": LOCKED_MANIFEST,
        "locked_candidate": LOCKED_CANDIDATE,
        "source": source,
        "parameters": parameters,
        "scaling": scaling,
        "early_stopping_game_fraction": fraction,
        "split_seed": config.RANDOM_STATE,
        "cohorts": cohort_fingerprints({
            "fit": inner_fit, "stop": stopping, "refit": train, "validation": val,
        }),
        **training,
    }
    if args.restore_predictions:
        recorded = json.loads(run_record.read_text(encoding="utf-8"))
        expected_checksum = recorded.pop("predictions_sha256")
        if any(record[key] != recorded[key] for key in (
            "locked_manifest", "locked_candidate", "source", "parameters", "scaling",
            "early_stopping_game_fraction", "split_seed", "cohorts", "best_epoch",
        )):
            raise ValueError("The recovered MLP run differs from the recorded validation recipe.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with staging_directory(output.parent) as temporary:
            staged = Path(temporary) / output.name
            predictions.to_csv(staged, index=False)
            if checksum(staged) == expected_checksum:
                output.hardlink_to(staged)
            else:
                record["original_validation_manifest"] = run_record.name
                record["original_predictions_sha256"] = expected_checksum
                record["metrics"] = evaluate(val[TARGET], probability, "mlp")
                replay = run_record.with_name("mlp_validation_replay_manifest.json")
                save_outputs(predictions, record, output, replay)
                print("Saved the locked MLP replay with its own checksum and metrics.")
    else:
        save_outputs(predictions, record, output, run_record)
    print(f"Selected epoch {training['best_epoch']} and saved {len(predictions):,} predictions to {output}")


if __name__ == "__main__":
    main()
