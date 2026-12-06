"""Fit the locked MLP and save probabilities for the 2025-26 validation season."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cross_validate import checksum, load_development_cohort
from xg_utils import config
from xg_utils.cross_validation import (
    assert_disjoint_games, cohort_fingerprints, fit_mlp_with_early_stopping, fold_features,
    scale_fold_features, split_games,
)
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import KEYS, TARGET

LOCKED_MANIFEST = "cv_mlp_refine_manifest.json"
LOCKED_CANDIDATE = "candidate_4"


def save_outputs(predictions, record, output, run_record):
    output.parent.mkdir(parents=True, exist_ok=True)
    run_record.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as pred_dir, TemporaryDirectory(dir=run_record.parent) as run_dir:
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
    parser.parse_args()
    output = config.PRED_DIR / "mlp_val.csv"
    run_record = config.METRICS_DIR / "mlp_validation_manifest.json"
    for path in (output, run_record):
        if path.exists():
            parser.error(f"Validation output already exists at {path}.")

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
    save_outputs(predictions, record, output, run_record)
    print(f"Selected epoch {training['best_epoch']} and saved {len(predictions):,} predictions to {output}")


if __name__ == "__main__":
    main()
