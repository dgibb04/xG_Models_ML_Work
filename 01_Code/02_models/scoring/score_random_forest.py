"""Fit the locked random forest and save probabilities for the 2025-26 validation season."""

import argparse
import json
from pathlib import Path
import sys

from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from xg_utils import config
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import KEYS, TARGET
from xg_utils.report_staging import staging_directory

LOCKED_MANIFEST = "cv_random_forest_refine_manifest.json"
LOCKED_CANDIDATE = "candidate_1"


def locked_parameters():
    path = config.METRICS_DIR / LOCKED_MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["model"] != "random_forest" or manifest["scaling"] != "none" or manifest["dropped_features"]:
        raise ValueError(f"Unexpected model or feature setup in {path.name}.")
    return manifest["candidates"][LOCKED_CANDIDATE]


def fit_locked_forest(train, columns):
    model = RandomForestClassifier(**locked_parameters())
    return model.fit(train[columns], train[TARGET])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = config.PRED_DIR / "random_forest_val.csv"
    if output.exists():
        parser.error(f"Validation predictions already exist at {output}.")

    columns = load_feature_columns()
    train = load_model_split("train", columns)
    val = load_model_split("val", columns)
    model = fit_locked_forest(train, columns)
    predictions = val[KEYS].assign(pred=model.predict_proba(val[columns])[:, 1])

    output.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(output.parent) as temporary:
        staged = Path(temporary) / output.name
        predictions.to_csv(staged, index=False)
        output.hardlink_to(staged)
    print(f"Saved {len(predictions):,} validation predictions to {output}")


if __name__ == "__main__":
    main()
