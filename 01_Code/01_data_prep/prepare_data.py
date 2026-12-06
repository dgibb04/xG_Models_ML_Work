"""Prepare model inputs and run the state audit before training."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xg_utils import config
from xg_utils.features import (
    GAME_KEYS, NUMERIC, TARGET, category_levels, encode, feature_columns, prepare_shots,
    read_shots, state_summary,
)


def source_path(stem):
    for extension in (".csv", ".zip"):
        candidate = config.RAW_DIR / (stem + extension)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Place {stem}.csv or {stem}.zip in {config.RAW_DIR}.")


def sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def prepare_splits(raw, splits):
    prepared, summary = {}, []
    for name, seasons in splits.items():
        subset = raw.loc[raw["season"].isin(seasons)]
        if set(subset["season"]) != set(seasons):
            raise ValueError(f"{name} is missing one of its required seasons: {seasons}.")
        shots, audit = prepare_shots(subset)
        summary.append({
            "split": name, "seasons": "/".join(map(str, seasons)),
            "games": shots[GAME_KEYS].drop_duplicates().shape[0], "shots": len(shots),
            "goals": int(shots[TARGET].sum()), "goal_rate": shots[TARGET].mean(), **audit,
        })
        prepared[name] = shots
    return prepared, pd.DataFrame(summary)


def save_outputs(prepared, summary, levels, audit_dir):
    audit_dir.mkdir(parents=True, exist_ok=True)
    state_counts, numeric_stats = [], []
    for split, shots in prepared.items():
        encoded = encode(shots, levels)
        encoded.to_csv(config.PROCESSED_DIR / f"{split}.csv", index=False)
        state_counts.append(state_summary(shots, split))
        stats = shots[NUMERIC].describe(percentiles=[.5, .99]).T
        numeric_stats.append(stats[["min", "50%", "99%", "max"]].rename_axis("feature").reset_index().assign(split=split))
        for category, values in levels.items():
            unseen = shots[category].notna() & ~shots[category].isin(values)
            summary.loc[summary["split"].eq(split), f"unseen_{category}"] = int(unseen.sum())
    summary = summary.astype({f"unseen_{name}": "int64" for name in levels})
    summary.to_csv(audit_dir / "data_audit.csv", index=False, float_format="%.8f")
    pd.concat(state_counts, ignore_index=True).to_csv(
        audit_dir / "state_audit.csv", index=False, float_format="%.8f"
    )
    pd.concat(numeric_stats, ignore_index=True).to_csv(
        audit_dir / "numeric_audit.csv", index=False, float_format="%.8f"
    )
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Prepare the frozen final holdout only.")
    args = parser.parse_args()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = config.PROCESSED_DIR / "feature_manifest.json"
    if args.test:
        date_path = config.RAW_DIR / "SNAPSHOT_DATE.txt"
        if not date_path.is_file() or date_path.read_text(encoding="utf-8").strip() != config.TEST_SNAPSHOT_DATE:
            raise ValueError(f"Record the shared {config.TEST_SNAPSHOT_DATE} snapshot in {date_path}.")
        source = source_path(config.TEST_STEM)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw = read_shots(source)
        if set(raw["season"]) != set(config.TEST_SEASONS):
            raise ValueError("The snapshot must contain only the final holdout season.")
        prepared, summary = prepare_splits(raw, {"test": config.TEST_SEASONS})
        save_outputs(prepared, summary, manifest["category_levels"], config.PROCESSED_DIR / "test_audit")
        (config.PROCESSED_DIR / "test_audit" / "snapshot.json").write_text(
            json.dumps({
                "date": config.TEST_SNAPSHOT_DATE, "file": source.name, "sha256": sha256(source),
                "prepared_sha256": sha256(config.PROCESSED_DIR / "test.csv"),
            }, indent=2)
            + "\n", encoding="utf-8"
        )
        return

    source = source_path(config.HISTORICAL_STEM)
    splits = {"train": config.TRAIN_SEASONS, "val": config.VAL_SEASONS}
    prepared, summary = prepare_splits(read_shots(source), splits)
    levels = category_levels(prepared["train"])
    save_outputs(prepared, summary, levels, config.METRICS_DIR)
    manifest = {
        "source": source.name, "sha256": sha256(source), "splits": splits,
        "category_levels": levels, "features": feature_columns(levels),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
