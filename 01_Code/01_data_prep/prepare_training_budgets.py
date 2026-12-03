"""Prepare 20k, 50k and full fitting-shot lists without training any models."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xg_utils import config
from xg_utils.data import load_model_split
from xg_utils.features import GAME_KEYS, KEYS, TARGET
from xg_utils.training_budgets import (
    BUDGETS, CALIBRATION_SHOTS, POLICIES, build_membership, checksum, membership_checksum, plan_paths,
    select_budget, stages,
)


def describe(keys, labels):
    tagged = keys.merge(labels, on=KEYS, how="left", sort=False, validate="one_to_one")
    if tagged[TARGET].isna().any():
        raise ValueError("A planned shot has no corresponding prepared goal label.")
    return {"shots": len(keys), "goals": int(tagged[TARGET].sum()),
            "games": keys[GAME_KEYS].drop_duplicates().shape[0]}


def stage_memberships(staging, train, validation):
    labels = pd.concat([train, validation], ignore_index=True)
    audit, stage_records = [], {}
    for stage, fit, assessment, seed in stages(train, validation):
        membership = build_membership(fit, assessment, seed)
        path = staging / f"{stage}.csv.gz"
        membership.to_csv(path, index=False, lineterminator="\n",
                          compression={"method": "gzip", "compresslevel": 3, "mtime": 0})
        stage_records[stage] = {
            "csv_sha256": membership_checksum(path), "seed": seed,
            "fit_seasons": sorted(map(int, fit["season"].unique())),
            "assessment_seasons": sorted(map(int, assessment["season"].unique())),
        }
        for policy in POLICIES:
            for budget in BUDGETS:
                cohorts = select_budget(membership, budget, policy)
                stats = {f"{role}_{metric}": value for role, keys in cohorts.items()
                         for metric, value in describe(keys, labels).items()}
                audit.append({"stage": stage, "calibration_policy": policy, "budget": budget, **stats})
        print(f"{stage}: {len(fit):,} eligible fitting shots, {len(assessment):,} assessment shots.", flush=True)
    return pd.DataFrame(audit), stage_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-id", default="v1", help="Use a new ID when preparing a changed plan.")
    args = parser.parse_args()
    root, manifest_path, audit_path = plan_paths(args.plan_id)
    if root.exists():
        raise ValueError("The local membership files already exist for this plan ID.")
    if manifest_path.exists() != audit_path.exists():
        raise ValueError("The plan manifest and audit must both be present for a replay.")
    replay = manifest_path.is_file()

    train, validation = (load_model_split(name, []) for name in ("train", "val"))
    root.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temporary:
        staging = Path(temporary)
        audit, stage_records = stage_memberships(staging, train, validation)
        if replay:
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            saved_audit = pd.read_csv(audit_path)
            if saved["stages"] != stage_records or not saved_audit.equals(audit):
                raise ValueError("This replay differs from the saved plan. Use a new plan ID for changed data.")
        else:
            write_plan_records(args.plan_id, manifest_path, audit_path, audit, stage_records)
        root.mkdir()
        for stage in stage_records:
            path = staging / f"{stage}.csv.gz"
            path.replace(root / path.name)
    print(f"Cohort plan saved to {root.relative_to(config.ROOT)}.")


def write_plan_records(plan_id, manifest_path, audit_path, audit, stage_records):
    file = Path(__file__).resolve()
    source = json.loads((config.PROCESSED_DIR / "feature_manifest.json").read_text(encoding="utf-8"))
    code = [file, *(config.ROOT / "xg_utils" / name for name in (
        "config.py", "data.py", "features.py", "cross_validation.py", "training_budgets.py"
    ))]
    manifest = {
        "plan_id": plan_id,
        "command": ["python", file.relative_to(config.ROOT).as_posix(), "--plan-id", plan_id],
        "code_sha256": {item.relative_to(config.ROOT).as_posix(): checksum(item) for item in code},
        "historical_source": {"file": source["source"], "sha256": source["sha256"]},
        "prepared_sha256": {name: checksum(config.PROCESSED_DIR / name) for name in ("train.csv", "val.csv")},
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "development_seasons": config.TRAIN_SEASONS,
        "comparison_seasons": config.VAL_SEASONS,
        "seed": config.RANDOM_STATE,
        "budgets": list(BUDGETS),
        "holdout_calibration_shots": CALIBRATION_SHOTS,
        "stages": stage_records,
    }
    audit.to_csv(audit_path, index=False, mode="x")
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
