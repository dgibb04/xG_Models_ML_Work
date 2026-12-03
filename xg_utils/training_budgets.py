"""Reusable training-shot membership for matched data-budget experiments."""

from hashlib import file_digest
import gzip
import json
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from xg_utils import config
from xg_utils.cross_validation import (
    CALIBRATION_GAME_FRACTION, assert_disjoint_games, game_groups, make_folds, select_shots,
)
from xg_utils.features import KEYS, TARGET

SAMPLE_SIZES = (20_000, 50_000)
BUDGETS = ("20000", "50000", "full")
POLICIES = ("oof", "holdout")
CALIBRATION_SHOTS = 5_000


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def membership_checksum(path):
    """Fingerprint the CSV content independently of gzip packaging."""
    with gzip.open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate_plan_id(plan_id):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", plan_id):
        raise ValueError("Plan IDs must contain lowercase letters, digits, hyphens or underscores.")


def plan_paths(plan_id):
    validate_plan_id(plan_id)
    root = config.PROCESSED_DIR / "training_budgets" / plan_id
    return root, config.METRICS_DIR / f"training_budgets_{plan_id}_manifest.json", (
        config.METRICS_DIR / f"training_budgets_{plan_id}_audit.csv"
    )


def stages(train, validation):
    """Yield identifiers, eligible fitting shots, assessment shots and sampling seeds."""
    for fold, (fit, assess) in enumerate(make_folds(train, "grouped"), start=1):
        yield f"grouped_{fold}", train.iloc[fit], train.iloc[assess], config.RANDOM_STATE + fold
    for fit, assess in make_folds(train, "forward"):
        season = int(train.iloc[assess]["season"].min())
        yield f"forward_{season}", train.iloc[fit], train.iloc[assess], config.RANDOM_STATE + season
    yield "season_validation", train, validation, config.RANDOM_STATE


def nested_ranks(pool, seed, sample_sizes=SAMPLE_SIZES):
    """Rank shots so the short samples nest and approximate the pool's goal rate."""
    small, large = sample_sizes
    if not pool.index.is_unique or not 0 < small < large <= len(pool):
        raise ValueError("The fitting pool needs unique rows and room for both sample sizes.")
    first = select_shots(pool, small, seed)
    remaining = pool.loc[~pool.index.isin(first.index)]
    goals = int(pool[TARGET].sum())
    target_goals = (2 * large * goals + len(pool)) // (2 * len(pool))
    add_goals = target_goals - int(first[TARGET].sum())
    add_nongoals = large - small - add_goals
    rng = np.random.default_rng(seed)
    additions = np.concatenate([
        rng.choice(remaining.index[remaining[TARGET].eq(value)], size=count, replace=False)
        for value, count in ((1, add_goals), (0, add_nongoals))
    ])
    chosen = first.index.append(pd.Index(rng.permutation(additions)))
    last = pool.index[~pool.index.isin(chosen)]
    order = chosen.append(last)
    return pd.Series(np.arange(1, len(pool) + 1), index=order, name="rank").reindex(pool.index)


def build_membership(outer_fit, assessment, seed):
    """Build one keyed membership table and return its held-out calibration shots."""
    if set(outer_fit["season"]) - set(config.TRAIN_SEASONS):
        raise ValueError("Only development seasons may supply fitting shots.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=CALIBRATION_GAME_FRACTION, random_state=seed)
    fit_idx, calibration_idx = next(splitter.split(outer_fit, groups=game_groups(outer_fit)))
    holdout_fit = outer_fit.iloc[fit_idx]
    held_calibration = outer_fit.iloc[calibration_idx]
    assert_disjoint_games({"fit": holdout_fit, "calibration": held_calibration, "assessment": assessment})
    calibration = select_shots(held_calibration, CALIBRATION_SHOTS, seed)
    fit = outer_fit[KEYS].assign(
        role="fit",
        oof_rank=nested_ranks(outer_fit, seed).to_numpy(),
        holdout_rank=nested_ranks(holdout_fit, seed).reindex(outer_fit.index, fill_value=0).to_numpy(),
        calibration_rank=pd.Series(
            np.arange(1, len(calibration) + 1), index=calibration.index
        ).reindex(outer_fit.index, fill_value=0).to_numpy(),
    )
    assess = assessment[KEYS].assign(role="assessment", oof_rank=0, holdout_rank=0, calibration_rank=0)
    return pd.concat([fit, assess], ignore_index=True)


def select_budget(membership, budget, policy="oof"):
    """Return ordered fitting, calibration and assessment shot keys from a plan table."""
    budget = str(budget)
    if budget not in BUDGETS or policy not in POLICIES:
        raise ValueError(f"Use budgets {BUDGETS} and calibration policies {POLICIES}.")
    rank = f"{policy}_rank"
    fit = membership.loc[membership[rank].gt(0)]
    if budget != "full":
        size = int(budget)
        fit = fit.loc[fit[rank].le(size)].sort_values(rank)
        if len(fit) != size:
            raise ValueError(f"Expected {size:,} fitting shots, found {len(fit):,}.")
    calibration = membership.iloc[:0]
    if policy == "holdout":
        calibration = membership.loc[membership["calibration_rank"].gt(0)].sort_values("calibration_rank")
        if len(calibration) != CALIBRATION_SHOTS:
            raise ValueError("The fixed calibration sample has an unexpected size.")
    assessment = membership.loc[membership["role"].eq("assessment")]
    return {
        name: rows[KEYS].reset_index(drop=True)
        for name, rows in (("fit", fit), ("calibration", calibration), ("assessment", assessment))
    }


def load_budget(stage, budget, policy="oof", plan_id="v1"):
    """Read a prepared stage, check the file fingerprint and return its shot keys."""
    root, manifest_path, _ = plan_paths(plan_id)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if stage not in manifest["stages"]:
        raise ValueError(f"Unknown stage {stage!r}. Choose from {list(manifest['stages'])}.")
    path = root / f"{stage}.csv.gz"
    if membership_checksum(path) != manifest["stages"][stage]["csv_sha256"]:
        raise ValueError(f"Budget membership checksum mismatch for {stage}.")
    return select_budget(pd.read_csv(path), budget, policy)
