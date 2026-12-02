"""Load the shared historical feature list and prepared model cohorts."""

import json

import pandas as pd

from xg_utils import config
from xg_utils.features import KEYS, TARGET, feature_columns


def load_feature_columns():
    manifest = json.loads((config.PROCESSED_DIR / "feature_manifest.json").read_text(encoding="utf-8"))
    columns = feature_columns(manifest["category_levels"])
    splits = {"train": config.TRAIN_SEASONS, "val": config.VAL_SEASONS}
    if columns != manifest["features"] or splits != manifest["splits"]:
        raise ValueError("Feature definitions or season splits changed. Rerun prepare_data.py.")
    return columns


def load_model_split(name, columns):
    """Read features, join keys, and labels from one prepared historical split."""
    seasons = {"train": config.TRAIN_SEASONS, "val": config.VAL_SEASONS}[name]
    path = config.PROCESSED_DIR / f"{name}.csv"
    shots = pd.read_csv(path, usecols=KEYS + [TARGET] + columns)
    if set(shots["season"]) != set(seasons) or shots.duplicated(KEYS).any():
        raise ValueError(f"Unexpected seasons or duplicate shot keys in {path.name}.")
    return shots
