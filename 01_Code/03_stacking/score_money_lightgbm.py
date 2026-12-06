"""Train one CPU LightGBM candidate inspired by xg-puck-benchmark on the shared shots."""

import argparse
import json
from pathlib import Path

from build_prediction_matrix import checksum
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from xg_utils import config
from xg_utils.cross_validation import assert_disjoint_games, cohort_fingerprints, make_folds, split_games
from xg_utils.data import load_model_split
from xg_utils.features import KEYS, NUMERIC, RAW_COLUMNS, TARGET, prepare_shots
from xg_utils.metrics import evaluate
from xg_utils.report_staging import staging_directory


UPSTREAM = "https://github.com/adambloebaum/xg-puck-benchmark"
EXTRA_NUMERIC = (
    "shotAnglePlusRebound", "shotAngleReboundRoyalRoad", "shotAnglePlusReboundSpeed",
    "lastEventShotAngle", "lastEventShotDistance", "timeSinceFaceoff",
    "shooterTimeOnIceSinceFaceoff", "timeDifferenceSinceChange", "averageRestDifference",
    "shootingTeamForwardsOnIce", "defendingTeamForwardsOnIce", "shootingTeamAverageTimeOnIce",
    "defendingTeamAverageTimeOnIce", "shootingTeamMaxTimeOnIce", "defendingTeamMaxTimeOnIce",
    "defendingTeamMinTimeOnIce", "defendingTeamAverageTimeOnIceOfDefencemen",
    "shootingTeamAverageTimeOnIceOfForwards",
)
CATEGORICAL = ("shotType", "lastEventCategory", "playerPositionThatDidEvent", "shooterLeftRight")
PRE_SHOT_FEATURES = (
    *NUMERIC, *EXTRA_NUMERIC, *CATEGORICAL, "arena_distance", "arena_angle", "seconds_left",
    "last_event_same_team", "delta_x", "delta_y", "cross_ice",
)
EXTRA_RAW = (
    *EXTRA_NUMERIC, *CATEGORICAL, "arenaAdjustedXCord", "arenaAdjustedYCord", "time",
    "lastEventxCord_adjusted", "lastEventyCord_adjusted",
)
PARAMETERS = {
    "max_depth": 6, "num_leaves": 31, "learning_rate": 0.04, "subsample": 0.85,
    "subsample_freq": 1, "colsample_bytree": 0.8, "min_child_samples": 25, "reg_lambda": 2,
    "n_jobs": 4, "random_state": config.RANDOM_STATE, "device_type": "cpu",
    "deterministic": True, "force_col_wise": True, "verbosity": -1,
}
MAX_TREES = 1600
PATIENCE = 50
STOP_FRACTION = 0.2


def load_shots(split_names=("train", "val")):
    manifest = json.loads((config.PROCESSED_DIR / "feature_manifest.json").read_text(encoding="utf-8"))
    source = config.RAW_DIR / manifest["source"]
    if source.stem != config.HISTORICAL_STEM or checksum(source) != manifest["sha256"]:
        raise ValueError("The historical source differs from the prepared data manifest.")
    keep_columns = list(dict.fromkeys([*RAW_COLUMNS, *EXTRA_RAW]))
    raw = pd.read_csv(source, usecols=keep_columns, low_memory=False)
    splits = {}
    historical_splits = {"train": config.TRAIN_SEASONS, "val": config.VAL_SEASONS}
    for name in split_names:
        seasons = historical_splits[name]
        rows, _ = prepare_shots(raw.loc[raw["season"].isin(seasons)])
        rows = rows.reset_index(drop=True)
        if not rows[KEYS + [TARGET]].equals(load_model_split(name, [])[KEYS + [TARGET]]):
            raise ValueError(f"The raw {name} cohort differs from the shared prepared shots.")
        splits[name] = rows
    return splits, {"file": source.name, "sha256": manifest["sha256"]}


def feature_frame(shots):
    shot_x = shots["arenaAdjustedXCord"]
    shot_y = shots["arenaAdjustedYCord"] * np.where(shot_x.lt(0), -1, 1)
    to_net = 89 - shot_x.abs()
    previous_y = shots["lastEventyCord_adjusted"]
    period_end = np.where(shots["period"].le(3), shots["period"] * 1200, 3900)
    return shots[[*NUMERIC, *EXTRA_NUMERIC, *CATEGORICAL]].assign(
        arena_distance=np.hypot(to_net, shot_y),
        arena_angle=np.degrees(np.arctan2(shot_y.abs(), to_net)),
        seconds_left=np.clip(period_end - shots["time"], 0, 1200),
        last_event_same_team=shots["lastEventTeam"].eq(shots["team"]).astype(int),
        delta_x=shots["xCordAdjusted"] - shots["lastEventxCord_adjusted"],
        delta_y=shots["yCordAdjusted"] - previous_y,
        cross_ice=(shots["yCordAdjusted"] * previous_y).lt(0).astype(int),
    )[list(PRE_SHOT_FEATURES)]


def encode_roles(fit, assessment):
    frames = [fit.copy(), assessment.copy()]
    for column in CATEGORICAL:
        frames[0][column] = pd.Categorical(fit[column])
        categories = frames[0][column].cat.categories
        known = assessment[column].where(assessment[column].isin(categories))
        frames[1][column] = pd.Categorical(known, categories=categories)
    return frames


def predict_development_fit(development, assessment, development_x, assessment_x, seed,
                            *, parameters=PARAMETERS, diagnostics=False):
    fit, stop = split_games(development, STOP_FRACTION, seed)
    assert_disjoint_games({"early_fit": fit, "early_stop": stop, "assessment": assessment})
    fit_x, stop_x = encode_roles(development_x.loc[fit.index], development_x.loc[stop.index])
    tuning = lgb.LGBMClassifier(n_estimators=MAX_TREES, **parameters)
    tuning.fit(fit_x, fit[TARGET], eval_set=[(stop_x, stop[TARGET])],
               callbacks=[lgb.early_stopping(PATIENCE, verbose=False, first_metric_only=True)],
               eval_metric="binary_logloss")
    trees = int(tuning.best_iteration_)
    refit_x, scored_x = encode_roles(development_x, assessment_x)
    model = lgb.LGBMClassifier(n_estimators=trees, **parameters).fit(refit_x, development[TARGET])
    predictions = model.predict_proba(scored_x)[:, 1]
    if not (np.isfinite(predictions) & (predictions >= 0) & (predictions <= 1)).all():
        raise ValueError("LightGBM returned invalid probabilities.")
    details = {"trees": trees, "cohorts": cohort_fingerprints(
        {"early_fit": fit, "early_stop": stop, "refit": development, "assessment": assessment},
    )}
    if diagnostics:
        fit_predictions = model.predict_proba(refit_x)[:, 1]
        details["fit_auc"] = float(roc_auc_score(development[TARGET], fit_predictions))
        details["assessment_auc"] = float(roc_auc_score(assessment[TARGET], predictions))
    return predictions, details


def save_predictions(output_dir, oof, validation, manifest):
    root = output_dir.parent
    root.mkdir(parents=True, exist_ok=True)
    with staging_directory(root) as scratch:
        staged = Path(scratch) / output_dir.name
        staged.mkdir()
        for name, result in (("development_oof.csv", oof), ("validation.csv", validation)):
            path = staged / name
            result.to_csv(path, index=False)
            manifest[f"{name}_sha256"] = checksum(path)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = config.PROCESSED_DIR / "stacking_candidates"
    output_dir = root / "money_lightgbm_v1"
    if output_dir.exists():
        parser.error(f"{output_dir} already exists.")

    splits, source = load_shots()
    development, validation = splits["train"], splits["val"]
    development_x, validation_x = feature_frame(development), feature_frame(validation)
    oof, fold_details = [], []
    for fold, (fit, assess) in enumerate(make_folds(development, "grouped"), start=1):
        assessment = development.iloc[assess]
        predictions, details = predict_development_fit(
            development.iloc[fit], assessment, development_x.iloc[fit], development_x.iloc[assess],
            config.RANDOM_STATE + fold,
        )
        oof.append(assessment[KEYS + [TARGET]].assign(pred=predictions, fold=fold,
                                                     candidate="candidate_1", split="oof"))
        fold_details.append(details)
        print(f"Completed LightGBM fold {fold} with {details['trees']} trees.", flush=True)
    oof = pd.concat(oof, ignore_index=True)
    probability, validation_fit = predict_development_fit(
        development, validation, development_x, validation_x, config.RANDOM_STATE,
    )
    validation_predictions = validation[KEYS].assign(pred=probability)
    manifest = {
        "feature_reference": UPSTREAM, "source": source, "lightgbm_version": lgb.__version__,
        "scoring_script_sha256": checksum(Path(__file__)), "features": list(PRE_SHOT_FEATURES),
        "parameters": PARAMETERS, "early_stopping": {"patience": PATIENCE, "max_trees": MAX_TREES,
                                                    "held_game_fraction": STOP_FRACTION},
        "folds": fold_details, "validation_fit": validation_fit,
        "development_metrics": evaluate(oof[TARGET], oof["pred"], "money_lightgbm"),
        "validation_metrics": evaluate(validation[TARGET], probability, "money_lightgbm"),
    }
    save_predictions(output_dir, oof, validation_predictions, manifest)
    print(f"LightGBM validation log loss {manifest['validation_metrics']['log_loss']:.5f}", flush=True)


if __name__ == "__main__":
    main()
