"""Score hockeyR's public boosters on validation play-by-play and match audited shots."""

import argparse
import json
from pathlib import Path
import re

from build_prediction_matrix import checksum
import numpy as np
import pandas as pd
from scipy.special import expit
from xgboost import Booster, DMatrix

from xg_utils import config
from xg_utils.data import load_model_split
from xg_utils.features import KEYS, TARGET
from xg_utils.report_staging import staging_directory


FEATURE_SOURCE = "https://github.com/sportsdataverse/fastRhockey-nhl-data/blob/d2131bef3d1837d8af26b5dd36d08898998c00bf/hockeyR/R/prepare_xg_data.R"
PBP_SOURCE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nhl_pbp_lite/play_by_play_lite_2026.csv"
PBP_SHOTS = ("SHOT", "MISSED_SHOT", "GOAL")
PRIOR_EVENTS = (*PBP_SHOTS, "FACEOFF", "GIVEAWAY", "TAKEAWAY", "BLOCKED_SHOT", "HIT", "STOP", "PENALTY")
PBP_COLUMNS = (
    "season", "game_id", "event_idx", "event_id", "event_type", "secondary_type",
    "period_type", "period", "game_seconds", "x", "y", "x_fixed", "event_team_abbr",
    "home_abbr", "away_abbr", "home_skaters", "away_skaters", "shot_distance",
    "shot_angle", "empty_net", "strength_state", "event_player_1_id",
)
MATCH_KEYS = ["nhl_game_id", "period", "clock_seconds", "shot_event", "shooting_team", "shooter_id"]


def model_features(pbp):
    """Translate the public preparation helper for the modern NHL play-by-play schema."""
    keep = (pbp["period_type"].ne("SHOOTOUT") & pbp["event_type"].ne("CHANGE")
            & pbp["secondary_type"].fillna("").ne("Penalty Shot"))
    rows = pbp.loc[keep].sort_values(["game_id", "event_idx"], kind="stable").copy()
    home = rows["event_team_abbr"].eq(rows["home_abbr"])
    away = rows["event_team_abbr"].eq(rows["away_abbr"])
    relative_x = rows["x_fixed"].where(home, -rows["x_fixed"]).where(home | away)
    event_zone = pd.Series(pd.NA, index=rows.index, dtype="string")
    event_zone.loc[rows["x"].between(-25, 25)] = "NZ"
    outside_neutral = rows["x"].notna() & ~rows["x"].between(-25, 25)
    event_zone.loc[outside_neutral & relative_x.lt(-25)] = "DZ"
    event_zone.loc[outside_neutral & relative_x.gt(25)] = "OZ"
    rows["event_zone"] = event_zone
    previous = rows.groupby(["game_id", "period"], sort=False)[
        ["event_type", "game_seconds", "x", "y", "event_zone"]
    ].shift()
    rows = rows.loc[rows["event_type"].isin(PBP_SHOTS) & previous["event_type"].isin(PRIOR_EVENTS)].copy()
    previous = previous.loc[rows.index]
    prior_type, prior_zone = previous["event_type"], previous["event_zone"]
    time_since = rows["game_seconds"] - previous["game_seconds"]
    cross_ice = ((previous["y"].gt(3) & rows["y"].lt(-3)) | (previous["y"].lt(-3) & rows["y"].gt(3)))
    cross_quick = cross_ice & time_since.le(2)
    home_advantage = rows["home_skaters"] - rows["away_skaters"]
    start_year = rows["season"].astype(str).str[:4].astype(int)
    features = rows[["shot_distance", "shot_angle"]].assign(
        empty_net=rows["empty_net"].eq(True).astype(int),
        time_since_last=time_since,
        last_x=previous["x"],
        last_y=previous["y"],
        distance_from_last=np.hypot(rows["x"] - previous["x"], rows["y"] - previous["y"]).round(1),
        era_2011_2013=start_year.between(2010, 2012).astype(int),
        era_2014_2018=start_year.between(2013, 2017).astype(int),
        era_2019_2021=start_year.between(2018, 2020).astype(int),
        era_2022_on=start_year.ge(2021).astype(int),
        total_skaters_on=rows["home_skaters"] + rows["away_skaters"],
        event_team_advantage=home_advantage.where(home.loc[rows.index], -home_advantage),
        rebound=(prior_type.isin(PBP_SHOTS) & time_since.le(2)).astype(int),
        rush=(prior_zone.isin(["NZ", "DZ"]) & time_since.le(4)).astype(int),
        cross_ice_event=(prior_zone.eq("OZ") & cross_quick).astype(float),
    )
    for raw_type in rows["secondary_type"].dropna().unique():
        name = re.sub(r"[^a-z0-9]+", "_", raw_type.lower()).strip("_")
        column = name
        suffix = 2
        while column in features:
            column = f"{name}_{suffix}"
            suffix += 1
        features[column] = rows["secondary_type"].eq(raw_type).astype(int)
    for event in PRIOR_EVENTS:
        features[f"last_{event.lower()}"] = prior_type.eq(event).astype(int)
    return rows, features


def score_pbp(pbp, assets):
    rows, features = model_features(pbp)
    scored = []
    weights = {}
    for name, mask in (("5v5", rows["strength_state"].eq("5v5")),
                       ("st", rows["strength_state"].notna() & rows["strength_state"].ne("5v5"))):
        model = Booster(model_file=assets / f"xg_model_{name}.json")
        selected = features.loc[mask].reindex(columns=model.feature_names, fill_value=0)
        margin = model.predict(DMatrix(selected, feature_names=model.feature_names), output_margin=True)
        objective = json.loads(model.save_config())["learner"]["objective"]
        if objective["name"] != "binary:logistic":
            raise ValueError(f"Unexpected objective for the hockeyR {name} booster.")
        weights[name] = float(objective["reg_loss_param"]["scale_pos_weight"])
        scored.append(rows.loc[mask].assign(
            pred=expit(margin),
            weight_adjusted=expit(margin - np.log(weights[name])),
        ))
    return pd.concat(scored, ignore_index=True), weights


def align_with_moneypuck(scored):
    shots = load_model_split("val", [])[KEYS + [TARGET]]
    feature_manifest = json.loads((config.PROCESSED_DIR / "feature_manifest.json").read_text(encoding="utf-8"))
    source = config.RAW_DIR / feature_manifest["source"]
    if source.stem != config.HISTORICAL_STEM or checksum(source) != feature_manifest["sha256"]:
        raise ValueError("The historical MoneyPuck source no longer matches the prepared cohort.")
    columns = KEYS + ["period", "time", "event", "teamCode", "shooterPlayerId"]
    raw = pd.read_csv(source, usecols=columns)
    raw = raw.loc[raw["season"].isin(config.VAL_SEASONS)]
    match = shots.merge(raw, on=KEYS, how="left", validate="one_to_one")
    match["nhl_game_id"] = match["season"] * 1_000_000 + match["game_id"]
    match = match.rename(columns={
        "time": "clock_seconds", "event": "shot_event", "teamCode": "shooting_team", "shooterPlayerId": "shooter_id",
    })
    external = scored.rename(columns={
        "game_id": "nhl_game_id", "game_seconds": "clock_seconds", "event_type": "shot_event",
        "event_team_abbr": "shooting_team", "event_player_1_id": "shooter_id",
    })
    external["shot_event"] = external["shot_event"].replace({"MISSED_SHOT": "MISS"})
    match = match.dropna(subset=MATCH_KEYS)
    external = external.dropna(subset=MATCH_KEYS)
    match = match.loc[~match.duplicated(MATCH_KEYS, keep=False)]
    external = external.loc[~external.duplicated(MATCH_KEYS, keep=False)]
    joined = match.merge(external[MATCH_KEYS + ["pred", "weight_adjusted"]], on=MATCH_KEYS,
                         validate="one_to_one")
    if joined.empty or not joined["pred"].between(0, 1).all():
        raise ValueError("No valid hockeyR shot matches were found.")
    return joined[KEYS + ["pred", "weight_adjusted"]], len(shots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    assets = config.ROOT / "02_Data" / "external" / "hockeyR"
    source = assets / "play_by_play_lite_2026.csv"
    output_dir = config.PROCESSED_DIR / "stacking_candidates" / "hockeyr_benchmark_v2"
    if output_dir.exists():
        parser.error(f"{output_dir} already exists.")

    events = pd.read_csv(source, usecols=PBP_COLUMNS, low_memory=False)
    game_ids = events["game_id"]
    regular = (game_ids // 10_000) % 100 == 2
    if set(events["season"].astype(int)) != {20252026}:
        raise ValueError("hockeyR benchmark input must be the 2025–26 season only.")
    scored, weights = score_pbp(events.loc[regular], assets)
    predictions, total = align_with_moneypuck(scored)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(output_dir.parent) as scratch:
        staged = Path(scratch) / output_dir.name
        staged.mkdir()
        raw_path = staged / "validation_raw.csv"
        adjusted_path = staged / "validation_weight_adjusted.csv"
        predictions[KEYS + ["pred"]].to_csv(raw_path, index=False)
        predictions[KEYS + ["weight_adjusted"]].rename(columns={"weight_adjusted": "pred"}).to_csv(
            adjusted_path, index=False,
        )
        manifest = {
            "method": "Python translation of hockeyR preparation for the SportsDataverse modern NHL feed",
            "feature_reference": FEATURE_SOURCE,
            "play_by_play": {"url": PBP_SOURCE, "sha256": checksum(source)},
            "boosters": {name: checksum(assets / name) for name in ("xg_model_5v5.json", "xg_model_st.json")},
            "match_columns": MATCH_KEYS, "validation_shots": total, "matched_shots": len(predictions),
            "weight_adjustment": "Subtract log(scale_pos_weight) from the raw margin before the sigmoid",
            "scale_pos_weight": weights,
            "raw_predictions_sha256": checksum(raw_path),
            "weight_adjusted_predictions_sha256": checksum(adjusted_path),
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(output_dir)
    print(f"hockeyR joined on {len(predictions):,} of {total:,} validation shots.")


if __name__ == "__main__":
    main()
