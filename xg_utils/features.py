"""MoneyPuck feature definitions and checks shared across chronological splits."""

import numpy as np
import pandas as pd

KEYS = ["shotID", "game_id", "season"]
GAME_KEYS = ["season", "game_id"]
TARGET = "goal"
GEOMETRY = ["shotDistance", "shotAngleAbs"]
FLAGS = ["shotRebound", "shotRush", "offWing"]
CATEGORICAL = ["shotType", "lastEventCategory"]
NUMERIC = [
    *GEOMETRY, "xCordAdjusted", "yCordAdjusted",
    "timeSinceLastEvent", "distanceFromLastEvent", "speedFromLastEvent",
    *FLAGS, "shootingSkaters", "defendingSkaters", "scoreDiff", "period", "shooterTimeOnIce",
]
COUNTS = ["homeTeamGoals", "awayTeamGoals", "homeSkatersOnIce", "awaySkatersOnIce"]
METADATA = [*KEYS, TARGET, "xGoal"]
DERIVED = ["shotAngleAbs", "shootingSkaters", "defendingSkaters", "scoreDiff"]
RAW_COLUMNS = [
    *METADATA, "id", "isPlayoffGame", "shotOnEmptyNet", "event", "team",
    "teamCode", "homeTeamCode", "awayTeamCode", "lastEventTeam", *COUNTS, "shotAngle",
    *CATEGORICAL, *(column for column in NUMERIC if column not in DERIVED),
]
UNKNOWN = "UNKNOWN"


def read_shots(path):
    return pd.read_csv(path, usecols=RAW_COLUMNS)


def prepare_shots(raw):
    """Return eligible shots and counts from the audit of their raw season."""
    if not raw["isPlayoffGame"].isin([0, 1]).all():
        raise ValueError("Unexpected playoff flag.")
    regular = raw.loc[raw["isPlayoffGame"].eq(0)].copy()
    if not regular["event"].isin(["SHOT", "MISS", "GOAL"]).all():
        raise ValueError("Unexpected event in the regular-season shot export.")
    if not regular[TARGET].eq(regular["event"].eq("GOAL").astype(int)).all():
        raise ValueError("goal disagrees with event.")
    if not regular["shotOnEmptyNet"].isin([0, 1]).all():
        raise ValueError("Unexpected empty-net flag.")
    for key in (KEYS, [*GAME_KEYS, "id"]):
        if regular[key].isna().any().any() or regular.duplicated(key).any():
            raise ValueError(f"Missing or duplicate identifiers for {key}.")
    if not regular["team"].isin(["HOME", "AWAY"]).all():
        raise ValueError("Unexpected shot team perspective.")
    home_shot = regular["team"].eq("HOME")
    if not regular["teamCode"].eq(regular["homeTeamCode"].where(home_shot, regular["awayTeamCode"])).all():
        raise ValueError("Shot team code disagrees with HOME/AWAY.")
    counts = regular[COUNTS]
    if not np.isfinite(counts.to_numpy()).all() or counts.lt(0).any().any() or (counts % 1).ne(0).any().any():
        raise ValueError("Score and skater counts must be finite nonnegative integers.")
    if not regular["period"].isin([1, 2, 3, 4]).all():
        raise ValueError("Unexpected period in the regular-season shot export.")

    # Validate every available transition, including empty-net goals between retained shots.
    ordered = regular.sort_values([*GAME_KEYS, "id"])
    grouped = ordered.groupby(GAME_KEYS)
    score_matches = pd.Series(True, index=ordered.index)
    for side in ("HOME", "AWAY"):
        score = side.lower() + "TeamGoals"
        next_score = grouped[score].shift(-1)
        expected = ordered[score] + ordered[TARGET] * ordered["team"].eq(side)
        score_matches &= next_score.isna() | next_score.eq(expected)
    checked = grouped["id"].shift(-1).notna()

    shots = regular.loc[regular["shotOnEmptyNet"].eq(0)].copy()
    home_shot = shots["team"].eq("HOME")
    shots["scoreDiff"] = (shots["homeTeamGoals"] - shots["awayTeamGoals"]).where(
        home_shot, shots["awayTeamGoals"] - shots["homeTeamGoals"]
    )
    shots["shootingSkaters"] = shots["homeSkatersOnIce"].where(home_shot, shots["awaySkatersOnIce"])
    shots["defendingSkaters"] = shots["awaySkatersOnIce"].where(home_shot, shots["homeSkatersOnIce"])
    shots["shotAngleAbs"] = shots["shotAngle"].abs()
    if not shots[FLAGS].isin([0, 1]).all().all():
        raise ValueError("Unexpected rebound, rush or off-wing flag.")
    if not shots["shotAngleAbs"].between(0, 180).all() or not shots["shotDistance"].ge(0).all():
        raise ValueError("Missing or invalid shot geometry.")
    for column in ["timeSinceLastEvent", "distanceFromLastEvent", "speedFromLastEvent", "shooterTimeOnIce"]:
        if not shots[column].ge(0).all():
            raise ValueError(f"Missing or negative {column}.")
    if not np.isfinite(shots[NUMERIC].to_numpy()).all():
        raise ValueError("Non-finite numeric feature.")
    net_dx = (89 - shots["xCordAdjusted"]).abs()
    net_dy = shots["yCordAdjusted"].abs()
    distance_matches = np.isclose(shots["shotDistance"], np.hypot(net_dx, net_dy), atol=1e-5, rtol=0)
    angle_matches = np.isclose(
        shots["shotAngleAbs"], np.degrees(np.arctan2(net_dy, net_dx)), atol=1e-5, rtol=0
    )
    prior_team_attempt = (
        shots["lastEventTeam"].eq(shots["team"])
        & shots["lastEventCategory"].isin(["SHOT", "MISS"])
        & shots["timeSinceLastEvent"].le(3)
    )
    if not shots["xGoal"].between(0, 1).all():
        raise ValueError("Missing or out-of-range external xGoal.")
    if shots[TARGET].nunique() != 2:
        raise ValueError("Both goal and non-goal labels are required in each split.")

    audit = {
        "raw": len(raw),
        "playoff": len(raw) - len(regular),
        "empty_net": len(regular) - len(shots),
        "score_transitions_checked": int(checked.sum()),
        "score_transition_mismatches": int((~score_matches).sum()),
        "score_mismatches_after_goal": int((~score_matches & ordered[TARGET].eq(1)).sum()),
        "coordinate_distance_mismatches": int((~distance_matches).sum()),
        "coordinate_angle_mismatches": int((~angle_matches).sum()),
        "rebound_flag_mismatches": int((shots["shotRebound"].eq(1) & ~prior_team_attempt).sum()),
        "rush_flags_after_4s": int((shots["shotRush"].eq(1) & shots["timeSinceLastEvent"].gt(4)).sum()),
        "unusual_skater_counts": int((~shots[["shootingSkaters", "defendingSkaters"]].isin([3, 4, 5, 6])).any(axis=1).sum()),
        "shifts_at_least_180s": int(shots["shooterTimeOnIce"].ge(180).sum()),
        "missing_shot_type": int(shots["shotType"].isna().sum()),
        "missing_previous_event": int(shots["lastEventCategory"].isna().sum()),
    }
    if audit["score_mismatches_after_goal"]:
        raise ValueError("At least one recorded goal disagrees with the next shot's pre-shot score.")
    return shots, audit


def category_levels(train):
    """Fit the one-hot vocabulary on the training split."""
    return {name: sorted(set(train[name].dropna()) | {UNKNOWN}) for name in CATEGORICAL}


def feature_columns(levels):
    return NUMERIC + [f"{name}={level}" for name in CATEGORICAL for level in levels[name]]


def encode(shots, levels):
    parts = [shots[METADATA + NUMERIC]]
    for name in CATEGORICAL:
        values = shots[name].where(shots[name].isin(levels[name]), UNKNOWN)
        categories = pd.Categorical(values, categories=levels[name])
        one_hot = pd.get_dummies(categories, dtype="int8")
        one_hot.index = shots.index
        parts.append(one_hot.add_prefix(f"{name}="))
    return pd.concat(parts, axis=1)


def shot_states(shots):
    skaters = shots["shootingSkaters"] - shots["defendingSkaters"]
    states = pd.DataFrame({
        "skaters": shots["shootingSkaters"].astype(str) + "v" + shots["defendingSkaters"].astype(str),
        "manpower": np.select([skaters.gt(0), skaters.lt(0)], ["advantage", "disadvantage"], default="even"),
        "score": pd.cut(shots["scoreDiff"], [-np.inf, -2, -1, 0, 1, np.inf],
                        labels=["trailing 2+", "trailing 1", "tied", "leading 1", "leading 2+"]),
        "period": shots["period"].astype(str),
        "rebound": shots["shotRebound"].astype(str),
        "rush": shots["shotRush"].astype(str),
    }, index=shots.index).astype(str)
    states["manpower and score"] = states["manpower"] + " / " + states["score"]
    return states


def state_summary(shots, split):
    return (
        shot_states(shots).assign(goal=shots[TARGET])
        .melt(id_vars="goal", var_name="dimension", value_name="state")
        .groupby(["dimension", "state"], as_index=False)
        .agg(shots=("goal", "size"), goals=("goal", "sum"), goal_rate=("goal", "mean"))
        .assign(split=split)[["split", "dimension", "state", "shots", "goals", "goal_rate"]]
    )
