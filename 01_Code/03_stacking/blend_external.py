"""Fit the public hockeyR layer on 2025–26 and apply the frozen external blends."""

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from build_prediction_matrix import align_predictions, checksum
from fit_stack import EPS, design_matrix, fit_logistic, load_matrix, shot_context, validation_segments
from xg_utils import config
from xg_utils.features import GAME_KEYS, KEYS, TARGET
from xg_utils.metrics import evaluate, paired_game_intervals
from xg_utils.report_staging import staging_directory
from xg_utils.tracking import logistic_recalibration, segment_table


BASE = "stack_context"
HOCKEYR = "hockeyr"
MONEYPUCK_WEIGHT = 0.5


def logits(frame, clip=EPS):
    return logit(frame.clip(clip, 1 - clip))


def apply_matched_fit(shots, fit, clip, fallback):
    matched = shots[HOCKEYR].notna()
    prediction = fallback.copy()
    weights = pd.Series(fit["coefficients"])
    inputs = logits(shots.loc[matched, weights.index], clip)
    prediction.loc[matched] = expit(inputs.dot(weights) + fit["intercept"])
    return prediction


def fit_hockeyr(shots):
    matched = shots.loc[shots[HOCKEYR].notna()]
    design = logits(matched[[BASE, HOCKEYR]])
    groups = matched.groupby(GAME_KEYS, sort=False).ngroup()
    predictions = shots[[BASE, HOCKEYR]].copy()
    predictions["recalibrated_stack"] = shots[BASE]
    predictions["stack_with_hockeyr"] = shots[BASE]
    predictions["hockeyr_calibrated"] = float("nan")
    variants = {
        "recalibrated_stack": [BASE], "stack_with_hockeyr": [BASE, HOCKEYR],
        "hockeyr_calibrated": [HOCKEYR],
    }
    for train, test in GroupKFold(n_splits=5).split(design, groups=groups):
        for name, columns in variants.items():
            predicted, _, _ = fit_logistic(design.iloc[train][columns], design.iloc[test][columns],
                                           matched[TARGET].iloc[train])
            predictions.loc[design.index[test], name] = predicted
    fits = {}
    for name, columns in variants.items():
        selected = design[columns]
        _, coefficients, intercept = fit_logistic(selected, selected.iloc[:1], matched[TARGET])
        fits[name] = {"intercept": intercept, "coefficients": coefficients.to_dict()}
    return predictions, fits


def fit(output):
    merge_id = "merged_lightgbm_coarse_v2"
    merge = config.PROCESSED_DIR / "stacking" / merge_id
    merge_manifest = json.loads((merge / "manifest.json").read_text(encoding="utf-8"))
    stack_manifest = config.METRICS_DIR / "stack_lightgbm_coarse_v2" / "manifest.json"
    stack = json.loads(stack_manifest.read_text(encoding="utf-8"))
    if stack["validation_input_sha256"] != merge_manifest["outputs"]["validation.csv"]["sha256"]:
        raise ValueError("The stack and validation matrix refer to different inputs.")
    lightgbm_lock_path = config.METRICS_DIR / "lightgbm_coarse_v2" / "manifest.json"
    lightgbm_lock = json.loads(lightgbm_lock_path.read_text(encoding="utf-8"))
    lightgbm_run_path = config.PROCESSED_DIR / "stacking_candidates" / "money_lightgbm_coarse_v2" / "manifest.json"
    lightgbm_run = json.loads(lightgbm_run_path.read_text(encoding="utf-8"))
    if (lightgbm_run["parameters"] != lightgbm_lock["parameters"]
            or lightgbm_run["validation.csv_sha256"] != merge_manifest["models"]["money_lightgbm"]["validation_sha256"]):
        raise ValueError("The LightGBM run differs from the locked stack input.")
    _, shots = load_matrix(merge, "validation.csv", "val", merge_manifest, list(merge_manifest["models"]))
    internal_path = config.PRED_DIR / "stack_lightgbm_coarse_v2_validation_predictions.csv"
    external_root = config.PROCESSED_DIR / "stacking_candidates" / "hockeyr_benchmark_v2"
    external_manifest = json.loads((external_root / "manifest.json").read_text(encoding="utf-8"))
    external_path = external_root / "validation_weight_adjusted.csv"
    indexed = shots.set_index(KEYS)
    inputs = shots[KEYS + [TARGET]].copy()
    for name, path, expected, complete in (
        (BASE, internal_path, stack["predictions_sha256"], True),
        (HOCKEYR, external_path, external_manifest["weight_adjusted_predictions_sha256"], False),
    ):
        if checksum(path) != expected:
            raise ValueError(f"Prediction checksum mismatch for {path.name}.")
        scores = pd.read_csv(path, usecols=KEYS + [BASE if complete else "pred"])
        aligned = align_predictions(scores.rename(columns={BASE: "pred"}), indexed, path, complete=complete)
        inputs[name] = aligned["pred"].to_numpy()
    with threadpool_limits(limits=4):
        predictions, fitted = fit_hockeyr(inputs)
    matched = predictions[HOCKEYR].notna()
    rows = []
    for dimension, segment, index in validation_segments(shot_context(shots)):
        count = int(matched.loc[index].sum())
        for cohort, eligible in (("all shots", index), ("hockeyR matched", index[matched.loc[index]])):
            labels = inputs.loc[eligible, TARGET]
            if labels.nunique() < 2:
                continue
            scores = predictions.loc[eligible]
            if cohort == "all shots":
                scores = scores.drop(columns=[HOCKEYR, "hockeyr_calibrated"])
            games = len(inputs.loc[eligible, GAME_KEYS].drop_duplicates())
            for name, prediction in scores.items():
                result = evaluate(labels, prediction, name)
                rows.append({"dimension": dimension, "segment": segment, "cohort": cohort,
                             "hockeyr_matched": count, "games": games, **result})
    summary = pd.DataFrame(rows)
    overall = summary.loc[summary["dimension"].eq("overall")].copy()
    for cohort, index in (("all shots", predictions.index), ("hockeyR matched", predictions.index[matched])):
        comparison = predictions.loc[index]
        if cohort == "all shots":
            comparison = comparison.drop(columns=[HOCKEYR, "hockeyr_calibrated"])
        bounds = paired_game_intervals(inputs.loc[index], comparison, BASE)
        cohort_rows = overall["cohort"].eq(cohort)
        for column in bounds:
            overall.loc[cohort_rows, column] = overall.loc[cohort_rows, "model"].map(bounds[column])
    manifest = {
        "fit_season": config.VAL_SEASONS[0], "fit_diagnostic": "five game-grouped folds on 2025–26",
        "internal_stack_manifest_sha256": checksum(stack_manifest),
        "lightgbm_manifest_sha256": checksum(lightgbm_lock_path),
        "lightgbm_trees": lightgbm_run["validation_fit"]["trees"],
        "hockeyr_boosters": external_manifest["boosters"],
        "hockeyr_input": "validation_weight_adjusted.csv",
        "fits": fitted, "probability_clip": EPS, "moneypuck_probability_weight": MONEYPUCK_WEIGHT,
        "moneypuck_weight_source": "equal weight fixed before holdout, no fitting",
        "stacks": {
            "stack_internal": BASE,
            "stack_external": "mean of calibrated hockeyR and MoneyPuck",
            "stack_full": "mean of internal + hockeyR and MoneyPuck",
        },
        "missing_hockeyr": {
            "stack_external": "MoneyPuck", "stack_full": "mean of internal stack and MoneyPuck",
        },
        "validation_shots": len(shots), "hockeyr_matched_shots": int(matched.sum()),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(output.parent) as scratch:
        staged = scratch / output.name
        staged.mkdir()
        overall.to_csv(staged / "validation_summary.csv", index=False)
        summary.to_csv(staged / "validation_segments.csv", index=False)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    print(overall[["cohort", "model", "n_shots", "log_loss"]].to_string(index=False))


def validate_probabilities(shots, columns):
    for column in columns:
        probabilities = shots[column].dropna() if column == HOCKEYR else shots[column]
        if not probabilities.between(0, 1).all():
            raise ValueError(f"{column} contains invalid probabilities.")


def blend_predictions(shots, manifest):
    validate_probabilities(shots, [BASE, HOCKEYR, "xGoal"])
    fits = manifest["fits"]
    clip = manifest["probability_clip"]
    hockeyr = apply_matched_fit(shots, fits["stack_with_hockeyr"], clip, shots[BASE])
    calibrated = apply_matched_fit(shots, fits["hockeyr_calibrated"], clip, shots[HOCKEYR])
    money = shots["xGoal"]
    weight = manifest["moneypuck_probability_weight"]
    return shots.drop(columns=[BASE, "xGoal"]).assign(
        stack_internal=shots[BASE],
        moneypuck=money,
        hockeyr_calibrated=calibrated,
        recalibrated_stack=apply_matched_fit(shots, fits["recalibrated_stack"], clip, shots[BASE]),
        stack_with_hockeyr=hockeyr,
        stack_with_moneypuck=(1 - weight) * shots[BASE] + weight * money,
        stack_external=(1 - weight) * calibrated.fillna(money) + weight * money,
        stack_full=(1 - weight) * hockeyr + weight * money,
    )


def score(input_path, manifest_path, output):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shots = pd.read_csv(input_path, usecols=KEYS + [BASE, HOCKEYR, "xGoal"])
    if set(shots["season"]) != set(config.TEST_SEASONS):
        raise ValueError("Blend scoring expects the prepared 2026–27 cohort.")
    if shots[KEYS].isna().any().any() or shots.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate shot keys.")
    predictions = blend_predictions(shots, manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(output.parent) as staging:
        staged = staging / output.name
        predictions.to_csv(staged, index=False)
        output.hardlink_to(staged)


def frozen_internal(probabilities, labels, manifest):
    models = manifest["model_order"]
    base_logits = logits(probabilities[models], manifest["probability_clip"])
    context_fit = manifest["fits"][BASE]
    levels = [name.removeprefix("context:") for name in context_fit["coefficients"] if name.startswith("context:")]
    indicators = {}
    for level in levels:
        dimension, category = level.split("=", 1)
        indicators[level] = labels[dimension].eq(category).astype(float) * manifest["context_scale"]
    design = design_matrix(base_logits, pd.DataFrame(indicators, index=labels.index))
    predictions = {}
    for name, model in manifest["fits"].items():
        weights = pd.Series(model["coefficients"])
        features = design if name == BASE else base_logits
        predictions[name] = expit(features[weights.index].dot(weights) + model["intercept"])
    predictions["average_all"] = probabilities[models].mean(axis=1)
    predictions["average_original"] = probabilities[[name for name in models if name != "money_lightgbm"]].mean(axis=1)
    return pd.DataFrame(predictions, index=probabilities.index)


COMPARISONS = {
    "money_lightgbm": ["stack_internal"],
    "stack_global": ["stack_internal"],
    "stack_internal": ["stack_external", "stack_full", "stack_with_moneypuck", "recalibrated_stack"],
    "moneypuck": ["stack_external", "stack_full", "stack_with_moneypuck"],
    "stack_external": ["stack_full"],
    "stack_with_moneypuck": ["stack_full"],
    "recalibrated_stack": ["stack_with_hockeyr"],
}


def holdout_tables(shots, predictions, labels):
    overall, segments, comparisons = [], [], []
    for cohort, index in (("all shots", shots.index),
                          ("hockeyR matched", shots.index[predictions[HOCKEYR].notna()])):
        actual = shots.loc[index]
        scores = predictions.loc[index]
        if cohort == "all shots":
            scores = scores.drop(columns=[HOCKEYR, "hockeyr_calibrated"])
        if actual[TARGET].nunique() != 2:
            raise ValueError(f"The {cohort} cohort must include goals and non-goals.")
        summary = []
        for model, predicted in scores.items():
            intercept, slope = logistic_recalibration(actual[TARGET], predicted)
            summary.append({
                **evaluate(actual[TARGET], predicted, model),
                "calibration_intercept": intercept, "calibration_slope": slope,
                "goals": int(actual[TARGET].sum()), "games": len(actual[GAME_KEYS].drop_duplicates()),
            })
        table = pd.DataFrame(summary).set_index("model").sort_values("log_loss")
        overall.append(table.reset_index().assign(cohort=cohort))
        by_segment = segment_table(actual, scores, labels=labels.loc[index])
        segments.append(by_segment.assign(cohort=cohort))
        for reference, candidates in COMPARISONS.items():
            bounds = paired_game_intervals(actual, scores[[reference, *candidates]], reference)
            for candidate in candidates:
                comparisons.append({
                    "cohort": cohort, "model": candidate, "reference": reference,
                    "delta_log_loss": table.at[candidate, "log_loss"] - table.at[reference, "log_loss"],
                    **bounds.loc[candidate].to_dict(),
                })
    return pd.concat(overall), pd.concat(segments), pd.DataFrame(comparisons)


def verified_snapshot():
    audit = config.PROCESSED_DIR / "test_audit" / "snapshot.json"
    if not audit.is_file():
        raise ValueError("Prepare the verified November 24 holdout before evaluation.")
    snapshot = json.loads(audit.read_text(encoding="utf-8"))
    if (snapshot["date"] != config.TEST_SNAPSHOT_DATE
            or snapshot["file"] not in {f"{config.TEST_STEM}.csv", f"{config.TEST_STEM}.zip"}
            or checksum(config.RAW_DIR / snapshot["file"]) != snapshot["sha256"]):
        raise ValueError("The raw holdout no longer matches the snapshot audit.")
    if checksum(config.PROCESSED_DIR / "test.csv") != snapshot.get("prepared_sha256"):
        raise ValueError("The prepared test.csv does not match the snapshot audit. Rerun preparation.")
    return snapshot


def evaluate_holdout(input_path, manifest_path, internal_manifest_path, output, *, pbp_sha256=None):
    snapshot = verified_snapshot()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if checksum(internal_manifest_path) != manifest["internal_stack_manifest_sha256"]:
        raise ValueError("The internal stack differs from the blend fit's locked internal stack.")
    internal = json.loads(internal_manifest_path.read_text(encoding="utf-8"))
    test_path = config.PROCESSED_DIR / "test.csv"
    shots = pd.read_csv(test_path)
    if (set(shots["season"]) != set(config.TEST_SEASONS) or shots[KEYS].isna().any().any()
            or shots.duplicated(KEYS).any() or not shots[TARGET].isin([0, 1]).all()):
        raise ValueError("Invalid prepared holdout keys or labels.")
    models = internal["model_order"]
    inputs = pd.read_csv(input_path, usecols=KEYS + models + [HOCKEYR])
    indexed = shots.set_index(KEYS)
    indexed_inputs = inputs.set_index(KEYS)
    if not indexed_inputs.index.is_unique or set(indexed_inputs.index) != set(indexed.index):
        raise ValueError("Prediction keys must exactly match the prepared holdout.")
    inputs = indexed_inputs.reindex(indexed.index).reset_index(drop=True)
    validate_probabilities(inputs, models + [HOCKEYR])
    if not inputs[HOCKEYR].notna().any():
        raise ValueError("The final comparison needs matched predictions from the pinned hockeyR boosters.")
    labels = shot_context(shots)
    internal_scores = frozen_internal(inputs, labels, internal)
    prediction_inputs = inputs.assign(stack_context=internal_scores.pop(BASE), xGoal=shots["xGoal"])
    blends = blend_predictions(prediction_inputs, manifest).join(internal_scores)
    overall, segments, comparisons = holdout_tables(shots, blends, labels)
    run = {
        "snapshot": snapshot, "prepared_test_sha256": checksum(test_path), "input_sha256": checksum(input_path),
        "external_manifest_sha256": checksum(manifest_path), "internal_manifest_sha256": checksum(internal_manifest_path),
        "hockeyr_pbp_sha256": pbp_sha256,
        "hockeyr_matched_shots": int(blends[HOCKEYR].notna().sum()), "shots": len(shots),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(output.parent) as temp:
        staged = temp / output.name
        staged.mkdir()
        overall.to_csv(staged / "summary.csv", index=False)
        segments.to_csv(staged / "segments.csv", index=False)
        comparisons.to_csv(staged / "paired_comparisons.csv", index=False)
        (staged / "manifest.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit_parser = commands.add_parser("fit")
    fit_parser.add_argument("--output", type=Path, default=config.METRICS_DIR / "external_blend_v2")
    score_parser = commands.add_parser("score")
    score_parser.add_argument("input", type=Path, help="Shot keys, stack_context, weight-adjusted hockeyr, and xGoal.")
    score_parser.add_argument("manifest", type=Path)
    score_parser.add_argument("output", type=Path)
    evaluate_parser = commands.add_parser("evaluate")
    evaluate_parser.add_argument("input", type=Path, help="Shot keys, eight locked base predictions, and weight-adjusted hockeyr.")
    evaluate_parser.add_argument("output", type=Path)
    evaluate_parser.add_argument("--manifest", type=Path, default=config.METRICS_DIR / "external_blend_v2" / "manifest.json")
    evaluate_parser.add_argument("--internal-manifest", type=Path,
                                 default=config.METRICS_DIR / "stack_lightgbm_coarse_v2" / "manifest.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists.")
    if args.command == "fit":
        fit(args.output)
    elif args.command == "score":
        score(args.input, args.manifest, args.output)
    else:
        evaluate_holdout(args.input, args.manifest, args.internal_manifest, args.output)


if __name__ == "__main__":
    main()
