"""Run the staged LightGBM search on development folds and score the selected recipe."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from build_prediction_matrix import checksum, oof_predictions
from score_money_lightgbm import (
    MAX_TREES, PARAMETERS, PATIENCE, PRE_SHOT_FEATURES, STOP_FRACTION, UPSTREAM,
    feature_frame, load_shots, predict_development_fit, save_predictions,
)
from xg_utils import config
from xg_utils.cross_validation import make_folds
from xg_utils.features import KEYS, TARGET
from xg_utils.metrics import evaluate
from xg_utils.tracking import paired_cv_comparison, segment_table, tracking_metrics


TREE_SIZES = {3: 7, 4: 15, 5: 23, 6: 31, 7: 47, 8: 63, 9: 95}
BASELINE = "money_lightgbm_v1"


def candidate_name(parameters):
    return f"d{parameters['max_depth']}_leaves{parameters['num_leaves']}_min{parameters['min_child_samples']}"


def parameter_grid():
    return [
        {**PARAMETERS, "max_depth": depth, "num_leaves": TREE_SIZES[depth], "min_child_samples": minimum}
        for depth in (4, 6, 8) for minimum in (25, 75)
    ]


def refinement_grid(winner):
    depth = winner["max_depth"]
    minimum = winner["min_child_samples"]
    leaf_neighbors = (10, 40) if minimum == 25 else (50, 100)
    return [
        {**winner, "max_depth": neighbor, "num_leaves": TREE_SIZES[neighbor]}
        for neighbor in (depth - 1, depth + 1)
    ] + [{**winner, "min_child_samples": neighbor} for neighbor in leaf_neighbors]


def continued_coarse_grid(winner):
    depth = winner["max_depth"]
    minimum = winner["min_child_samples"]
    return [
        {**winner, "max_depth": neighbor, "num_leaves": TREE_SIZES[neighbor], "min_child_samples": size}
        for neighbor in (depth - 1, depth + 1) for size in (25, 75)
    ] + [
        parameters for parameters in refinement_grid(winner) if parameters["max_depth"] == depth
    ]


def run_fold(shots, features, split, fold, parameters):
    started = perf_counter()
    fit, assess = split
    assessment = shots.iloc[assess]
    predictions, details = predict_development_fit(
        shots.iloc[fit], assessment, features.iloc[fit], features.iloc[assess],
        config.RANDOM_STATE + fold, parameters=parameters, diagnostics=True,
    )
    details["fold"] = fold
    details["seconds"] = perf_counter() - started
    return assessment[KEYS + [TARGET]].assign(pred=predictions, fold=fold), details


def replay_candidate(stage, shots, features, splits, parameters):
    name = candidate_name(parameters)
    frames, details = [], []
    for fold, split in enumerate(splits, start=1):
        frame, diagnostics = run_fold(shots, features, split, fold, parameters)
        frames.append(frame)
        details.append(diagnostics)
        print(f"{stage} {name}, fold {fold}: {diagnostics['seconds']:.1f}s, "
              f"{diagnostics['trees']} trees", flush=True)
    return (name, pd.concat(frames, ignore_index=True)), parameters, details


def evaluate_grid(stage, path, grid, shots, features, splits, reference, original, *, require_original=True):
    (path / f"{stage}_plan.json").write_text(json.dumps(grid, indent=2) + "\n", encoding="utf-8")
    candidates, comparisons, per_fold = {}, [], []
    for parameters in grid:
        candidate, _, details = replay_candidate(stage, shots, features, splits, parameters)
        name, scores = candidate
        comparison, folds = paired_cv_comparison(candidate, reference)
        if reference[0] != original[0]:
            against_original, _ = paired_cv_comparison(candidate, original)
            comparison["beats_original"] = against_original["meets_improvement_rule"]
        else:
            comparison["beats_original"] = comparison["meets_improvement_rule"]
        metrics = evaluate(scores[TARGET], scores["pred"], name)
        tracking = tracking_metrics(scores[TARGET], scores["pred"], shots[TARGET].mean())
        comparisons.append({
            **comparison, "max_depth": parameters["max_depth"], "num_leaves": parameters["num_leaves"],
            "min_child_samples": parameters["min_child_samples"], "log_loss": metrics["log_loss"],
            "auc": metrics["auc"], "xg_per_goal": metrics["xg_per_goal"],
            "calibration_slope": tracking["calibration_slope"],
            "mean_fit_minus_assessment_auc": np.mean(
                [row["fit_auc"] - row["assessment_auc"] for row in details]
            ), "mean_trees": np.mean([row["trees"] for row in details]),
            "seconds": sum(row["seconds"] for row in details),
        })
        diagnostics = pd.DataFrame([{key: value for key, value in row.items() if key != "cohorts"}
                                    for row in details])
        per_fold.append(folds.merge(diagnostics, on="fold", validate="one_to_one").assign(candidate=name))
        candidates[name] = (candidate, parameters, details)

    summary = pd.DataFrame(comparisons).sort_values("log_loss", kind="stable")
    summary.to_csv(path / f"{stage}_summary.csv", index=False)
    pd.concat(per_fold, ignore_index=True).to_csv(path / f"{stage}_folds.csv", index=False)
    best = summary.iloc[0]
    print(f"{stage} winner: {best.challenger} at {best.log_loss:.8f}; "
          f"{best.folds_improved}/5 folds improved, paired interval "
          f"[{best.interval_low:+.8f}, {best.interval_high:+.8f}]", flush=True)
    if best.meets_improvement_rule and (best.beats_original or not require_original):
        return candidates[best.challenger]
    return None


def continue_coarse(prior_path, path, shots, features, splits, baseline, record):
    prior_manifest = prior_path / "manifest.json"
    prior = json.loads(prior_manifest.read_text(encoding="utf-8"))
    if any(prior[key] != record[key] for key in ("source", "features", "lightgbm_version", "early_stopping")):
        raise ValueError("The prior coarse run uses a different source, feature set, or training recipe.")
    summary_path = prior_path / "coarse_summary.csv"
    plan = json.loads((prior_path / "coarse_plan.json").read_text(encoding="utf-8"))
    prior_best = pd.read_csv(summary_path).sort_values("log_loss", kind="stable").iloc[0]
    settings = {candidate_name(parameters): parameters for parameters in plan}
    parameters = settings[prior_best.challenger]
    incumbent = replay_candidate("replay", shots, features, splits, parameters)
    incumbent_scores = incumbent[0][1]
    replay_loss = evaluate(incumbent_scores[TARGET], incumbent_scores["pred"])["log_loss"]
    if abs(replay_loss - prior_best.log_loss) > 1e-10:
        raise ValueError("The selected coarse model does not reproduce its recorded CV log loss.")
    record["coarse_continuation"] = {
        "prior_run": prior_path.name, "coarse_summary_sha256": checksum(summary_path),
        "prior_manifest_sha256": checksum(prior_manifest), "starting_candidate": incumbent[0][0],
        "original_improvement_rule_met": bool(prior_best.meets_improvement_rule),
        "starting_candidate_replayed_log_loss": replay_loss,
        "selection_override": "User selected the prior coarse winner for the new stack version.",
    }
    grid = continued_coarse_grid(parameters)
    if any(candidate_name(candidate) in settings for candidate in grid):
        raise ValueError("The continued coarse grid must contain new settings.")
    winner = evaluate_grid("continued_coarse", path, grid, shots, features, splits, incumbent[0],
                           baseline, require_original=False)
    return winner if winner is not None else incumbent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="lightgbm_tuning_v1")
    parser.add_argument("--candidate-id", default="money_lightgbm_tuned_v1")
    parser.add_argument("--continue-coarse", metavar="PRIOR_RUN_ID",
                        help="Continue from the prior coarse winner selected for a replacement stack.")
    args = parser.parse_args()
    run_ids = [args.run_id, args.candidate_id]
    if args.continue_coarse is not None:
        run_ids.append(args.continue_coarse)
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) for name in run_ids):
        parser.error("Run IDs must use lowercase letters, digits, hyphens or underscores.")
    candidate_root = config.PROCESSED_DIR / "stacking_candidates"
    path = config.METRICS_DIR / args.run_id
    output = candidate_root / args.candidate_id
    if path.exists() or output.exists():
        parser.error("Run output already exists. Choose fresh run and candidate IDs.")
    path.mkdir()

    baseline_dir = candidate_root / BASELINE
    baseline_manifest = json.loads((baseline_dir / "manifest.json").read_text(encoding="utf-8"))
    oof_path = baseline_dir / "development_oof.csv"
    if checksum(oof_path) != baseline_manifest["development_oof.csv_sha256"]:
        raise ValueError("The baseline OOF prediction checksum differs from its manifest.")
    historical, source = load_shots(("train",))
    if (source != baseline_manifest["source"] or PARAMETERS != baseline_manifest["parameters"]
            or list(PRE_SHOT_FEATURES) != baseline_manifest["features"]
            or lgb.__version__ != baseline_manifest["lightgbm_version"]
            or {"patience": PATIENCE, "max_trees": MAX_TREES, "held_game_fraction": STOP_FRACTION}
            != baseline_manifest["early_stopping"]):
        raise ValueError("The runtime or baseline recipe differs from the recorded model.")
    shots = historical["train"]
    features = feature_frame(shots)
    splits = list(make_folds(shots, "grouped"))
    baseline_scores = oof_predictions(oof_path, "candidate_1", shots.set_index(KEYS)).reset_index()
    replay, timing = run_fold(shots, features, splits[0], 1, PARAMETERS)
    aligned = replay.merge(baseline_scores.loc[baseline_scores["fold"].eq(1), KEYS + ["pred"]],
                           on=KEYS, validate="one_to_one", suffixes=("_replay", "_saved"))
    if len(aligned) != len(replay) or len(aligned) != baseline_scores["fold"].eq(1).sum():
        raise ValueError("The replay does not match the saved first-fold shot keys.")
    max_difference = float((aligned["pred_replay"] - aligned["pred_saved"]).abs().max())
    if max_difference > 1e-10:
        raise ValueError(f"The baseline replay differs by {max_difference:g}.")
    print(f"Baseline fold replay: {timing['seconds']:.1f}s, "
          f"maximum prediction difference {max_difference:.2e}.", flush=True)

    baseline = (BASELINE, baseline_scores)
    record = {
        "source": source, "baseline_manifest_sha256": checksum(baseline_dir / "manifest.json"),
        "baseline_replay": {"maximum_prediction_difference": max_difference, **timing},
        "lightgbm_version": lgb.__version__, "features": list(PRE_SHOT_FEATURES),
        "early_stopping": baseline_manifest["early_stopping"],
        "tuning_script_sha256": checksum(Path(__file__)),
        "base_scorer_sha256": checksum(Path(__file__).with_name("score_money_lightgbm.py")),
    }
    if args.continue_coarse:
        candidate, parameters, fold_details = continue_coarse(
            config.METRICS_DIR / args.continue_coarse, path, shots, features, splits, baseline, record,
        )
    else:
        coarse = [parameters for parameters in parameter_grid() if parameters != PARAMETERS]
        selected = evaluate_grid("coarse", path, coarse, shots, features, splits, baseline, baseline)
        if selected is None:
            record["selection"] = BASELINE
            (path / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print("Kept the original LightGBM. The coarse winner did not pass the improvement rule.", flush=True)
            return

        preliminary, parameters, _ = selected
        refined = evaluate_grid("refinement", path, refinement_grid(parameters), shots, features, splits,
                                preliminary, baseline)
        candidate, parameters, fold_details = refined if refined is not None else selected
    name, tuned_oof = candidate
    record.update(selection=name, parameters=parameters, candidate_id=args.candidate_id)
    (path / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {name} from development CV. Scoring it on 2025–26.", flush=True)

    historical, _ = load_shots(("val",))
    validation = historical["val"]
    probability, validation_details = predict_development_fit(
        shots, validation, features, feature_frame(validation), config.RANDOM_STATE, parameters=parameters,
    )
    validation_predictions = validation[KEYS].assign(pred=probability)
    tuned_oof = tuned_oof.assign(candidate="candidate_1", split="oof")
    scores = shots[KEYS].merge(tuned_oof, on=KEYS, validate="one_to_one")
    segment_table(shots, {"reference": baseline_scores["pred"], "selected": scores["pred"]}).to_csv(
        path / "selected_development_segments.csv", index=False,
    )
    validation_metrics = evaluate(validation[TARGET], probability, "money_lightgbm")
    save_predictions(output, tuned_oof, validation_predictions, {
        **record, "feature_reference": UPSTREAM, "folds": fold_details, "validation_fit": validation_details,
        "development_metrics": evaluate(tuned_oof[TARGET], tuned_oof["pred"], "money_lightgbm"),
        "validation_metrics": validation_metrics,
    })
    (path / "validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Tuned LightGBM validation log loss: {validation_metrics['log_loss']:.8f}", flush=True)


if __name__ == "__main__":
    main()
