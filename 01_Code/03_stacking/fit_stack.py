"""Fit interpretable xG stacks on development OOF predictions and assess 2025–26."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from build_prediction_matrix import checksum
from xg_utils import config
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import KEYS, TARGET
from xg_utils.metrics import evaluate, paired_game_intervals
from xg_utils.report_staging import staging_directory
from xg_utils.tracking import SEGMENT_COLUMNS, segment_labels, segment_table, tracking_metrics


CONTEXT_DIMENSIONS = ("manpower", "rebound", "distance", "shot type", "rink area")
CONTEXT_SCALE = 0.1  # Smaller design columns apply more L2 shrinkage to context adjustments.
STACK_C = 1.0
EPS = 1e-6


def load_matrix(root, filename, split, manifest, models):
    path = root / filename
    if checksum(path) != manifest["outputs"][filename]["sha256"]:
        raise ValueError(f"Prediction matrix checksum mismatch for {filename}.")
    frame = pd.read_csv(path)
    columns = {
        *SEGMENT_COLUMNS, "shotAngleAbs", "xCordAdjusted", "yCordAdjusted", "timeSinceLastEvent",
        *(name for name in load_feature_columns() if name.startswith(("shotType=", "lastEventCategory="))),
    }
    shots = load_model_split(split, sorted(columns))
    if not frame[KEYS + [TARGET]].equals(shots[KEYS + [TARGET]]):
        raise ValueError(f"{filename} differs from the prepared shot keys or goal labels.")
    if not frame[models].apply(lambda col: col.between(0, 1)).all().all():
        raise ValueError(f"{filename} contains invalid base probabilities.")
    return frame, shots


def shot_context(shots):
    labels = segment_labels(shots)
    x, y = shots["xCordAdjusted"], shots["yCordAdjusted"].abs()
    labels["rink area"] = np.select(
        [x.gt(89), x.ge(69) & y.lt(22), x.ge(54) & y.lt(22), x.ge(54), x.ge(25)],
        ["behind goal line", "low slot", "high slot", "outside slot", "point"],
        default="neutral or defensive zone",
    )
    labels["angle"] = pd.cut(
        shots["shotAngleAbs"], [0, 15, 35, 60, np.inf], right=False,
        labels=["0–15°", "15–35°", "35–60°", "60°+"],
    ).astype(str)
    prior = shots.filter(like="lastEventCategory=").idxmax(axis=1).str.removeprefix("lastEventCategory=")
    labels["prior event"] = prior
    quick = prior.isin(["SHOT", "MISS"]) & shots["timeSinceLastEvent"].le(2)
    labels["quick follow-up"] = np.where(quick, "within 2 seconds of shot or miss", "other shots")
    labels["shot type × rink area"] = labels["shot type"] + " / " + labels["rink area"]
    labels["shot type × manpower"] = labels["shot type"] + " / " + labels["manpower"]
    return labels


def context_indicators(development_labels, validation_labels):
    """Choose common reference levels using development frequencies and freeze them."""
    references, development, validation = {}, {}, {}
    for dimension in CONTEXT_DIMENSIONS:
        counts = development_labels[dimension].value_counts().sort_index()
        levels = counts.index.tolist()
        reference = counts.idxmax()
        references[dimension] = reference
        for level in levels:
            if level != reference:
                name = f"{dimension}={level}"
                development[name] = development_labels[dimension].eq(level).astype(float) * CONTEXT_SCALE
                validation[name] = validation_labels[dimension].eq(level).astype(float) * CONTEXT_SCALE
    return pd.DataFrame(development), pd.DataFrame(validation), references


def design_matrix(logits, indicators):
    columns = [logits, indicators.add_prefix("context:")]
    for context, values in indicators.items():
        columns.append(logits.mul(values, axis=0).add_suffix(f" * {context}"))
    return pd.concat(columns, axis=1)


def fit_logistic(development, validation, target):
    model = LogisticRegression(C=STACK_C, max_iter=1500, tol=1e-6)
    train = csr_matrix(development) if len(development.columns) > 30 else development
    score = csr_matrix(validation) if len(development.columns) > 30 else validation
    model.fit(train, target)
    if model.n_iter_.max() >= model.max_iter:
        raise RuntimeError("A logistic stack did not converge.")
    coefficients = pd.Series(model.coef_[0], index=development.columns)
    return model.predict_proba(score)[:, 1], coefficients, float(model.intercept_[0])


def fit_stacks(development, validation, development_context, validation_context, models):
    predictions = validation[models].copy()
    development_logits = logit(development[models].clip(EPS, 1 - EPS))
    validation_logits = logit(validation[models].clip(EPS, 1 - EPS))
    development_design = design_matrix(development_logits, development_context)
    validation_design = design_matrix(validation_logits, validation_context)
    fits, ablations = {}, {}
    target = development[TARGET]

    def fit(name, fit_matrix, score_matrix):
        probability, coefficients, intercept = fit_logistic(fit_matrix, score_matrix, target)
        predictions[name] = probability
        fits[name] = {"intercept": intercept, "coefficients": coefficients.to_dict()}

    for base in ("xgboost", "money_lightgbm"):
        fit(f"{base}_recalibrated", development_logits[[base]], validation_logits[[base]])
    original = [name for name in models if name != "money_lightgbm"]
    predictions["average_original"] = validation[original].mean(axis=1)
    predictions["average_all"] = validation[models].mean(axis=1)
    fit("stack_original", development_logits[original], validation_logits[original])
    fit("stack_global", development_logits, validation_logits)
    fit("stack_context", development_design, validation_design)
    print("Fitted the global and context-aware stacks. Refitting after removing each input.", flush=True)
    omissions = {name: [name] for name in models}
    omissions["all_svms"] = [name for name in models if name.endswith("_svm")]
    for stack, train, score in (("stack_global", development_logits, validation_logits),
                                ("stack_context", development_design, validation_design)):
        ablations[stack] = pd.DataFrame({stack: predictions[stack]})
        for name, removed in omissions.items():
            remaining = [column for column in train if column.split(" * ", 1)[0] not in removed]
            probability, _, _ = fit_logistic(train[remaining], score[remaining], target)
            ablations[stack][name] = probability
        print(f"Completed omission refits for {stack}.", flush=True)
    return predictions, fits, ablations


def validation_segments(labels):
    yield "overall", "all shots", labels.index
    for dimension in labels:
        for state, indices in labels.groupby(dimension).groups.items():
            yield dimension, state, indices


def omission_tables(shots, ablations, groups):
    rows = []
    for dimension, state, index in groups:
        segment = shots.loc[index].reset_index(drop=True)
        goals = int(segment[TARGET].sum())
        games = len(segment[["season", "game_id"]].drop_duplicates())
        y = segment[TARGET].to_numpy()[:, None]
        for base, predictions in ablations.items():
            segment_predictions = predictions.loc[index].reset_index(drop=True)
            p = segment_predictions.clip(EPS, 1 - EPS).to_numpy()
            losses = (-y * np.log(p) - (1 - y) * np.log1p(-p)).mean(axis=0)
            intervals = (paired_game_intervals(segment, segment_predictions, base)
                         if "×" not in dimension and games >= 20 and goals >= 20
                         and len(segment) - goals >= 20 else None)
            for i, name in enumerate(segment_predictions.columns[1:], start=1):
                rows.append({
                    "stack": base, "dimension": dimension, "segment": state, "omitted": name,
                    "n_shots": len(segment), "goals": goals, "games": games,
                    "full_log_loss": losses[0], "without_log_loss": losses[i],
                    "delta_log_loss_without": losses[i] - losses[0],
                    "delta_ci_low": intervals.at[name, "delta_ci_low"] if intervals is not None else np.nan,
                    "delta_ci_high": intervals.at[name, "delta_ci_high"] if intervals is not None else np.nan,
                })
    return pd.DataFrame(rows)


def base_model_table(segments, weights, omissions, models, stack):
    """Place standalone segment results beside the relevant stack weights and ablations."""
    standalone = segments.loc[segments["model"].isin(models)].copy()
    dimensions = ["dimension", "segment"]
    best = standalone.groupby(dimensions)["log_loss"].transform("min")
    standalone["base_log_loss_rank"] = standalone.groupby(dimensions)["log_loss"].rank(method="min")
    standalone["delta_log_loss_vs_best_base"] = standalone["log_loss"] - best
    columns = dimensions + ["model"]
    weight_rows = weights.loc[weights["stack"].eq(stack), columns + ["logit_coefficient"]]
    effects = omissions.loc[omissions["stack"].eq(stack)].rename(columns={"omitted": "model"})
    return standalone.merge(weight_rows, on=columns, validate="one_to_one").merge(
        effects[columns + ["delta_log_loss_without", "delta_ci_low", "delta_ci_high"]],
        on=columns, validate="one_to_one",
    ).sort_values(dimensions + ["base_log_loss_rank"])


def weight_table(fits, models, context, groups):
    contextual = fits["stack_context"]["coefficients"]
    adjustments = pd.DataFrame({
        name: {level: contextual[f"{name} * {level}"] for level in context} for name in models
    })
    effective = context.dot(adjustments).add(pd.Series({name: contextual[name] for name in models}))
    rows = []
    for dimension, state, index in groups:
        for name, weight in effective.loc[index].mean().items():
            rows.append({"stack": "stack_context", "dimension": dimension, "segment": state,
                         "model": name, "n_shots": len(index), "logit_coefficient": weight})
    for name in models:
        rows.append({"stack": "stack_global", "dimension": "overall", "segment": "all shots",
                     "model": name, "n_shots": len(context),
                     "logit_coefficient": fits["stack_global"]["coefficients"][name]})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merge-id", default="merged_v1")
    parser.add_argument("--run-id", default="stack_v1")
    args = parser.parse_args()
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) for name in (args.merge_id, args.run_id)):
        parser.error("Run and merge IDs must use lowercase letters, digits, hyphens or underscores.")
    root = config.PROCESSED_DIR / "stacking" / args.merge_id
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = list(manifest["models"])
    if not {"xgboost", "money_lightgbm"}.issubset(models):
        parser.error("The merge must include XGBoost and LightGBM.")
    output_dir = config.METRICS_DIR / args.run_id
    pred_path = config.PRED_DIR / f"{args.run_id}_validation_predictions.csv"
    if output_dir.exists() or pred_path.exists():
        parser.error("Stack output already exists; choose a new run ID.")
    development, development_shots = load_matrix(root, "development_oof.csv", "train", manifest, models)
    validation, validation_shots = load_matrix(root, "validation.csv", "val", manifest, models)
    validation_context = shot_context(validation_shots)
    dev_context, val_context, references = context_indicators(shot_context(development_shots), validation_context)
    with threadpool_limits(limits=4):
        predictions, fits, ablations = fit_stacks(development, validation, dev_context, val_context, models)

    print("Fitted stack candidates. Calculating held-out metrics and paired ablations.", flush=True)
    target = validation[TARGET]
    base_rate = development[TARGET].mean()
    scores = pd.DataFrame([
        {**evaluate(target, p, name), **tracking_metrics(target, p, base_rate)}
        for name, p in predictions.items()
    ]).set_index("model")
    bounds = paired_game_intervals(validation, predictions, "money_lightgbm")
    scores["delta_log_loss_vs_lightgbm"] = scores["log_loss"] - scores.at["money_lightgbm", "log_loss"]
    scores = scores.join(bounds).sort_values("log_loss")
    groups = list(validation_segments(validation_context))
    segments = segment_table(validation_shots, predictions, labels=validation_context)
    weights = weight_table(fits, models, val_context, groups)
    omissions = omission_tables(validation_shots, ablations, groups)
    model_breakdown = base_model_table(segments, weights, omissions, models, "stack_context")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(output_dir.parent) as scratch:
        staged = Path(scratch) / args.run_id
        staged.mkdir()
        scores.reset_index().to_csv(staged / "validation_summary.csv", index=False)
        segments.to_csv(staged / "validation_segments.csv", index=False)
        weights.to_csv(staged / "weights.csv", index=False)
        omissions.to_csv(staged / "leave_one_out.csv", index=False)
        model_breakdown.to_csv(staged / "base_models_by_category.csv", index=False)
        scores_path = Path(scratch) / pred_path.name
        pd.concat([validation[KEYS], predictions], axis=1).to_csv(scores_path, index=False)
        record = {
            "merge_id": args.merge_id, "merge_manifest_sha256": checksum(manifest_path),
            "training_input_sha256": manifest["outputs"]["development_oof.csv"]["sha256"],
            "validation_input_sha256": manifest["outputs"]["validation.csv"]["sha256"],
            "model_order": models, "context_reference_levels": references,
            "context_scale": CONTEXT_SCALE, "logistic_C": STACK_C, "probability_clip": EPS,
            "fits": fits, "scorer_sha256": checksum(Path(__file__)),
            "predictions_sha256": checksum(scores_path),
        }
        (staged / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        pred_path.hardlink_to(scores_path)
        try:
            staged.rename(output_dir)
        except OSError:
            pred_path.unlink()
            raise
    print(scores[["log_loss", "auc", "delta_log_loss_vs_lightgbm", "delta_ci_low", "delta_ci_high"]].to_string())


if __name__ == "__main__":
    main()
