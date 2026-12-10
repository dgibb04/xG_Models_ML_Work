"""Score all locked xG models and compare the three stacks on the verified holdout."""

import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.utils import check_random_state
from threadpoolctl import threadpool_limits

from blend_external import HOCKEYR, evaluate_holdout, validate_probabilities, verified_snapshot
from build_prediction_matrix import align_predictions, checksum
from score_hockeyr_benchmark import PBP_COLUMNS, align_with_moneypuck, score_pbp
from score_money_lightgbm import EXTRA_RAW, PRE_SHOT_FEATURES, encode_roles, feature_frame, load_shots
from xg_utils import config
from xg_utils.cross_validation import scale_fold_features
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import KEYS, RAW_COLUMNS, TARGET, prepare_shots
from xg_utils.report_staging import staging_directory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_models"))
from development.cross_validate import load_development_cohort
from scoring.score_random_forest import fit_locked_forest
from scoring.score_stage5 import LOCKED_RUNS, fit_locked
from baselines.train_models import fit_predict


def read_manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def raw_test_shots(source, encoded):
    columns = list(dict.fromkeys([*RAW_COLUMNS, *EXTRA_RAW]))
    raw = pd.read_csv(source, usecols=columns, low_memory=False)
    shots, _ = prepare_shots(raw)
    shots = shots.reset_index(drop=True)
    if (not shots[KEYS + [TARGET]].equals(encoded[KEYS + [TARGET]])
            or not np.allclose(shots["xGoal"], encoded["xGoal"], atol=1e-12, rtol=0)):
        raise ValueError("The prepared holdout differs from the checked raw snapshot.")
    return shots


def score_hockeyr(pbp_path, shots, source, lock):
    assets = config.ROOT / "02_Data" / "external" / "hockeyR"
    for filename, expected in lock["hockeyr_boosters"].items():
        if checksum(assets / filename) != expected:
            raise ValueError(f"The public booster {filename} differs from the frozen version.")
    pbp = pd.read_csv(pbp_path, usecols=PBP_COLUMNS, low_memory=False)
    nhl_games = shots["season"] * 1_000_000 + shots["game_id"]
    matched_pbp = pbp.loc[pbp["game_id"].isin(nhl_games)]
    expected_season = config.TEST_SEASONS[0] * 10_000 + config.TEST_SEASONS[0] + 1
    if set(matched_pbp["season"].astype(int)) != {expected_season}:
        raise ValueError("The hockeyR play-by-play must contain games from the holdout season.")
    scored, _ = score_pbp(matched_pbp, assets)
    matched, _ = align_with_moneypuck(scored, shots, source)
    scores = matched[KEYS + ["weight_adjusted"]].rename(columns={"weight_adjusted": "pred"})
    return align_predictions(scores, shots.set_index(KEYS), pbp_path, complete=False)["pred"].to_numpy()


def score_base_models(shots, raw_shots, columns, blend_lock, checkpoint):
    development, source = load_development_cohort()
    train = load_model_split("train", columns)
    results = shots[KEYS].copy()

    def record(name, compute):
        path = checkpoint / f"{name}.csv"
        if not path.exists():
            scores = pd.DataFrame({name: compute()})
            if len(scores) != len(shots):
                raise ValueError(f"{name} returned the wrong number of predictions.")
            validate_probabilities(scores, [name])
            with staging_directory(checkpoint) as temp:
                staged = temp / path.name
                scores.to_csv(staged, index=False)
                path.hardlink_to(staged)
        else:
            print(f"{name}: reusing the verified run checkpoint.", flush=True)
        scores = pd.read_csv(path)
        if len(scores) != len(shots):
            raise ValueError(f"Incomplete {name} checkpoint.")
        validate_probabilities(scores, [name])
        results[name] = scores[name]

    lightgbm_path = config.METRICS_DIR / "lightgbm_coarse_v2" / "manifest.json"
    lightgbm_lock = read_manifest(lightgbm_path)
    if (checksum(lightgbm_path) != blend_lock["lightgbm_manifest_sha256"] or lightgbm_lock["source"] != source
            or getattr(lgb, "__version__", None) != lightgbm_lock["lightgbm_version"]):
        raise ValueError("LightGBM settings, historical source, or package version differ from the lock.")

    def lightgbm_predictions():
        historical, _ = load_shots(("train",))
        fit, score = encode_roles(feature_frame(historical["train"]), feature_frame(raw_shots))
        model = lgb.LGBMClassifier(n_estimators=blend_lock["lightgbm_trees"], **lightgbm_lock["parameters"])
        model.fit(fit[list(PRE_SHOT_FEATURES)], historical["train"][TARGET])
        return model.predict_proba(score[list(PRE_SHOT_FEATURES)])[:, 1]

    def mlp_predictions():
        mlp = read_manifest(config.METRICS_DIR / "mlp_validation_replay_manifest.json")
        if mlp["source"] != source:
            raise ValueError("The MLP lock refers to a different historical source.")
        frames = scale_fold_features({"fit": train[columns], "score": shots[columns]}, mlp["scaling"])
        model = MLPClassifier(**mlp["parameters"])
        model.set_params(random_state=check_random_state(model.random_state))
        for _ in range(mlp["best_epoch"]):
            model.partial_fit(frames["fit"].to_numpy(), train[TARGET], classes=[0, 1])
        return model.predict_proba(frames["score"].to_numpy())[:, 1]

    record("money_lightgbm", lightgbm_predictions)
    with threadpool_limits(limits=4):
        logistic = pd.read_csv(config.METRICS_DIR / "logistic_val_trials.csv")
        parameters = json.loads(logistic.loc[logistic["selected"], "parameters"].item())
        record("logistic", lambda: fit_predict("logistic", train[columns].to_numpy(), train[TARGET].to_numpy(),
                                               shots[columns].to_numpy(), parameters))
        record("random_forest", lambda: fit_locked_forest(train, columns).predict_proba(shots[columns])[:, 1])
        record("mlp", mlp_predictions)
        for name, run in LOCKED_RUNS.items():
            lock = read_manifest(config.METRICS_DIR / f"cv_{run}_manifest.json")
            if lock["source"] != source or lock["seed"] != config.RANDOM_STATE:
                raise ValueError(f"{name} refers to a different historical source or seed.")
            record(name, lambda name=name, lock=lock: fit_locked(name, lock, development, raw_shots)[0])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hockeyr-pbp", type=Path, required=True, help="2026–27 SportsDataverse play-by-play CSV.")
    parser.add_argument("--output", type=Path, default=config.METRICS_DIR / "final_holdout")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists.")
    input_path = config.PRED_DIR / f"{args.output.name}_inputs.csv"
    if input_path.exists():
        parser.error(f"{input_path} already exists. Reuse it with blend_external.py evaluate.")
    snapshot = verified_snapshot()
    if not args.hockeyr_pbp.is_file():
        parser.error(f"Play-by-play not found at {args.hockeyr_pbp}.")
    external_manifest = config.METRICS_DIR / "external_blend_v2" / "manifest.json"
    internal_manifest = config.METRICS_DIR / "stack_lightgbm_coarse_v2" / "manifest.json"
    lock = read_manifest(external_manifest)
    if checksum(internal_manifest) != lock["internal_stack_manifest_sha256"]:
        raise ValueError("The internal stack differs from the frozen external blend.")
    source = config.RAW_DIR / snapshot["file"]
    shots = pd.read_csv(config.PROCESSED_DIR / "test.csv")
    raw_shots = raw_test_shots(source, shots)
    pbp_sha256 = checksum(args.hockeyr_pbp)
    hockeyr = score_hockeyr(args.hockeyr_pbp, shots, source, lock)
    if checksum(args.hockeyr_pbp) != pbp_sha256:
        raise ValueError("The play-by-play changed during scoring.")
    checkpoint = config.PRED_DIR / f"{args.output.name}_checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    provenance_paths = [
        Path(__file__), internal_manifest, external_manifest, config.PROCESSED_DIR / "feature_manifest.json",
        *(config.METRICS_DIR / name for name in (
            "logistic_val_trials.csv", "mlp_validation_replay_manifest.json", "cv_random_forest_refine_manifest.json",
            *(f"cv_{run}_manifest.json" for run in LOCKED_RUNS.values()),
        )),
    ]
    provenance = {"snapshot": snapshot, "files": {p.name: checksum(p) for p in provenance_paths}}
    checkpoint_manifest = checkpoint / "manifest.json"
    if checkpoint_manifest.is_file():
        if read_manifest(checkpoint_manifest) != provenance:
            raise ValueError("The saved checkpoints belong to a different snapshot or scoring recipe.")
    else:
        with checkpoint_manifest.open("x", encoding="utf-8") as stream:
            json.dump(provenance, stream, indent=2)
    inputs = score_base_models(shots, raw_shots, load_feature_columns(), lock, checkpoint).assign(hockeyr=hockeyr)
    validate_probabilities(inputs, read_manifest(internal_manifest)["model_order"] + [HOCKEYR])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config.PRED_DIR.mkdir(parents=True, exist_ok=True)
    with staging_directory(config.PRED_DIR) as temp:
        staged = temp / input_path.name
        inputs.to_csv(staged, index=False)
        input_path.hardlink_to(staged)
    evaluate_holdout(input_path, external_manifest, internal_manifest, args.output, pbp_sha256=pbp_sha256)


if __name__ == "__main__":
    main()
