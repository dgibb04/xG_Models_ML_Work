"""Join locked base predictions by shot key for stack fitting and validation."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xg_utils import config
from xg_utils.data import load_model_split
from xg_utils.features import GAME_KEYS, KEYS, TARGET
from xg_utils.report_staging import staging_directory


LOCKED_MODELS = {
    "logistic": ("logistic_reference", "candidate_1", "logistic"),
    "xgboost": ("xgb_unscaled", "candidate_1", "xgboost"),
    "random_forest": ("random_forest_locked_stack", "candidate_1", "random_forest"),
    "mlp": ("mlp_locked_stack", "candidate_1", "mlp"),
    "polynomial_explicit_svm": ("poly_explicit_full_overnight", "candidate_1", "polynomial_explicit_svm"),
    "rbf_svm": ("rbf_100k_after_restart", "candidate_1", "rbf_svm"),
    "linear_full_svm": ("linear_full_reference", "linear_full_c1", "linear_full_svm"),
}


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def align_predictions(frame, shots, path, *, complete=True):
    """Align predictions to the audited keys and reject missing or invalid rows."""
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f"{path.name} contains missing or duplicate shot keys.")
    if not frame["pred"].between(0, 1).all():
        raise ValueError(f"{path.name} contains invalid probabilities.")
    indexed = frame.set_index(KEYS)
    if not indexed.index.isin(shots.index).all():
        raise ValueError(f"{path.name} contains shots outside the expected cohort.")
    aligned = indexed.reindex(shots.index)
    if complete and aligned["pred"].isna().any():
        raise ValueError(f"{path.name} does not cover every shot in the expected cohort.")
    if TARGET in aligned:
        matched = aligned["pred"].notna()
        if not aligned.loc[matched, TARGET].eq(shots.loc[matched, TARGET]).all():
            raise ValueError(f"{path.name} contains goal labels that disagree with the shared data.")
    return aligned


def oof_predictions(path, candidate, development):
    columns = KEYS + [TARGET, "pred", "fold", "candidate", "split"]
    scores = pd.read_csv(path, usecols=columns)
    rows = scores.loc[scores["split"].eq("oof") & scores["candidate"].eq(candidate)]
    aligned = align_predictions(rows, development, path)
    fold = aligned["fold"]
    if set(fold) != {1, 2, 3, 4, 5} or fold.groupby(level=GAME_KEYS).nunique().ne(1).any():
        raise ValueError(f"{path.name} does not assign each game to one of five folds.")
    return aligned


def load_models(additional):
    paths = {
        name: (config.PRED_DIR / f"cv_{run}_scores.csv", candidate,
               config.PRED_DIR / f"{validation_name}_val.csv")
        for name, (run, candidate, validation_name) in LOCKED_MODELS.items()
    }
    for name, oof, candidate, validation in additional:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in paths or name in {TARGET, "fold", *KEYS}:
            raise ValueError(f"Invalid or duplicate base model name: {name}.")
        paths[name] = (Path(oof), candidate, Path(validation))
    return paths


def build_matrices(models, benchmarks):
    development = load_model_split("train", []).set_index(KEYS)
    validation = load_model_split("val", []).set_index(KEYS)
    source_files = {}
    for name, (oof_path, candidate, val_path) in models.items():
        oof = oof_predictions(oof_path, candidate, development)
        if "fold" not in development:
            development["fold"] = oof["fold"]
        if not development["fold"].eq(oof["fold"]).all():
            raise ValueError(f"{oof_path.name} differs from the shared outer fold assignments.")
        development[name] = oof["pred"]
        val_scores = pd.read_csv(val_path, usecols=KEYS + ["pred"])
        validation[name] = align_predictions(val_scores, validation, val_path)["pred"]
        source_files[name] = {
            "oof": str(oof_path), "oof_sha256": checksum(oof_path), "candidate": candidate,
            "validation": str(val_path), "validation_sha256": checksum(val_path),
        }

    benchmark_matrix = validation.copy()
    benchmark_files = {}
    for name, filename in benchmarks:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in {*benchmark_matrix.columns, *KEYS}:
            raise ValueError(f"Invalid or duplicate benchmark name: {name}.")
        path = Path(filename)
        scores = pd.read_csv(path, usecols=KEYS + ["pred"])
        benchmark_matrix[name] = align_predictions(scores, validation, path, complete=False)["pred"]
        matched = int(benchmark_matrix[name].notna().sum())
        if not matched:
            raise ValueError(f"{path.name} has no matched validation shots.")
        benchmark_files[name] = {"path": str(path), "sha256": checksum(path), "matched_shots": matched}

    outputs = {"development_oof.csv": development, "validation.csv": validation}
    if benchmarks:
        outputs["validation_benchmarks.csv"] = benchmark_matrix
    return outputs, {"models": source_files, "validation_benchmarks": benchmark_files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="base_v1", help="New output directory under processed/stacking.")
    parser.add_argument("--candidate", action="append", nargs=4, default=[],
                        metavar=("NAME", "OOF_CSV", "CV_CANDIDATE", "VALIDATION_CSV"))
    parser.add_argument("--benchmark", action="append", nargs=2, default=[],
                        metavar=("NAME", "VALIDATION_CSV"),
                        help="External predictions with project shot keys for the validation comparison only.")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.run_id):
        parser.error("--run-id must use lowercase letters, digits, hyphens or underscores.")
    root = config.PROCESSED_DIR / "stacking"
    output_dir = root / args.run_id
    if output_dir.exists():
        parser.error(f"{output_dir} already exists. Use a new run ID.")

    matrices, manifest = build_matrices(load_models(args.candidate), args.benchmark)
    root.mkdir(parents=True, exist_ok=True)
    with staging_directory(root) as scratch:
        staged = Path(scratch) / args.run_id
        staged.mkdir()
        manifest["outputs"] = {}
        for filename, frame in matrices.items():
            path = staged / filename
            frame.reset_index().to_csv(path, index=False)
            manifest["outputs"][filename] = {"shots": len(frame), "sha256": checksum(path)}
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(output_dir)
    for filename, details in manifest["outputs"].items():
        print(f"{output_dir / filename}: {details['shots']:,} shots")


if __name__ == "__main__":
    main()
