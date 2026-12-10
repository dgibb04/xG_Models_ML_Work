"""Fit the three baseline models and score them on 2025-26."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from xg_utils import config
from xg_utils.data import load_feature_columns, load_model_split
from xg_utils.features import GEOMETRY, KEYS, TARGET
from xg_utils.metrics import evaluate

WORKERS = 4
GRIDS = {
    "logistic_geometry": [{"C": value} for value in (.001, .01, .1, 1)],
    "logistic": [{"C": value} for value in (.001, .01, .1, 1)],
    "gaussian_nb": [{"var_smoothing": value} for value in (.0001, .01, .1, 1, 10)],
}


def fit_predict(name, train, target, val, params):
    if name == "gaussian_nb":
        estimator = GaussianNB(**params)
    else:
        estimator = LogisticRegression(max_iter=1000, **params)
    model = make_pipeline(StandardScaler(), estimator)
    return model.fit(train, target).predict_proba(val)[:, 1]


def train_model(name, train, val, columns):
    use = GEOMETRY if name == "logistic_geometry" else columns
    train_x, val_x = train[use].to_numpy(), val[use].to_numpy()
    train_y, val_y = train[TARGET].to_numpy(), val[TARGET].to_numpy()
    best_pred, best_loss = None, float("inf")
    trials = []
    for params in GRIDS[name]:
        pred = fit_predict(name, train_x, train_y, val_x, params)
        metrics = evaluate(val_y, pred, name)
        trial = {**metrics, "parameters": json.dumps(params, sort_keys=True)}
        trials.append(trial)
        print(f"{name} {trial['parameters']} log loss {metrics['log_loss']:.6f}", flush=True)
        if metrics["log_loss"] < best_loss:
            best_pred, best_loss = pred, metrics["log_loss"]
    table = pd.DataFrame(trials)
    table["selected"] = table.index == table["log_loss"].idxmin()
    table.to_csv(config.METRICS_DIR / f"{name}_val_trials.csv", index=False, float_format="%.8f")
    val[KEYS].assign(pred=best_pred).to_csv(config.PRED_DIR / f"{name}_val.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=GRIDS, default=list(GRIDS))
    args = parser.parse_args()
    columns = load_feature_columns()
    train, val = (load_model_split(name, columns) for name in ("train", "val"))
    config.PRED_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=WORKERS):
        for name in dict.fromkeys(args.models):
            train_model(name, train, val, columns)


if __name__ == "__main__":
    main()
