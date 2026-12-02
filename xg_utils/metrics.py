"""Common evaluation so every model is scored the same way."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from xg_utils.config import RANDOM_STATE
from xg_utils.features import GAME_KEYS, TARGET


def evaluate(y_true, y_pred, name="model"):
    """Return AUC, log-loss, Brier score and calibration ratio (predicted / actual goals)."""
    y_true = np.asarray(y_true)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "model": name,
        "n_shots": len(y_true),
        "auc": roc_auc_score(y_true, y_pred),
        "log_loss": log_loss(y_true, y_pred),
        "brier": brier_score_loss(y_true, y_pred),
        "xg_per_goal": y_pred.sum() / y_true.sum(),
    }


def paired_game_intervals(shots, predictions, reference):
    """Estimate 95% intervals for shot-weighted loss differences over 5,000 game resamples."""
    probabilities = predictions.clip(1e-6, 1 - 1e-6)
    goal = shots[TARGET].to_numpy()[:, None]
    losses = -goal * np.log(probabilities) - (1 - goal) * np.log1p(-probabilities)
    deltas = losses.sub(losses[reference], axis=0)
    games = deltas.groupby([shots[key] for key in GAME_KEYS], sort=False)
    game_losses, game_sizes = games.sum().to_numpy(), games.size().to_numpy()
    n_games = len(game_sizes)

    rng = np.random.default_rng(RANDOM_STATE)
    draws = []
    for _ in range(20):
        sampled = rng.integers(n_games, size=(250, n_games))
        draws.append(game_losses[sampled].sum(axis=1) / game_sizes[sampled].sum(axis=1)[:, None])
    bounds = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0).T
    return pd.DataFrame(bounds, index=predictions.columns, columns=["delta_ci_low", "delta_ci_high"])
