"""Common evaluation so every model is scored the same way."""
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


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
