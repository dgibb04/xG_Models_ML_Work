"""Compare raw SVM ranking with calibrated probabilities by data split."""

import numpy as np
from sklearn.metrics import roc_auc_score

from xg_utils.features import KEYS, TARGET
from xg_utils.metrics import evaluate


def score_svm_cohort(shots, split, margins, probabilities):
    """Return keyed per-shot scores and one summary row for a declared split."""
    margins, probabilities = np.asarray(margins), np.asarray(probabilities)
    if margins.shape != (len(shots),) or probabilities.shape != (len(shots),):
        raise ValueError(f"{split} needs one margin and one probability per shot.")
    if not np.isfinite(margins).all() or not ((0 <= probabilities) & (probabilities <= 1)).all():
        raise ValueError(f"{split} contains non-finite margins or invalid probabilities.")
    goals = shots[TARGET]
    scores = shots[KEYS + [TARGET]].assign(split=split, margin=margins, calibrated_xg=probabilities)
    metrics = evaluate(goals, probabilities, split)
    auc = metrics.pop("auc")
    metrics.pop("model")
    return scores, {
        "split": split, "goals": int(goals.sum()), "goal_rate": goals.mean(),
        "raw_margin_auc": roc_auc_score(goals, margins), "calibrated_auc": auc, **metrics,
    }
