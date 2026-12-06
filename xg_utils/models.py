"""Model wrappers that are not plain scikit-learn or XGBoost estimators."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.preprocessing import PolynomialFeatures

SKATER_COLUMNS = ("shootingSkaters", "defendingSkaters")
STRENGTH_STATES = ("even", "advantage", "disadvantage")


class QuadraticKernelFeatures(TransformerMixin, BaseEstimator):
    """Map rows to features with dot product (gamma * x @ y + 1) ** 2."""

    def __init__(self, gamma=0.03125):
        self.gamma = gamma

    def fit(self, X, y=None):
        self.polynomial_ = PolynomialFeatures(degree=2).fit(X)
        powers = self.polynomial_.powers_
        degree = powers.sum(axis=1)
        self.weights_ = self.gamma ** (degree / 2)
        # Linear terms and products of distinct columns appear twice in the kernel expansion.
        self.weights_[powers.max(axis=1) == 1] *= np.sqrt(2)
        return self

    def transform(self, X):
        features = self.polynomial_.transform(X)
        features *= self.weights_
        return features


def strength_states(features):
    """Label each shot even, advantage (power play) or disadvantage (short-handed) from raw skater counts."""
    shooting, defending = (features[col].to_numpy() for col in SKATER_COLUMNS)
    counts = np.concatenate([shooting, defending]).astype(float)
    # Scaled counts are not whole numbers of at least one. The raw data has a few unusual counts
    # (for example 7 against 5), so check the form of the values rather than a fixed range.
    if not ((counts >= 1).all() and (counts == np.round(counts)).all()):
        raise ValueError("Strength states need unscaled skater counts (whole numbers). Run with --scaling none.")
    return np.select([shooting > defending, shooting < defending], ["advantage", "disadvantage"], default="even")


class StrengthStateModel(ClassifierMixin, BaseEstimator):
    """Fit one copy of `estimator` per strength state and route each shot to its state's model.

    Public hockey xG models fit separate even-strength, power-play and short-handed models. This
    tests that against a single model that already sees the skater counts. Each state's model gets
    its own early stopping on the same held-out games, restricted to that state's shots.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, eval_set=None, **fit_params):
        states, y = strength_states(X), np.asarray(y)
        stop_states = None if eval_set is None else strength_states(eval_set[0][0])
        self.models_ = {}
        for state in STRENGTH_STATES:
            rows = states == state
            params = dict(fit_params)
            if eval_set is not None:
                stop_x, stop_y = eval_set[0]
                stop_rows = stop_states == state
                params["eval_set"] = [(stop_x[stop_rows], np.asarray(stop_y)[stop_rows])]
            self.models_[state] = clone(self.estimator).fit(X[rows], y[rows], **params)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        states = strength_states(X)
        prob = np.zeros((len(X), 2))
        for state, model in self.models_.items():
            rows = states == state
            if rows.any():
                prob[rows] = model.predict_proba(X[rows])
        return prob

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]

    def early_stopping_info(self):
        """Trees kept per state; at the limit if any state's training reached its tree limit."""
        info = {f"trees_{state}": int(model.best_iteration) + 1 for state, model in self.models_.items()}
        info["trees"] = max(info.values())
        info["trees_at_limit"] = any(
            model.get_booster().num_boosted_rounds() >= model.get_params()["n_estimators"]
            for model in self.models_.values()
        )
        return info
