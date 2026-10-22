"""Train one surrogate per evaluator and measure it on conversations it has never seen.

Every labeled trace gets a fail score from a model that did not train on its conversation
(grouped k-fold), so the lift and the feature importances are measured out of sample.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

BUDGETS = (0.02, 0.05, 0.10)
MIN_LABELS = 50  # below this, lift at a 2% budget rests on one trace
MIN_EACH = 10  # passes and fails each
FOLDS = 5
IMPORTANCE_ROWS = 2000


def new_model(seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(random_state=seed)


def lift_at(y: np.ndarray, fail_score: np.ndarray, budget: float) -> tuple[float, int]:
    """Failure rate in the top ``budget`` share by fail score, over the overall rate."""
    k = max(1, round(budget * len(y)))
    top = np.argsort(-fail_score, kind="stable")[:k]
    return float(y[top].mean() / y.mean()), k


def ceiling(rate: float, budget: float) -> float:
    """The best possible lift. A perfect ranking fills the budget with failures, so it finds
    at most 1/budget times the overall rate, and never more than 1/rate."""
    return min(1 / rate, 1 / budget)


def evaluate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0) -> dict:
    """Out-of-fold fail scores, lift at each budget, AUC, and permutation importances.

    Returns {"skipped": reason} when there are too few labels to measure anything."""
    n_fail, n_pass = int(y.sum()), int(len(y) - y.sum())
    n_groups = len(set(groups))
    if len(y) < MIN_LABELS or min(n_fail, n_pass) < MIN_EACH or n_groups < FOLDS:
        short = ("too few scored" if len(y) < MIN_LABELS else "too few fails" if n_fail < MIN_EACH
                 else "too few passes" if n_pass < MIN_EACH else "too few conversations")
        return {"skipped": f"{len(y)} scored traces ({n_fail} fails, {n_pass} passes, {n_groups} conversations), "
                           f"and it needs at least {MIN_LABELS} with {MIN_EACH} of each", "short": short}
    oof = np.full(len(y), np.nan)
    importances = []
    for train, test in GroupKFold(n_splits=FOLDS).split(X, y, groups):
        if len(set(y[train])) < 2:
            continue
        model = new_model(seed).fit(X[train], y[train])
        oof[test] = model.predict_proba(X[test])[:, 1]
        if len(set(y[test])) == 2:
            # a few thousand held-out rows rank the features as well as all of them, much faster
            sub = test if len(test) <= IMPORTANCE_ROWS else np.random.default_rng(seed).choice(test, IMPORTANCE_ROWS, replace=False)
            if len(set(y[sub])) < 2:
                sub = test
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pi = permutation_importance(model, X[sub], y[sub], scoring="roc_auc", n_repeats=5, random_state=seed)
            importances.append(pi.importances_mean)
    scored = ~np.isnan(oof)
    y_s, s = y[scored], oof[scored]
    rate = float(y_s.mean())
    lifts = {}
    for b in BUDGETS:
        lift, k = lift_at(y_s, s, b)
        top = np.argsort(-s, kind="stable")[:k]
        lifts[b] = {"lift": lift, "ceiling": ceiling(rate, b), "n_top": k, "fail_rate_top": float(y_s[top].mean())}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pass_mean, fail_mean = np.nanmean(X[y == 0], axis=0), np.nanmean(X[y == 1], axis=0)
    return {
        "n": int(scored.sum()),
        "fail_rate": rate,
        "auc": float(roc_auc_score(y_s, s)),
        "lifts": lifts,
        "importance": np.mean(importances, axis=0) if importances else np.zeros(X.shape[1]),
        # more of the feature goes with a pass (+1) or a fail (-1), from the evaluator's own labels
        "direction": np.sign(np.nan_to_num(pass_mean - fail_mean)),
    }


def fit_and_score(X: np.ndarray, y: np.ndarray, X_new: np.ndarray, seed: int = 0) -> np.ndarray:
    """Fail scores for new traces from a model refit on every labeled trace."""
    return new_model(seed).fit(X, y).predict_proba(X_new)[:, 1]
