"""
Classical baselines: Logistic Regression and HistGradientBoosting.

Both are tuned on the validation split (selection metric: validation PR-AUC)
and then refitted with the chosen hyper-parameters on the full train split.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from .metrics import pr_auc


def _subsample(X, y, n, seed=0):
    """Stratified-by-label random subsample used only to speed up tuning."""
    if n is None or len(y) <= n:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=n, replace=False)
    return X[idx], y[idx]


def make_logreg(C: float) -> LogisticRegression:
    # class_weight='balanced' re-weights the rare attack class.
    return LogisticRegression(C=C, class_weight="balanced", max_iter=500, solver="lbfgs")


def make_hgb(max_depth, learning_rate, min_samples_leaf, l2, seed=42) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=max_depth, learning_rate=learning_rate, min_samples_leaf=min_samples_leaf,
        l2_regularization=l2, max_iter=300, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=15, class_weight="balanced", random_state=seed,
    )


def tune(make_fn, grid, X_train, y_train, X_val, y_val, tune_rows=400_000):
    """
    Fit `make_fn(**params)` for every params in `grid` (on a train subsample for
    speed), score on the full validation split, and return (best_params, table).
    """
    Xs, ys = _subsample(X_train, y_train, tune_rows)
    rows = []
    for params in grid:
        start = time.perf_counter()
        model = make_fn(**params).fit(Xs, ys)
        score = pr_auc(y_val, model.predict_proba(X_val)[:, 1])
        rows.append({**params, "val PR-AUC": score, "fit s": time.perf_counter() - start})
        print(f"  {params} -> val PR-AUC={score:.5f}")
    best = max(rows, key=lambda r: r["val PR-AUC"])
    best_params = {k: best[k] for k in grid[0]}
    return best_params, rows


def fit_timed(model, X_train, y_train):
    """Fit and return (model, train_seconds)."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    return model, time.perf_counter() - start
