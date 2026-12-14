"""
Preprocessing that is fitted on the TRAIN split only.

Steps:
  1. +/-Inf  -> NaN   (stateless)
  2. signed log transform  x -> sign(x) * log1p(|x|)   (stateless)
     Flow features span 10+ orders of magnitude (bytes/s, microseconds); the log
     makes them usable for linear models and neural networks.
  3. median imputation      (medians learned on train)
  4. standard scaling       (mean/std learned on train)
  5. clipping to [-10, 10]  (protects the MLP from extreme outliers in val/test)

Everything is done in float32 and in chunks so the full dataset fits in 8 GB RAM.
"""
from __future__ import annotations

import numpy as np


def signed_log_inplace(Z: np.ndarray) -> np.ndarray:
    """In-place sign(x) * log(1 + |x|); keeps zero at zero, handles negatives."""
    sign = np.sign(Z)
    np.abs(Z, out=Z)
    np.log1p(Z, out=Z)
    Z *= sign
    return Z


class FlowPreprocessor:
    """Train-only fitted preprocessing pipeline (see module docstring)."""

    def __init__(self, clip: float = 10.0, chunk_rows: int = 200_000):
        self.clip = clip
        self.chunk_rows = chunk_rows
        self.median_ = self.mean_ = self.std_ = None

    def _stateless(self, X: np.ndarray) -> np.ndarray:
        Z = np.array(X, dtype=np.float32, copy=True)
        Z[~np.isfinite(Z)] = np.nan            # step 1
        return signed_log_inplace(Z)           # step 2 (NaN stays NaN)

    def fit(self, X_train: np.ndarray) -> "FlowPreprocessor":
        Z = self._stateless(X_train)
        self.median_ = np.nanmedian(Z, axis=0).astype(np.float32)   # step 3 (train only)
        nan_r, nan_c = np.where(np.isnan(Z))
        Z[nan_r, nan_c] = self.median_[nan_c]
        self.mean_ = Z.mean(axis=0, dtype=np.float64).astype(np.float32)  # step 4 (train only)
        std = Z.std(axis=0, dtype=np.float64).astype(np.float32)
        self.std_ = np.where(std > 0, std, 1.0).astype(np.float32)        # constant column -> 1
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        out = np.empty((len(X), X.shape[1]), dtype=np.float32)
        for i in range(0, len(X), self.chunk_rows):
            Z = self._stateless(X[i:i + self.chunk_rows])
            nan_r, nan_c = np.where(np.isnan(Z))
            Z[nan_r, nan_c] = self.median_[nan_c]
            Z -= self.mean_
            Z /= self.std_
            np.clip(Z, -self.clip, self.clip, out=Z)                  # step 5
            out[i:i + len(Z)] = Z
        return out
