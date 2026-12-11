"""
Zero-leakage unsupervised feature preprocessing for clustering benchmarks.

Pipeline (fit strictly on training/discovered matrix X_train):
    1. Column-median imputation (fallback 0.0 for all-NaN columns)
    2. Drop zero-variance columns (var <= var_threshold)
    3. Optional feature standardization (zero mean, unit variance)

Automatically retains float32 precision for large arrays (N >= 50,000) to avoid
unnecessary memory duplication.
"""

import warnings
from typing import Any, Optional

import numpy as np


class ZeroLeakagePreprocessor:
    """
    Leakage-free tabular preprocessor implementing fit(X_train) -> transform(X).

    Parameters
    ----------
    var_threshold : float, default=1e-12
        Columns with variance <= var_threshold on imputed X_train are dropped.
    standardize : bool, default=True
        If True, centers and scales kept columns to zero mean and unit variance.
        Set False for sparse TF-IDF representations (e.g. newsgroups20).
    large_n_threshold : int, default=50000
        Arrays with N >= large_n_threshold are processed/output in float32.
    col_block_size : int, default=256
        Column block width used during fit to bound peak temporary memory.
    """

    def __init__(
        self,
        var_threshold: float = 1e-12,
        standardize: bool = True,
        large_n_threshold: int = 50000,
        col_block_size: int = 256,
    ):
        self.var_threshold = float(var_threshold)
        self.standardize = bool(standardize)
        self.large_n_threshold = int(large_n_threshold)
        self.col_block_size = int(col_block_size)

        self.n_features_in_: Optional[int] = None
        self.n_features_out_: Optional[int] = None
        self.medians_: Optional[np.ndarray] = None
        self.variances_: Optional[np.ndarray] = None
        self.keep_mask_: Optional[np.ndarray] = None
        self.dropped_features_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: Any, y: Any = None) -> "ZeroLeakagePreprocessor":
        """Fit imputation medians, zero-variance mask, and scaler stats on X only."""
        del y  # Strictly unsupervised: ground-truth labels are never accessed
        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {X_arr.shape}")

        n_samples, n_features = X_arr.shape
        self.n_features_in_ = int(n_features)

        medians = np.zeros(n_features, dtype=np.float64)
        variances = np.zeros(n_features, dtype=np.float64)
        means = np.zeros(n_features, dtype=np.float64)

        work_dtype = np.float32 if (n_samples >= self.large_n_threshold or X_arr.dtype == np.float32) else np.float64

        for start in range(0, n_features, self.col_block_size):
            end = min(n_features, start + self.col_block_size)
            blk = np.asarray(X_arr[:, start:end], dtype=work_dtype)
            has_nan = bool(np.isnan(blk).any())

            if has_nan:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med_blk = np.nanmedian(blk, axis=0).astype(np.float64)
                med_blk = np.where(np.isfinite(med_blk), med_blk, 0.0)
                blk_imp = blk.copy()
                nan_rows, nan_cols = np.where(np.isnan(blk_imp))
                blk_imp[nan_rows, nan_cols] = med_blk[nan_cols].astype(work_dtype)
            else:
                med_blk = np.median(blk, axis=0).astype(np.float64)
                med_blk = np.where(np.isfinite(med_blk), med_blk, 0.0)
                blk_imp = blk

            medians[start:end] = med_blk
            means[start:end] = np.mean(blk_imp, axis=0, dtype=np.float64)
            variances[start:end] = np.var(blk_imp, axis=0, dtype=np.float64)

        keep_mask = np.isfinite(variances) & (variances > self.var_threshold)
        self.medians_ = medians
        self.variances_ = variances
        self.keep_mask_ = keep_mask
        self.dropped_features_ = np.flatnonzero(~keep_mask)
        self.n_features_out_ = int(np.sum(keep_mask))

        if self.standardize:
            self.mean_ = means[keep_mask]
            stds = np.sqrt(variances[keep_mask])
            stds = np.where(stds > 1e-12, stds, 1.0)
            self.scale_ = stds
        else:
            self.mean_ = np.zeros(self.n_features_out_, dtype=np.float64)
            self.scale_ = np.ones(self.n_features_out_, dtype=np.float64)

        return self

    def transform(self, X: Any) -> np.ndarray:
        """Apply fitted median imputation, zero-variance column removal, and scaling."""
        if self.keep_mask_ is None or self.medians_ is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("ZeroLeakagePreprocessor must be fitted before calling transform().")

        X_arr = np.asarray(X)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2D array with {self.n_features_in_} features, got shape {X_arr.shape}"
            )

        n_samples = X_arr.shape[0]
        out_dtype = np.float32 if (n_samples >= self.large_n_threshold or X_arr.dtype == np.float32) else np.float64

        X_out = np.array(X_arr[:, self.keep_mask_], dtype=out_dtype, copy=True)
        if X_out.shape[1] == 0:
            return X_out

        if np.isnan(X_out).any():
            kept_medians = self.medians_[self.keep_mask_].astype(out_dtype)
            nan_rows, nan_cols = np.where(np.isnan(X_out))
            X_out[nan_rows, nan_cols] = kept_medians[nan_cols]

        if self.standardize:
            X_out -= self.mean_.astype(out_dtype)
            X_out /= self.scale_.astype(out_dtype)

        return X_out

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        """Fit preprocessor on X and return transformed X."""
        return self.fit(X, y=y).transform(X)


__all__ = ["ZeroLeakagePreprocessor"]
