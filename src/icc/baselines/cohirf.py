"""
src/icc/baselines/cohirf.py

Faithful reimplementation of CoHiRF (Consensus Hierarchical Random Features)
for high-dimensional clustering, following Belucci, Lounici, Meziani, and Kostic (arXiv:2502.00380, 2025).
"""

import time
from typing import Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import KMeans

from .classical import ModelMetadata


class CoHiRF(BaseEstimator, ClusterMixin):
    """
    Consensus Hierarchical Random Features (CoHiRF) clustering model.

    Parameters
    ----------
    n_clusters : int, default=2
        The number of clusters to form.
    n_features_subspace : int or float, default=10
        Number of random features sampled per view. If float, fraction of D.
    repetitions : int, default=25
        Number of random feature projections / base clusterings per level.
    consensus_threshold : float, default=0.80
        Agreement fraction required to merge samples in unanimous consensus.
    max_iter : int, default=20
        Maximum hierarchical contraction iterations.
    random_state : int or None, default=None
        Random state seed for reproducibility.
    """

    def __init__(
        self,
        n_clusters: int = 2,
        n_features_subspace: Union[int, float] = 10,
        repetitions: int = 25,
        consensus_threshold: float = 0.80,
        max_iter: int = 20,
        random_state: Optional[int] = None,
    ):
        self.n_clusters = n_clusters
        self.n_features_subspace = n_features_subspace
        self.repetitions = repetitions
        self.consensus_threshold = consensus_threshold
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X: np.ndarray, y=None):
        X = np.asarray(X, dtype=np.float32)
        N, D = X.shape
        rng = np.random.RandomState(self.random_state)

        # Determine subspace dimensionality
        if isinstance(self.n_features_subspace, float):
            d_rf = max(2, min(D, int(np.floor(self.n_features_subspace * D))))
        else:
            d_rf = max(2, min(D, int(self.n_features_subspace)))

        # Track representative indices and parent assignments
        representatives: NDArray[np.int64] = np.arange(N, dtype=np.int64)
        parent_map: NDArray[np.int64] = np.arange(N, dtype=np.int64)
        n_levels = 0

        for iteration in range(self.max_iter):
            n_rep = len(representatives)
            if n_rep <= self.n_clusters:
                break

            X_rep = X[representatives]

            # 1. Generate M partitions on random feature subspaces
            partitions = np.empty((n_rep, self.repetitions), dtype=np.int32)
            for m in range(self.repetitions):
                feat_idx = rng.choice(D, size=d_rf, replace=False)
                X_sub = X_rep[:, feat_idx]
                k_m = min(self.n_clusters, n_rep)
                km = KMeans(n_clusters=k_m, n_init=1, max_iter=30, tol=1e-3, random_state=rng.randint(0, 1000000))
                partitions[:, m] = km.fit_predict(X_sub)

            # 2. Form consensus co-association on representatives
            if n_rep <= 2000:
                co_assoc = np.zeros((n_rep, n_rep), dtype=np.float32)
                for m in range(self.repetitions):
                    p = partitions[:, m]
                    co_assoc += p[:, None] == p[None, :]
                co_assoc /= float(self.repetitions)

                adj = (co_assoc >= self.consensus_threshold).astype(np.int32)
                n_groups, group_labels = connected_components(adj, directed=False)
            else:
                P_contig = np.ascontiguousarray(partitions)
                row_view = P_contig.view(np.dtype((np.void, P_contig.dtype.itemsize * P_contig.shape[1]))).ravel()
                _, uniq_idx, group_labels = np.unique(row_view, return_index=True, return_inverse=True)
                n_groups = len(uniq_idx)

            # Break if no further contraction or if contraction stagnates (< 2% reduction)
            if n_groups >= n_rep or (n_rep - n_groups) < max(1, int(0.02 * n_rep)):
                break

            n_levels += 1

            # 3. Vectorized representative selection (medoid closest to group centroid)
            counts = np.bincount(group_labels, minlength=n_groups).astype(np.float64)
            counts_safe = np.maximum(counts, 1.0)
            if D <= 512:
                centers = np.empty((n_groups, D), dtype=np.float64)
                for d_idx in range(D):
                    centers[:, d_idx] = (
                        np.bincount(group_labels, weights=X_rep[:, d_idx], minlength=n_groups) / counts_safe
                    )
            else:
                order = np.argsort(group_labels, kind="mergesort")
                sorted_gl = group_labels[order]
                splits = np.flatnonzero(np.diff(sorted_gl)) + 1
                starts = np.concatenate(([0], splits))
                centers = np.add.reduceat(X_rep[order].astype(np.float64), starts, axis=0) / counts_safe[:, None]

            sq_diff = np.empty(n_rep, dtype=np.float64)
            chunk = 65536
            for s_idx in range(0, n_rep, chunk):
                e_idx = min(n_rep, s_idx + chunk)
                diff_blk = X_rep[s_idx:e_idx].astype(np.float64) - centers[group_labels[s_idx:e_idx]]
                sq_diff[s_idx:e_idx] = np.einsum("ij,ij->i", diff_blk, diff_blk)

            best_order = np.lexsort((sq_diff, group_labels))
            sorted_groups = group_labels[best_order]
            first_occ = np.empty(n_rep, dtype=bool)
            first_occ[0] = True
            first_occ[1:] = sorted_groups[1:] != sorted_groups[:-1]
            best_local_per_group = best_order[first_occ]

            new_reps = representatives[best_local_per_group]
            parent_map[representatives] = new_reps[group_labels]
            representatives = new_reps

            if len(representatives) <= self.n_clusters:
                break

        # Final pass: cluster representatives into target K clusters
        X_rep = X[representatives]
        k_final = min(self.n_clusters, len(representatives))
        if len(representatives) > k_final:
            final_km = KMeans(n_clusters=k_final, n_init=5, random_state=rng.randint(0, 1000000))
            rep_labels = final_km.fit_predict(X_rep)
        else:
            rep_labels = np.arange(len(representatives), dtype=np.int64) % self.n_clusters

        # Vectorized path compression (pointer doubling in O(log(max_iter)) passes)
        curr = parent_map.copy()
        for _ in range(self.max_iter + 2):
            nxt = curr[curr]
            if np.array_equal(nxt, curr):
                break
            curr = nxt

        label_lookup = np.zeros(N, dtype=np.int64)
        label_lookup[representatives] = rep_labels
        resolved_parents = label_lookup[curr]

        # Compute cluster centroids in input space without materializing full copies
        centroids = np.zeros((k_final, D), dtype=np.float64)
        c_counts = np.bincount(resolved_parents, minlength=k_final)
        for c_idx in range(k_final):
            if c_counts[c_idx] > 0:
                if N <= 100000:
                    centroids[c_idx] = np.mean(X[resolved_parents == c_idx], axis=0, dtype=np.float64)
                else:
                    # Chunked sum for multi-million-row arrays
                    c_sum = np.zeros(D, dtype=np.float64)
                    for s_idx in range(0, N, 65536):
                        e_idx = min(N, s_idx + 65536)
                        mask_blk = resolved_parents[s_idx:e_idx] == c_idx
                        if np.any(mask_blk):
                            c_sum += np.sum(X[s_idx:e_idx][mask_blk], axis=0, dtype=np.float64)
                    centroids[c_idx] = c_sum / float(c_counts[c_idx])

        self.labels_ = resolved_parents
        self.representatives_ = representatives
        self.n_levels_ = n_levels
        self.centroids_ = centroids
        return self

    def fit_predict(self, X: np.ndarray, y=None) -> np.ndarray:
        self.fit(X, y)
        return self.labels_


def run_cohirf(
    X: np.ndarray,
    k: int,
    repetitions: int = 25,
    seed: int = 42,
) -> Tuple[np.ndarray, float, ModelMetadata]:
    """
    Adapter running CoHiRF baseline.

    Parameters
    ----------
    X : np.ndarray of shape (N, D)
    k : int
    repetitions : int, default=25
    seed : int, default=42

    Returns
    -------
    labels : np.ndarray of shape (N,)
    runtime_seconds : float
    metadata : ModelMetadata
    """
    t0 = time.perf_counter()
    model = CoHiRF(n_clusters=k, repetitions=repetitions, random_state=seed)
    labels = model.fit_predict(X)
    runtime = time.perf_counter() - t0
    meta = ModelMetadata(
        X.shape[0],
        method="cohirf",
        n_samples=X.shape[0],
        n_features=X.shape[1],
        n_clusters=k,
        centroids=model.centroids_,
        n_levels=model.n_levels_,
        n_representatives=len(model.representatives_),
    )
    return labels, runtime, meta
