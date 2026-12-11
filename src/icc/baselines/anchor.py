"""
Anchor-based scalable clustering baselines for the ICC benchmark suite.

Methods:
- FCAG: Fast Clustering with Anchor Guidance (Nie, Xue, Yu, Li; IEEE TPAMI 2024, doi:10.1109/TPAMI.2023.3318603). NOTE: this is a k-means++-anchor spectral re-implementation, not the paper's PGD/IRW/CD solvers.
- FastMVC: [STUB] random-subspace anchor-graph SURROGATE. It is NOT a faithful implementation of FastMICE (Huang, Wang, Lai; IEEE TKDE 2023, doi:10.1109/TKDE.2023.3236698), the closest published method. Do not report it as that method.

References:
    Nie, Xue, Yu, Li. "Fast Clustering With Anchor Guidance."
    IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 2024.
"""

import time
from typing import Tuple

import numpy as np
import scipy.linalg as sla
from scipy.spatial.distance import cdist

from icc.baselines.classical import ModelMetadata

_SKLEARN_AVAILABLE = False
try:
    from sklearn.cluster import KMeans as _SkKMeans
    from sklearn.cluster import kmeans_plusplus as _sk_kmeans_plusplus

    _test = _SkKMeans(n_clusters=2, n_init=1).fit_predict(np.zeros((4, 2)))
    _SKLEARN_AVAILABLE = True
except (ImportError, Exception):
    _SKLEARN_AVAILABLE = False


def _kmeans_plusplus_fallback(X: np.ndarray, n_clusters: int, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    n = X.shape[0]
    first_idx = int(rng.integers(0, n))
    indices = [first_idx]
    centers = [X[first_idx]]
    for _ in range(1, n_clusters):
        dists = np.min(cdist(X, np.array(centers), metric="sqeuclidean"), axis=1)
        dists_sum = float(dists.sum())
        if dists_sum < 1e-12:
            probs = np.ones(n) / n
        else:
            probs = dists / dists_sum
        next_idx = int(rng.choice(n, p=probs))
        indices.append(next_idx)
        centers.append(X[next_idx])
    return np.array(centers), np.array(indices, dtype=int)


def _kmeans_cluster(X: np.ndarray, k: int, random_state: int = 42, n_init: int = 10) -> np.ndarray:
    if _SKLEARN_AVAILABLE:
        try:
            return _SkKMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit_predict(X).astype(np.int64)
        except Exception:
            pass
    from icc.core import run_clusterer

    return run_clusterer("kmeans", X, k, seed=random_state).astype(np.int64)


def construct_anchor_bipartite_graph(
    X: np.ndarray,
    anchors: np.ndarray,
    s: int = 5,
    chunk_size: int = 8192,
) -> np.ndarray:
    """
    Construct sample-to-anchor bipartite similarity matrix Z.

    Uses adaptive neighbor weighting from Nie et al. (IEEE TPAMI 2024):
    For each sample x_i and its s nearest anchors, weights are assigned such that:
        z_{ij} = (d_{i, (s+1)} - d_{ij}) / (s * d_{i, (s+1)} - sum_{l=1}^s d_{il})
    subject to z_i >= 0 and sum_j z_{ij} = 1.

    Uses chunked distance computation when N > 15000 to bound memory overhead.

    Parameters
    ----------
    X : np.ndarray of shape (N, D)
        Input feature matrix.
    anchors : np.ndarray of shape (m, D)
        Anchor point coordinates.
    s : int, default=5
        Number of nearest anchors to connect per sample.
    chunk_size : int, default=8192
        Row batch size when N > 15000.

    Returns
    -------
    Z : np.ndarray of shape (N, m)
        Row-stochastic bipartite affinity matrix with Z 1_m = 1_N.
    """
    X_arr = np.asarray(X)
    anchors_arr = np.asarray(anchors)
    N, _ = X_arr.shape
    m = anchors_arr.shape[0]

    s_actual = max(1, min(s, m - 1)) if m > 1 else 1
    out_dtype = np.float32 if (N >= 50000 or X_arr.dtype == np.float32) else np.float64
    Z = np.zeros((N, m), dtype=out_dtype)

    step = N if N <= 15000 else max(1, int(chunk_size))
    for start in range(0, N, step):
        end = min(N, start + step)
        dist = cdist(
            np.asarray(X_arr[start:end], dtype=np.float64),
            np.asarray(anchors_arr, dtype=np.float64),
            metric="sqeuclidean",
        )

        if m > s_actual + 1:
            idx = np.argpartition(dist, s_actual, axis=1)[:, : s_actual + 1]
            sub_dist = np.take_along_axis(dist, idx, axis=1)
            sub_order = np.argsort(sub_dist, axis=1)
            sorted_idx = np.take_along_axis(idx, sub_order, axis=1)
            sorted_dist = np.take_along_axis(sub_dist, sub_order, axis=1)

            d_s1 = sorted_dist[:, s_actual : s_actual + 1]
            d_top = sorted_dist[:, :s_actual]
            denom = s_actual * d_s1 - np.sum(d_top, axis=1, keepdims=True)

            w = np.where(
                denom > 1e-12,
                (d_s1 - d_top) / np.maximum(denom, 1e-12),
                1.0 / s_actual,
            )
            Z_blk = np.zeros((end - start, m), dtype=out_dtype)
            np.put_along_axis(Z_blk, sorted_idx[:, :s_actual], w.astype(out_dtype), axis=1)
        else:
            inv_d = 1.0 / (dist + 1e-6)
            Z_blk = (inv_d / inv_d.sum(axis=1, keepdims=True)).astype(out_dtype)

        row_sums = Z_blk.sum(axis=1, keepdims=True)
        row_sums[row_sums < 1e-12] = 1.0
        Z_blk /= row_sums
        Z[start:end] = Z_blk

    return Z


def run_fcag(
    X: np.ndarray,
    k: int,
    n_anchors: int = 100,
    seed: int = 42,
    **kwargs,
) -> Tuple[np.ndarray, float, ModelMetadata]:
    """
    Execute Fast Clustering with Anchor Guidance (FCAG, Nie et al., IEEE TPAMI 2024).

    Core steps:
    a) Select m anchor points via k-means++.
    b) Construct anchor-to-sample bipartite graph Z in O(N m).
    c) Solve generalized eigenvalue problem on m x m matrix M = D_c^{-1/2} Z^T Z D_c^{-1/2}.
       Project eigenvectors to samples via F = Z D_c^{-1/2} U_m Lambda^{-1/2} in O(N m k).
    d) Discretize row-normalized eigenvectors for final cluster assignment.

    Parameters
    ----------
    X : np.ndarray of shape (N, D)
        Input feature matrix.
    k : int
        Number of clusters (k >= 2).
    n_anchors : int, default=100
        Number of anchor points to select. Clamped to [k, N].
    seed : int, default=42
        Random seed for reproducibility.
    **kwargs : dict
        Optional hyperparameters:
        - s : int, number of nearest anchors per sample (default: 5)
        - n_init : int, number of k-means initializations for discretization (default: 10)

    Returns
    -------
    labels : np.ndarray of shape (N,)
        Cluster assignments (int64, values in 0 to k-1).
    runtime_seconds : float
        Elapsed execution time.
    metadata : ModelMetadata
        Diagnostic container (subclasses int with n_core = m).

    References
    ----------
    Nie, Wang, Huang, Li. "Fast Clustering With Anchor Guidance."
    IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 2024.
    """
    t0 = time.perf_counter()
    X_in = np.asarray(X)
    if X_in.ndim != 2:
        raise ValueError(f"Input X must be a 2D matrix, got shape {X_in.shape}")
    N, D = X_in.shape
    work_dtype = np.float32 if (N >= 50000 or X_in.dtype == np.float32) else np.float64
    X_arr = np.asarray(X_in, dtype=work_dtype)

    if N < k:
        raise ValueError(f"Number of samples N={N} cannot be smaller than number of clusters k={k}")
    if k < 2:
        raise ValueError(f"Number of clusters k must be >= 2, got {k}")

    m = min(n_anchors, N)
    if m < k:
        m = k

    s = kwargs.get("s", 5)
    n_init = kwargs.get("n_init", 10)

    if m >= N:
        anchors = np.copy(X_arr)
    else:
        if _SKLEARN_AVAILABLE:
            try:
                anchors, _ = _sk_kmeans_plusplus(X_arr, n_clusters=m, random_state=seed)
            except Exception:
                anchors, _ = _kmeans_plusplus_fallback(X_arr, n_clusters=m, random_state=seed)
        else:
            anchors, _ = _kmeans_plusplus_fallback(X_arr, n_clusters=m, random_state=seed)

    Z = construct_anchor_bipartite_graph(X_arr, anchors, s=s)

    d_c = np.sum(Z, axis=0, dtype=np.float64)
    d_c_inv_sqrt = 1.0 / np.sqrt(np.fmax(d_c, 1e-12))

    ZT_Z = np.asarray(Z.T @ Z, dtype=np.float64)
    M = (d_c_inv_sqrt[:, None] * ZT_Z) * d_c_inv_sqrt[None, :]
    M = 0.5 * (M + M.T)

    evals, evecs = sla.eigh(M)

    top_indices = np.argsort(evals)[::-1][:k]
    evals_top = np.fmax(evals[top_indices], 1e-12)
    U_m = evecs[:, top_indices]

    proj = (d_c_inv_sqrt[:, None] * U_m) / np.sqrt(evals_top)[None, :]
    F = Z @ proj.astype(Z.dtype)

    F_norm = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    labels = _kmeans_cluster(F_norm, k=k, random_state=seed, n_init=n_init)

    runtime_seconds = time.perf_counter() - t0
    metadata = ModelMetadata(
        m,
        method="FCAG",
        n_samples=N,
        n_features=D,
        n_clusters=k,
        n_anchors=m,
        n_core=m,
        embedding=F_norm,
        bipartite_B=Z,
        centroids=anchors,
    )
    return labels, runtime_seconds, metadata


def run_fastmvc(
    X: np.ndarray,
    k: int,
    n_anchors: int = 100,
    seed: int = 42,
    **kwargs,
) -> Tuple[np.ndarray, float, ModelMetadata]:
    """
    Execute Fast Multi-view Clustering Surrogate (FastMVC-Surrogate).

    NOTE: This is an internal random-subspace bipartite anchor-graph proxy
    inspired by FastMICE (Huang et al., IEEE TKDE 2023), but it is NOT an
    identical implementation of their official algorithmic pipeline.
    Benchmark tables and documentation should refer to it as 'FastMVC-Surrogate'.

    Pipeline:
    1. Select m anchor points via k-means++ across the global sample space.
    2. Treat diverse subspace partitions as 'views' (leveraging random subspace generation).
    3. Construct view-specific sample-to-anchor bipartite graphs Z^(v).
    4. Fuse bipartite graphs across views into unified bipartite matrix Z_fused.
    5. Solve generalized eigenvalue problem on m x m matrix
       M = D_c^{-1/2} Z_fused^T Z_fused D_c^{-1/2}.
       Project eigenvectors to samples via F = Z_fused D_c^{-1/2} U_m Lambda^{-1/2} in O(N).
    6. Discretize row-normalized eigenvectors for final cluster assignment.

    Parameters
    ----------
    X : np.ndarray of shape (N, D)
        Input feature matrix.
    k : int
        Number of clusters (k >= 2).
    n_anchors : int, default=100
        Number of anchor points to select. Clamped to [k, N].
    seed : int, default=42
        Random seed for reproducibility.
    **kwargs : dict
        Optional hyperparameters:
        - n_views : int, number of diverse subspace views (default: 15)
        - subspace_rate : float, fraction of features per subspace view (default: 0.5)
        - s : int, number of nearest anchors per sample (default: 5)
        - n_init : int, number of k-means initializations for discretization (default: 10)

    Returns
    -------
    labels : np.ndarray of shape (N,)
        Cluster assignments (int64, values in 0 to k-1).
    runtime_seconds : float
        Elapsed execution time.
    metadata : ModelMetadata
        Diagnostic container (subclasses int with n_core = m).

    References
    ----------
    Huang, Wang, Lai. "Fast Multi-view Clustering via Ensembles: Towards
    Scalability, Superiority, and Simplicity." IEEE TKDE, 2023.
    """
    t0 = time.perf_counter()
    X_in = np.asarray(X)
    if X_in.ndim != 2:
        raise ValueError(f"Input X must be a 2D matrix, got shape {X_in.shape}")
    N, D = X_in.shape
    work_dtype = np.float32 if (N >= 50000 or X_in.dtype == np.float32) else np.float64
    X_arr = np.asarray(X_in, dtype=work_dtype)

    if N < k:
        raise ValueError(f"Number of samples N={N} cannot be smaller than number of clusters k={k}")
    if k < 2:
        raise ValueError(f"Number of clusters k must be >= 2, got {k}")

    m = min(n_anchors, N)
    if m < k:
        m = k

    n_views = kwargs.get("n_views", 15)
    subspace_rate = kwargs.get("subspace_rate", 0.5)
    s = kwargs.get("s", 5)
    n_init = kwargs.get("n_init", 10)

    rng = np.random.default_rng(seed)

    if m >= N:
        anchor_indices = np.arange(N)
    else:
        if _SKLEARN_AVAILABLE:
            try:
                _, anchor_indices = _sk_kmeans_plusplus(X_arr, n_clusters=m, random_state=seed)
            except Exception:
                _, anchor_indices = _kmeans_plusplus_fallback(X_arr, n_clusters=m, random_state=seed)
        else:
            _, anchor_indices = _kmeans_plusplus_fallback(X_arr, n_clusters=m, random_state=seed)

    sub_d = max(2, int(D * subspace_rate))
    sub_d = min(sub_d, D)

    Z_fused = np.zeros((N, m), dtype=work_dtype)

    for _ in range(n_views):
        if sub_d < D:
            feat_idx = rng.choice(D, size=sub_d, replace=False)
            X_v = X_arr[:, feat_idx]
        else:
            X_v = X_arr

        anchors_v = X_v[anchor_indices]
        Z_v = construct_anchor_bipartite_graph(X_v, anchors_v, s=s)
        Z_fused += Z_v.astype(work_dtype, copy=False)

    Z_fused /= float(max(1, n_views))

    d_c = np.sum(Z_fused, axis=0, dtype=np.float64)
    d_c_inv_sqrt = 1.0 / np.sqrt(np.fmax(d_c, 1e-12))

    ZT_Z = np.asarray(Z_fused.T @ Z_fused, dtype=np.float64)
    M = (d_c_inv_sqrt[:, None] * ZT_Z) * d_c_inv_sqrt[None, :]
    M = 0.5 * (M + M.T)

    evals, evecs = sla.eigh(M)

    top_indices = np.argsort(evals)[::-1][:k]
    evals_top = np.fmax(evals[top_indices], 1e-12)
    U_m = evecs[:, top_indices]

    proj = (d_c_inv_sqrt[:, None] * U_m) / np.sqrt(evals_top)[None, :]
    F = Z_fused @ proj.astype(Z_fused.dtype)

    F_norm = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    labels = _kmeans_cluster(F_norm, k=k, random_state=seed, n_init=n_init)

    runtime_seconds = time.perf_counter() - t0
    metadata = ModelMetadata(
        m,
        method="FastMVC-Surrogate",
        is_surrogate=True,
        n_samples=N,
        n_features=D,
        n_clusters=k,
        n_anchors=m,
        n_views=n_views,
        n_core=m,
        embedding=F_norm,
        bipartite_B=Z_fused,
        centroids=X_arr[anchor_indices],
    )
    return labels, runtime_seconds, metadata
