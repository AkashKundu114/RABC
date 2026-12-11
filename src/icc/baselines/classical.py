"""
Classical single-model clustering baselines.

Refactored from experiments/exp3_real_world_benchmarks/src/benchmark_models.py.
Provides wrappers for K-Means, Ward, Spectral Clustering, and Fuzzy C-Means (FCM).
"""

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import scipy.cluster.hierarchy as sch

from icc.core import (
    _SKLEARN_AVAILABLE,
    _fcm_fit,
    _kmeans_numpy,
    _spectral_scipy,
    run_clusterer,
)

if _SKLEARN_AVAILABLE:
    from sklearn.cluster import KMeans as _SkKMeans
    from sklearn.cluster import SpectralClustering as _SkSpectral
    from sklearn.manifold import spectral_embedding as _sk_spectral_embedding
else:
    _SkKMeans = None
    _SkSpectral = None
    _sk_spectral_embedding = None


class ModelMetadata(int):
    """
    Hybrid return container that behaves as an integer (for legacy scripts expecting `lc = N`)
    while also supporting full dictionary indexing (for scripts accessing `metadata["method"]`).
    """

    _data: Dict[str, Any]

    def __new__(cls, val: int, **kwargs):
        obj = super().__new__(cls, int(val))
        obj._data = kwargs
        obj._data["n_core"] = int(val)
        return obj

    def __getitem__(self, item: str) -> Any:
        return self._data[item]

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def items(self):
        return self._data.items()

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __repr__(self) -> str:
        return f"{int(self)} ({self._data})"


def run_kmeans(X: np.ndarray, k: int, seed: int = 42) -> Tuple[np.ndarray, float, ModelMetadata]:
    """
    Execute K-Means clustering with k-means++ initialization and 10 restarts.

    Parameters
    ----------
    X : np.ndarray of shape (N, D)
        Input feature matrix.
    k : int
        Number of clusters.
    seed : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    labels : np.ndarray of shape (N,)
        Cluster assignments.
    runtime_seconds : float
        Elapsed execution time.
    metadata : ModelMetadata
        Diagnostic properties with integer evaluation (n_core = N).
    """
    t0 = time.perf_counter()
    centroids: Optional[np.ndarray] = None
    if _SKLEARN_AVAILABLE and _SkKMeans is not None:
        try:
            km = _SkKMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed)
            labels = km.fit_predict(X)
            centroids = km.cluster_centers_
        except Exception:
            labels = _kmeans_numpy(X, k, seed=seed)
    else:
        labels = _kmeans_numpy(X, k, seed=seed)

    if centroids is None:
        X_arr = np.asarray(X)
        centroids = np.array(
            [X_arr[labels == c].mean(axis=0) if np.any(labels == c) else np.zeros(X_arr.shape[1]) for c in range(k)]
        )

    runtime = time.perf_counter() - t0
    metadata = ModelMetadata(
        X.shape[0],
        method="kmeans",
        n_samples=X.shape[0],
        n_features=X.shape[1],
        n_clusters=k,
        centroids=centroids,
    )
    return labels, runtime, metadata


def run_ward(X: np.ndarray, k: int, seed: int = 42) -> Tuple[np.ndarray, float, ModelMetadata]:
    """
    Execute Ward hierarchical agglomerative clustering.

    Parameters
    ----------
    X : np.ndarray of shape (N, D)
    k : int
    seed : int, default=42

    Returns
    -------
    labels : np.ndarray of shape (N,)
    runtime_seconds : float
    metadata : ModelMetadata
    """
    t0 = time.perf_counter()
    N = X.shape[0]
    linkage_Z: Optional[np.ndarray] = None
    if N <= 3000:
        rng = np.random.default_rng(seed)
        jitter = rng.normal(scale=1e-4, size=X.shape)
        linkage_Z = sch.linkage(np.asarray(X, dtype=np.float64) + jitter, method="ward")
        labels = sch.fcluster(linkage_Z, t=k, criterion="maxclust") - 1
    else:
        labels = run_clusterer("ward", X, k, seed=seed)

    runtime = time.perf_counter() - t0
    metadata = ModelMetadata(
        N,
        method="ward",
        n_samples=N,
        n_features=X.shape[1],
        n_clusters=k,
        linkage_Z=linkage_Z,
    )
    return labels, runtime, metadata


def run_spectral(X: np.ndarray, k: int, seed: int = 42) -> Tuple[np.ndarray, float, ModelMetadata]:
    """
    Execute Spectral Clustering with nearest-neighbors affinity graph.

    Parameters
    ----------
    X : np.ndarray of shape (N, D)
    k : int
    seed : int, default=42

    Returns
    -------
    labels : np.ndarray of shape (N,)
    runtime_seconds : float
    metadata : ModelMetadata
    """
    t0 = time.perf_counter()
    N, D = X.shape
    embedding: Optional[np.ndarray] = None
    affinity_graph: Optional[np.ndarray] = None

    if _SKLEARN_AVAILABLE and _SkSpectral is not None:
        try:
            n_nbrs = min(10, max(1, N - 1))
            sc = _SkSpectral(
                n_clusters=k,
                affinity="nearest_neighbors",
                n_neighbors=n_nbrs,
                random_state=seed,
                assign_labels="kmeans",
            )
            labels = sc.fit_predict(X)
            W = getattr(sc, "affinity_matrix_", None)
            if W is not None:
                if _sk_spectral_embedding is not None:
                    try:
                        emb = _sk_spectral_embedding(
                            W,
                            n_components=k,
                            eigen_solver="arpack",
                            random_state=seed,
                            drop_first=False,
                        )
                        emb_norm = np.linalg.norm(emb, axis=1, keepdims=True)
                        emb_norm[emb_norm < 1e-12] = 1.0
                        embedding = emb / emb_norm
                    except Exception:
                        embedding = None
                if N <= 3000:
                    affinity_graph = (
                        W.toarray().astype(np.float32) if hasattr(W, "toarray") else np.asarray(W, dtype=np.float32)
                    )
        except Exception:
            labels = _spectral_scipy(X, k, seed=seed)
    else:
        labels = _spectral_scipy(X, k, seed=seed)

    runtime = time.perf_counter() - t0
    metadata = ModelMetadata(
        N,
        method="spectral",
        n_samples=N,
        n_features=D,
        n_clusters=k,
        embedding=embedding,
        affinity_graph=affinity_graph,
    )
    return labels, runtime, metadata


def run_fcm(X: np.ndarray, k: int, seed: int = 42) -> Tuple[np.ndarray, float, ModelMetadata]:
    """
    Execute Fuzzy C-Means (FCM) clustering.

    Parameters
    ----------
    X : np.ndarray of shape (N, D)
    k : int
    seed : int, default=42

    Returns
    -------
    labels : np.ndarray of shape (N,)
    runtime_seconds : float
    metadata : ModelMetadata
    """
    t0 = time.perf_counter()
    labels, membership_proba, centroids = _fcm_fit(X, k, seed=seed)
    runtime = time.perf_counter() - t0
    metadata = ModelMetadata(
        X.shape[0],
        method="fcm",
        n_samples=X.shape[0],
        n_features=X.shape[1],
        n_clusters=k,
        membership_proba=membership_proba,
        centroids=centroids,
        fuzziness=2.0,
    )
    return labels, runtime, metadata


run_single_kmeans = run_kmeans
run_single_ward = run_ward
run_single_spectral = run_spectral
run_single_fcm = run_fcm
