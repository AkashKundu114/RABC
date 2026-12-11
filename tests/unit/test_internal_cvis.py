"""
Unit tests for algorithm-matched internal Cluster Validity Indices (CVIs)
and strictly label-free non-degeneracy diagnostics (src/icc/evaluation/metrics.py).
"""

import numpy as np
import pytest
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from icc.evaluation.metrics import (
    affinity_graph_cvis,
    bipartite_graph_cvis,
    calinski_harabasz_score_safe,
    compute_non_degeneracy_screen,
    cophenetic_correlation_safe,
    davies_bouldin_score_safe,
    dbcv_score,
    evaluate_internal_cvis,
    fuzzy_cvi_scores,
    inertia_ratio_score,
    knn_graph_cvis,
    silhouette_score_safe,
    simplified_silhouette_score,
)


def _make_blobs(n_per_cluster=40, k=3, d=10, sep=6.0, seed=42):
    rng = np.random.default_rng(seed)
    parts = []
    labels = []
    for c in range(k):
        center = np.zeros(d)
        center[c % d] = c * sep
        parts.append(center + rng.normal(scale=0.5, size=(n_per_cluster, d)))
        labels.append(np.full(n_per_cluster, c, dtype=np.int64))
    return np.vstack(parts), np.concatenate(labels)


def test_ch_and_db_exact_parity_with_sklearn_and_chunking():
    X, y = _make_blobs(n_per_cluster=35, k=4, d=12, seed=7)

    ch_sk = calinski_harabasz_score(X, y)
    db_sk = davies_bouldin_score(X, y)

    ch_ours = calinski_harabasz_score_safe(X, y, chunk_size=13)
    db_ours = davies_bouldin_score_safe(X, y, chunk_size=13)

    assert ch_ours == pytest.approx(ch_sk, rel=1e-9)
    assert db_ours == pytest.approx(db_sk, rel=1e-9)

    # Also test float32 input
    ch_f32 = calinski_harabasz_score_safe(X.astype(np.float32), y, chunk_size=17)
    db_f32 = davies_bouldin_score_safe(X.astype(np.float32), y, chunk_size=17)
    assert ch_f32 == pytest.approx(ch_sk, rel=1e-4)
    assert db_f32 == pytest.approx(db_sk, rel=1e-4)


def test_silhouette_and_simplified_silhouette():
    X, y = _make_blobs(n_per_cluster=30, k=3, d=6, sep=8.0, seed=11)
    sil = silhouette_score_safe(X, y, metric="euclidean")
    assert sil == pytest.approx(silhouette_score(X, y), rel=1e-9)
    assert sil > 0.7

    ssil = simplified_silhouette_score(X, y, metric="euclidean", chunk_size=19)
    assert ssil > 0.75

    # Cosine geometry including zero-norm rows must stay finite
    X_cos = np.vstack([X, np.zeros((3, 6))])
    y_cos = np.concatenate([y, np.array([0, 1, 2])])
    sil_cos = silhouette_score_safe(X_cos, y_cos, metric="cosine")
    ssil_cos = simplified_silhouette_score(X_cos, y_cos, metric="cosine")
    assert np.isfinite(sil_cos)
    assert np.isfinite(ssil_cos)


def test_bipartite_graph_cvi_exact_identity_without_nxn():
    rng = np.random.default_rng(123)
    N, L, K = 80, 12, 3
    B_raw = rng.uniform(0.0, 1.0, size=(N, L))
    # Inject block structure so clusters have positive modularity
    labels = np.repeat(np.arange(K), [25, 25, 30])
    for c in range(K):
        B_raw[labels == c, c * 4 : (c + 1) * 4] += 5.0
    B = B_raw / B_raw.sum(axis=1, keepdims=True)

    cvis_fast = bipartite_graph_cvis(B, labels, chunk_size=17)
    W_exact = B @ B.T
    cvis_exact = affinity_graph_cvis(W_exact, labels, zero_diagonal=False)

    for key in ("ncut", "modularity", "conductance_mean", "conductance_max"):
        assert cvis_fast[key] == pytest.approx(cvis_exact[key], abs=1e-12)
    assert cvis_fast["modularity"] > 0.1
    assert 0.0 <= cvis_fast["conductance_mean"] <= cvis_fast["conductance_max"] <= 1.0


def test_fuzzy_cvis_and_centroid_floor():
    X, y = _make_blobs(n_per_cluster=25, k=3, d=5, sep=6.0, seed=5)
    K = 3
    centroids = np.array([X[y == c].mean(axis=0) for c in range(K)])
    d2 = np.fmax(cdist(X, centroids, metric="sqeuclidean"), 1e-12)
    inv = 1.0 / d2
    U = inv / inv.sum(axis=1, keepdims=True)

    scores = fuzzy_cvi_scores(X, U, centroids=centroids, m=2.0, chunk_size=11)
    assert 1.0 / K <= scores["fpc"] <= 1.0
    assert 0.0 <= scores["fpc_norm"] <= 1.0
    assert 0.0 <= scores["partition_entropy"] <= np.log(K) + 1e-12
    assert 0.0 <= scores["partition_entropy_norm"] <= 1.0
    assert scores["fpc"] > 0.8
    assert scores["xie_beni"] > 0.0 and scores["xie_beni"] < 0.2

    # Coincident centroids must floor separation at 1e-12 without ZeroDivisionError
    dup_centers = np.vstack([centroids[0], centroids[0], centroids[0]])
    scores_floor = fuzzy_cvi_scores(X, U, centroids=dup_centers, m=2.0)
    assert np.isfinite(scores_floor["xie_beni"])


def test_hierarchical_inertia_and_cophenetic_guards():
    X, y = _make_blobs(n_per_cluster=20, k=3, d=4, sep=5.0, seed=9)
    ir = inertia_ratio_score(X, y)
    assert 0.0 < ir < 0.25

    Z = sch.linkage(X, method="ward")
    labels = sch.fcluster(Z, t=3, criterion="maxclust") - 1
    coph = cophenetic_correlation_safe(X, labels, linkage_Z=Z, max_n=3000)
    expected_coph, _ = sch.cophenet(Z, pdist(X, metric="euclidean"))
    assert coph == pytest.approx(expected_coph, rel=1e-12)

    # Guard N > 3000 returns NaN
    coph_large = cophenetic_correlation_safe(X, labels, linkage_Z=Z, max_n=50)
    assert np.isnan(coph_large)

    # Consensus 1 - S cophenetic correlation
    S = np.where(labels[:, None] == labels[None, :], 0.9, 0.1)
    np.fill_diagonal(S, 1.0)
    dist_cond = (1.0 - S)[np.triu_indices(len(labels), k=1)]
    Z_cons = sch.linkage(dist_cond, method="average")
    coph_cons = cophenetic_correlation_safe(X, labels, linkage_Z=Z_cons, affinity_graph=S, max_n=3000)
    assert np.isfinite(coph_cons) and coph_cons > 0.8


def test_knn_graph_and_dbcv_including_high_d_and_subsample_guards():
    # High-D test (D=2000) to verify log-space DBCV does not overflow/underflow
    # Note: in D=2000 with sigma=0.5, intra-cluster distances are ~sqrt(1000)=31.6,
    # so sep=60.0 provides genuine geometric separation above concentration floor.
    X_hd, y_hd = _make_blobs(n_per_cluster=20, k=3, d=2000, sep=60.0, seed=19)
    dbcv_hd = dbcv_score(X_hd, y_hd, max_n=2000, seed=42)
    assert np.isfinite(dbcv_hd)
    assert dbcv_hd > 0.2

    # Subsample guard for N > 5000 (kNN + silhouette) and N > 2000 (DBCV)
    X_big, y_big = _make_blobs(n_per_cluster=2000, k=3, d=6, sep=6.0, seed=23)
    assert X_big.shape[0] == 6000
    sil_big = silhouette_score_safe(X_big, y_big, max_n=5000, seed=42)
    knn_big = knn_graph_cvis(X_big, y_big, k_nn=15, max_n=5000, seed=42)
    dbcv_big = dbcv_score(X_big, y_big, max_n=2000, seed=42)

    assert np.isfinite(sil_big) and sil_big > 0.7
    assert np.isfinite(knn_big["knn_modularity"]) and knn_big["knn_modularity"] > 0.4
    assert 0.0 <= knn_big["knn_conductance_mean"] <= knn_big["knn_conductance_max"] <= 1.0
    assert np.isfinite(dbcv_big) and dbcv_big > 0.3


def test_non_degeneracy_screen_and_single_cluster_guards():
    X, _ = _make_blobs(n_per_cluster=20, k=3, d=5, seed=3)
    y_collapsed = np.zeros(len(X), dtype=np.int64)

    screen = compute_non_degeneracy_screen(y_collapsed, k_target=3)
    assert screen["k_effective"] == 1
    assert screen["min_cluster_fraction"] == pytest.approx(1.0)
    assert screen["cluster_balance_entropy"] == pytest.approx(0.0)
    assert screen["is_degenerate"] is True

    # Multi-cluster CVIs must return NaN cleanly without crashing
    cvis = evaluate_internal_cvis(X, y_collapsed, method_name="icc_v2", k_target=3)
    assert cvis["is_degenerate"] is True
    assert np.isnan(cvis["silhouette"])
    assert np.isnan(cvis["simplified_silhouette"])
    assert np.isnan(cvis["calinski_harabasz"])
    assert np.isnan(cvis["davies_bouldin"])
    assert np.isnan(cvis["knn_ncut"])
    assert np.isnan(cvis["dbcv"])

    # Imbalanced collapse (< 5% cluster)
    y_imb = np.array([0] * 58 + [1] * 1 + [2] * 1)
    screen_imb = compute_non_degeneracy_screen(y_imb, k_target=3)
    assert screen_imb["k_effective"] == 3
    assert screen_imb["min_cluster_fraction"] == pytest.approx(1.0 / 60.0)
    assert screen_imb["is_degenerate"] is True


def test_evaluate_internal_cvis_across_algorithm_families():
    X, y = _make_blobs(n_per_cluster=25, k=3, d=20, sep=6.0, seed=31)
    N, D = X.shape

    # 1. Sparse K-Means (weighted features)
    w = np.zeros(D)
    w[:3] = 1.0 / np.sqrt(3.0)
    res_skm = evaluate_internal_cvis(X, y, "sparse_kmeans", model_meta={"feature_weights": w, "n_clusters": 3})
    assert res_skm["active_silhouette"] > res_skm["silhouette"]
    assert np.isfinite(res_skm["active_calinski_harabasz"])
    assert np.isfinite(res_skm["active_davies_bouldin"])

    # 2. ICC-v2 (both embedding + selected_features + bipartite_B)
    B = np.zeros((N, 6))
    for c in range(3):
        B[y == c, c * 2 : (c + 1) * 2] = 0.5
    U_emb = B[:, :3] + np.random.default_rng(1).normal(scale=0.01, size=(N, 3))
    res_icc = evaluate_internal_cvis(
        X,
        y,
        "icc_v2",
        model_meta={
            "embedding": U_emb,
            "bipartite_B": B,
            "selected_features": np.array([0, 1, 2]),
            "n_clusters": 3,
        },
    )
    for key in (
        "silhouette",
        "simplified_silhouette",
        "calinski_harabasz",
        "davies_bouldin",
        "active_silhouette",
        "active_calinski_harabasz",
        "active_davies_bouldin",
        "subspace_silhouette",
        "native_ncut",
        "native_modularity",
        "native_conductance_mean",
        "native_conductance_max",
        "knn_ncut",
        "knn_modularity",
        "dbcv",
        "inertia_ratio",
    ):
        assert key in res_icc and np.isfinite(res_icc[key]), f"Missing or non-finite {key}"

    # 3. DEC (latent Z, membership_proba, reconstruction_mse)
    probs = np.where(y[:, None] == np.arange(3)[None, :], 0.9, 0.05)
    res_dec = evaluate_internal_cvis(
        X,
        y,
        "dec",
        model_meta={
            "embedding": U_emb,
            "membership_proba": probs,
            "reconstruction_mse": 0.042,
            "n_clusters": 3,
        },
    )
    assert np.isfinite(res_dec["active_silhouette"])
    assert np.isfinite(res_dec["partition_entropy"])
    assert res_dec["reconstruction_mse"] == pytest.approx(0.042)
