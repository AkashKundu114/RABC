"""
Comprehensive clustering evaluation module for Invariant Core Consensus (ICC).

Provides dual-backend implementations (scikit-learn preferred, pure NumPy/SciPy fallback)
for external cluster validation metrics:
- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- Adjusted Mutual Information (AMI)
- V-Measure (harmonic mean of homogeneity and completeness)
- Fowlkes-Mallows Index (FM Index)
- Composite evaluators with bootstrap confidence intervals
"""

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
from scipy import sparse as _sp_sparse
from scipy.cluster import hierarchy as _sch
from scipy.sparse.csgraph import minimum_spanning_tree as _mst
from scipy.spatial.distance import cdist as _cdist
from scipy.spatial.distance import pdist as _pdist

try:
    import sklearn.metrics as _skm

    _sk_ari = _skm.adjusted_rand_score
    _sk_nmi = _skm.normalized_mutual_info_score
    _sk_ami = _skm.adjusted_mutual_info_score
    _sk_v_measure = _skm.v_measure_score
    _sk_fm = _skm.fowlkes_mallows_score
    _test = _sk_ari([0, 1], [0, 1])
    _SKLEARN_AVAILABLE = True
except (ImportError, Exception):
    _sk_ari = None
    _sk_nmi = None
    _sk_ami = None
    _sk_v_measure = None
    _sk_fm = None
    _SKLEARN_AVAILABLE = False

try:
    from scipy.stats import hypergeom as _sp_hypergeom

    _SCIPY_HYPERGEOM_AVAILABLE = True
except (ImportError, Exception):
    _SCIPY_HYPERGEOM_AVAILABLE = False


def adjusted_rand_score(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Computes Adjusted Rand Index (ARI) between ground-truth and predicted labels.

    Mathematical Definition:
        Let U = {u_1, ..., u_R} and V = {v_1, ..., v_C} be two clusterings of N points.
        Let n_{ij} = |u_i ∩ v_j|, a_i = ∑_j n_{ij}, b_j = ∑_i n_{ij}.

        ARI = [ ∑_{ij} C(n_{ij}, 2) - E[Index] ] / [ 1/2 (∑_i C(a_i, 2) + ∑_j C(b_j, 2)) - E[Index] ]
        where E[Index] = [ ∑_i C(a_i, 2) ∑_j C(b_j, 2) ] / C(N, 2)
        and C(n, 2) = n(n - 1) / 2.

    Range:
        [-0.5, 1.0]. 1.0 represents identical clusterings up to permutation;
        0.0 corresponds to chance assignment according to the generalized hypergeometric model.
    """
    if _SKLEARN_AVAILABLE and _sk_ari is not None:
        return float(_sk_ari(labels_true, labels_pred))

    labels_true = np.asarray(labels_true)
    labels_pred = np.asarray(labels_pred)
    n = len(labels_true)
    if n <= 1:
        return 1.0

    classes, class_idx = np.unique(labels_true, return_inverse=True)
    clusters, cluster_idx = np.unique(labels_pred, return_inverse=True)
    contingency = np.zeros((len(classes), len(clusters)), dtype=np.int64)
    np.add.at(contingency, (class_idx, cluster_idx), 1)

    sum_comb_c = np.sum(contingency * (contingency - 1) // 2)
    a = contingency.sum(axis=1)
    b = contingency.sum(axis=0)
    sum_comb_a = np.sum(a * (a - 1) // 2)
    sum_comb_b = np.sum(b * (b - 1) // 2)
    total_comb = n * (n - 1) // 2

    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_idx = (sum_comb_a + sum_comb_b) / 2.0
    denom = max_idx - expected
    return 1.0 if denom == 0 else float((sum_comb_c - expected) / denom)


def normalized_mutual_info_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Computes Normalized Mutual Information (NMI) using arithmetic mean normalization.

    Mathematical Definition:
        Let H(U) = - ∑_i P(u_i) log P(u_i) and H(V) = - ∑_j P(v_j) log P(v_j).
        Let I(U; V) = ∑_{ij} P(u_i, v_j) log [ P(u_i, v_j) / (P(u_i) P(v_j)) ].

        NMI(U, V) = 2 * I(U; V) / [ H(U) + H(V) ]

    Range:
        [0.0, 1.0]. 1.0 denotes perfect information concordance; 0.0 indicates statistical independence.
    """
    if _SKLEARN_AVAILABLE and _sk_nmi is not None:
        return float(_sk_nmi(y_true, y_pred))

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n <= 1:
        return 1.0

    classes, c_idx = np.unique(y_true, return_inverse=True)
    clusters, cl_idx = np.unique(y_pred, return_inverse=True)
    contingency = np.zeros((len(classes), len(clusters)), dtype=np.float64)
    np.add.at(contingency, (c_idx, cl_idx), 1.0)

    p_ij = contingency / n
    p_i = p_ij.sum(axis=1)
    p_j = p_ij.sum(axis=0)

    h_u = -np.sum(p_i * np.log(p_i + 1e-12))
    h_v = -np.sum(p_j * np.log(p_j + 1e-12))

    denom = np.outer(p_i, p_j)
    mask = p_ij > 0
    mi = np.sum(p_ij[mask] * np.log(p_ij[mask] / (denom[mask] + 1e-12)))

    if h_u + h_v == 0:
        return 1.0
    val = float(2.0 * mi / (h_u + h_v))
    if abs(val) < 1e-10:
        return 0.0
    return float(np.clip(val, 0.0, 1.0))


def adjusted_mutual_info_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Computes Adjusted Mutual Information (AMI) under the generalized hypergeometric model.

    Mathematical Definition:
        AMI(U, V) = [ I(U; V) - E[I(U; V)] ] / [ (H(U) + H(V)) / 2 - E[I(U; V)] ]

        where E[I(U; V)] is the expected mutual information between two random clusterings
        with fixed marginal cluster sizes (Vinh et al., 2010):
        E[I] = ∑_{i=1}^R ∑_{j=1}^C ∑_{n_{ij}} (n_{ij}/N) log( (N n_{ij}) / (a_i b_j) ) P(n_{ij})
        with P(n_{ij}) being Hypergeometric(N, a_i, b_j).

    Range:
        [-0.5, 1.0]. 1.0 indicates perfect agreement; 0.0 corresponds to expected chance overlap.
    """
    if _SKLEARN_AVAILABLE and _sk_ami is not None:
        return float(_sk_ami(y_true, y_pred))

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n <= 1:
        return 1.0

    classes, c_idx = np.unique(y_true, return_inverse=True)
    clusters, cl_idx = np.unique(y_pred, return_inverse=True)
    R, C = len(classes), len(clusters)
    contingency = np.zeros((R, C), dtype=np.int64)
    np.add.at(contingency, (c_idx, cl_idx), 1)

    a = contingency.sum(axis=1)
    b = contingency.sum(axis=0)

    p_ij = contingency.astype(np.float64) / n
    p_i = a.astype(np.float64) / n
    p_j = b.astype(np.float64) / n

    h_u = -np.sum(p_i * np.log(p_i + 1e-12))
    h_v = -np.sum(p_j * np.log(p_j + 1e-12))

    denom = np.outer(p_i, p_j)
    mask = p_ij > 0
    mi = np.sum(p_ij[mask] * np.log(p_ij[mask] / (denom[mask] + 1e-12)))

    emi = 0.0
    if _SCIPY_HYPERGEOM_AVAILABLE:
        for i in range(R):
            for j in range(C):
                ai, bj = int(a[i]), int(b[j])
                nij_min = max(1, ai + bj - n)
                nij_max = min(ai, bj)
                for nij in range(nij_min, nij_max + 1):
                    p = _sp_hypergeom.pmf(nij, n, ai, bj)
                    if p > 0:
                        emi += (nij / n) * np.log((n * nij) / (ai * bj)) * p
    else:
        emi = max(0.0, float((R - 1) * (C - 1)) / (2.0 * n))

    mean_h = (h_u + h_v) / 2.0
    denom_adj = mean_h - emi
    if denom_adj <= 0:
        return 1.0
    val = float((mi - emi) / denom_adj)
    if abs(val) < 1e-10:
        return 0.0
    return val


def v_measure_score(y_true: np.ndarray, y_pred: np.ndarray, beta: float = 1.0) -> float:
    """
    Computes V-Measure score (Rosenberg & Hirschberg, 2007).
    Harmonic mean of homogeneity (h) and completeness (c) weighted by beta.

    Mathematical Definition:
        h = 1 - H(C | K) / H(C) = I(C; K) / H(C)
        c = 1 - H(K | C) / H(K) = I(C; K) / H(K)

        V_beta = (1 + beta) * h * c / (beta * h + c)

    Range:
        [0.0, 1.0]. 1.0 represents clusters that are both fully homogeneous and complete.
    """
    if _SKLEARN_AVAILABLE and _sk_v_measure is not None:
        return float(_sk_v_measure(y_true, y_pred, beta=beta))

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n <= 1:
        return 1.0

    classes, c_idx = np.unique(y_true, return_inverse=True)
    clusters, cl_idx = np.unique(y_pred, return_inverse=True)
    contingency = np.zeros((len(classes), len(clusters)), dtype=np.float64)
    np.add.at(contingency, (c_idx, cl_idx), 1.0)

    p_ij = contingency / n
    p_i = p_ij.sum(axis=1)
    p_j = p_ij.sum(axis=0)

    h_u = -np.sum(p_i * np.log(p_i + 1e-12))
    h_v = -np.sum(p_j * np.log(p_j + 1e-12))

    denom = np.outer(p_i, p_j)
    mask = p_ij > 0
    mi = np.sum(p_ij[mask] * np.log(p_ij[mask] / (denom[mask] + 1e-12)))

    homogeneity = (mi / h_u) if h_u > 0 else 1.0
    completeness = (mi / h_v) if h_v > 0 else 1.0

    if homogeneity + completeness == 0.0:
        return 0.0
    val = float((1.0 + beta) * homogeneity * completeness / (beta * homogeneity + completeness))
    if abs(val) < 1e-10:
        return 0.0
    return float(np.clip(val, 0.0, 1.0))


def fowlkes_mallows_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Computes Fowlkes-Mallows Index (FM Index; Fowlkes & Mallows, 1983).
    Geometric mean of pairwise precision and recall between two clusterings.

    Mathematical Definition:
        FM = TP / sqrt( (TP + FP) * (TP + FN) )
           = ∑_{ij} C(n_{ij}, 2) / sqrt( [∑_i C(a_i, 2)] * [∑_j C(b_j, 2)] )

    Range:
        [0.0, 1.0]. 1.0 indicates identical clusterings; 0.0 indicates no pairwise overlap.
    """
    if _SKLEARN_AVAILABLE and _sk_fm is not None:
        return float(_sk_fm(y_true, y_pred))

    labels_true = np.asarray(y_true)
    labels_pred = np.asarray(y_pred)
    n = len(labels_true)
    if n <= 1:
        return 1.0

    classes, class_idx = np.unique(labels_true, return_inverse=True)
    clusters, cluster_idx = np.unique(labels_pred, return_inverse=True)
    contingency = np.zeros((len(classes), len(clusters)), dtype=np.int64)
    np.add.at(contingency, (class_idx, cluster_idx), 1)

    sum_comb_c = np.sum(contingency * (contingency - 1) // 2)
    a = contingency.sum(axis=1)
    b = contingency.sum(axis=0)
    sum_comb_a = np.sum(a * (a - 1) // 2)
    sum_comb_b = np.sum(b * (b - 1) // 2)

    if sum_comb_a == 0 or sum_comb_b == 0:
        return 0.0

    return float(sum_comb_c / np.sqrt(float(sum_comb_a) * float(sum_comb_b)))


def evaluate_all(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes all 5 standard external clustering metrics in a single pass.

    Returns:
        dict: Keys {"ari", "nmi", "ami", "v_measure", "fm_index"}.
    """
    return {
        "ari": adjusted_rand_score(y_true, y_pred),
        "nmi": normalized_mutual_info_score(y_true, y_pred),
        "ami": adjusted_mutual_info_score(y_true, y_pred),
        "v_measure": v_measure_score(y_true, y_pred),
        "fm_index": fowlkes_mallows_score(y_true, y_pred),
    }


def evaluate_all_with_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    random_seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Computes all clustering metrics with empirical bootstrap confidence intervals.

    Args:
        y_true: Ground truth cluster assignments.
        y_pred: Predicted cluster assignments.
        n_bootstrap: Number of bootstrap resamples (default: 1000).
        alpha: Two-tailed significance level (default: 0.05 for 95% CI).
        random_seed: RNG seed for reproducible sampling.

    Returns:
        dict: Mapping each metric name to {"mean": float, "ci_low": float, "ci_high": float}.
    """
    rng = np.random.default_rng(random_seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    base_scores = evaluate_all(y_true, y_pred)
    bootstraps = {m: np.empty(n_bootstrap, dtype=np.float64) for m in base_scores}

    for b in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        yt_boot = y_true[idx]
        yp_boot = y_pred[idx]
        bootstraps["ari"][b] = adjusted_rand_score(yt_boot, yp_boot)
        bootstraps["nmi"][b] = normalized_mutual_info_score(yt_boot, yp_boot)
        bootstraps["ami"][b] = adjusted_mutual_info_score(yt_boot, yp_boot)
        bootstraps["v_measure"][b] = v_measure_score(yt_boot, yp_boot)
        bootstraps["fm_index"][b] = fowlkes_mallows_score(yt_boot, yp_boot)

    lower_pct = (alpha / 2.0) * 100.0
    upper_pct = (1.0 - alpha / 2.0) * 100.0

    results = {}
    for metric, base_val in base_scores.items():
        arr = bootstraps[metric]
        results[metric] = {
            "mean": float(base_val),
            "ci_low": float(np.percentile(arr, lower_pct)),
            "ci_high": float(np.percentile(arr, upper_pct)),
        }

    return results


# ---------------------------------------------------------------------------
# Internal Cluster Validity Indices (CVIs) & Unsupervised Non-Degeneracy Screen
# ---------------------------------------------------------------------------


def _as_mapping(model_meta: Any) -> Dict[str, Any]:
    """Extract key-value dictionary from ModelMetadata, dict, or None."""
    if model_meta is None:
        return {}
    if isinstance(model_meta, Mapping):
        return dict(model_meta)
    data = getattr(model_meta, "_data", None)
    if isinstance(data, Mapping):
        return dict(data)
    if hasattr(model_meta, "items"):
        try:
            return dict(model_meta.items())
        except Exception:
            pass
    return {}


def _deterministic_stratified_subsample(
    labels: np.ndarray,
    max_n: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Deterministically select up to `max_n` indices stratified by predicted `labels`.
    Strictly label-free with respect to ground truth; preserves all predicted clusters
    when budget allows.
    """
    n = len(labels)
    if n <= max_n:
        return np.arange(n, dtype=np.int64)

    uniq, counts = np.unique(labels, return_counts=True)
    k = len(uniq)
    rng = np.random.default_rng(seed)

    if max_n <= k:
        chosen = rng.choice(n, size=max_n, replace=False)
        chosen.sort()
        return chosen.astype(np.int64)

    raw_alloc = max_n * (counts.astype(np.float64) / float(n))
    alloc = np.floor(raw_alloc).astype(np.int64)

    # Guarantee at least 1 (or 2 if possible) sample per non-empty cluster
    min_req = np.minimum(counts, 2 if max_n >= 2 * k else 1)
    alloc = np.maximum(alloc, min_req)
    alloc = np.minimum(alloc, counts)

    diff = int(max_n - alloc.sum())
    if diff > 0:
        remainders = raw_alloc - alloc
        order = np.argsort(-remainders)
        for idx in order:
            if diff == 0:
                break
            cap = int(counts[idx] - alloc[idx])
            if cap > 0:
                take = min(cap, diff)
                alloc[idx] += take
                diff -= take
    elif diff < 0:
        excess = -diff
        order = np.argsort(-alloc)
        for idx in order:
            if excess == 0:
                break
            floor_min = int(min_req[idx])
            reducible = int(alloc[idx] - floor_min)
            if reducible > 0:
                drop = min(reducible, excess)
                alloc[idx] -= drop
                excess -= drop

    selected_parts = []
    for c_val, take in zip(uniq, alloc):
        if take <= 0:
            continue
        c_indices = np.flatnonzero(labels == c_val)
        if take >= len(c_indices):
            selected_parts.append(c_indices)
        else:
            picked = rng.choice(c_indices, size=int(take), replace=False)
            selected_parts.append(picked)

    sub_idx = np.concatenate(selected_parts).astype(np.int64)
    sub_idx.sort()
    return sub_idx


def _canonical_non_noise_labels(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Filter noise (-1) if present and remap valid cluster IDs to 0..K_eff-1.
    Returns (valid_mask, mapped_valid_labels, k_effective).
    """
    labels_arr = np.asarray(labels)
    valid_mask = labels_arr >= 0
    if not np.any(valid_mask):
        return valid_mask, np.empty(0, dtype=np.int64), 0
    valid_labels = labels_arr[valid_mask]
    _, inv = np.unique(valid_labels, return_inverse=True)
    k_eff = int(inv.max() + 1) if len(inv) > 0 else 0
    return valid_mask, inv.astype(np.int64), k_eff


def _safe_cosine_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine distances in [0, 2] safely for zero-norm rows."""
    A64 = np.asarray(A, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)
    norm_a = np.linalg.norm(A64, axis=1, keepdims=True)
    norm_b = np.linalg.norm(B64, axis=1, keepdims=True)
    zero_a = norm_a[:, 0] <= 1e-12
    zero_b = norm_b[:, 0] <= 1e-12

    denom_a = np.where(norm_a > 1e-12, norm_a, 1.0)
    denom_b = np.where(norm_b > 1e-12, norm_b, 1.0)
    sim = (A64 / denom_a) @ (B64 / denom_b).T
    dist = np.clip(1.0 - sim, 0.0, 2.0)

    if np.any(zero_a) or np.any(zero_b):
        dist[zero_a, :] = 1.0
        dist[:, zero_b] = 1.0
        if np.any(zero_a) and np.any(zero_b):
            dist[np.ix_(zero_a, zero_b)] = 0.0
    return dist


def compute_non_degeneracy_screen(
    labels: np.ndarray,
    k_target: Optional[int] = None,
    min_fraction_threshold: float = 0.05,
) -> Dict[str, Any]:
    """
    Strictly label-free unsupervised cluster degeneracy diagnostics.

    Returns
    -------
    dict with keys:
        - k_effective: int, number of non-empty discovered clusters (labels >= 0)
        - min_cluster_fraction: float, smallest cluster size / N
        - cluster_balance_entropy: float, Shannon entropy normalized by log(K_target) in [0, 1]
        - is_degenerate: bool, True if k_effective < k_target (or < 2) or min_cluster_fraction < 0.05
        - noise_fraction: float, fraction of samples labeled -1
    """
    labels_arr = np.asarray(labels)
    n = int(len(labels_arr))
    if n == 0:
        return {
            "k_effective": 0,
            "min_cluster_fraction": 0.0,
            "cluster_balance_entropy": 0.0,
            "is_degenerate": True,
            "noise_fraction": 0.0,
        }

    noise_count = int(np.sum(labels_arr < 0))
    noise_fraction = float(noise_count / n)
    valid_labels = labels_arr[labels_arr >= 0]
    if len(valid_labels) == 0:
        return {
            "k_effective": 0,
            "min_cluster_fraction": 0.0,
            "cluster_balance_entropy": 0.0,
            "is_degenerate": True,
            "noise_fraction": noise_fraction,
        }

    _, counts = np.unique(valid_labels, return_counts=True)
    k_eff = int(len(counts))
    min_frac = float(np.min(counts) / n)

    k_norm = int(k_target) if (k_target is not None and k_target >= 2) else max(k_eff, 2)
    probs = counts.astype(np.float64) / float(counts.sum())
    entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-15))))
    balance_entropy = float(np.clip(entropy / np.log(float(k_norm)), 0.0, 1.0)) if k_eff > 1 else 0.0

    k_fail = (k_eff < int(k_target)) if k_target is not None else (k_eff < 2)
    is_degenerate = bool(k_fail or (k_eff < 2) or (min_frac < min_fraction_threshold))
    return {
        "k_effective": k_eff,
        "min_cluster_fraction": min_frac,
        "cluster_balance_entropy": balance_entropy,
        "is_degenerate": is_degenerate,
        "noise_fraction": noise_fraction,
    }


def _silhouette_numpy(X: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> float:
    """Pure NumPy fallback for Silhouette score."""
    n = len(labels)
    uniq, inv = np.unique(labels, return_inverse=True)
    k = len(uniq)
    if k < 2 or k >= n:
        return float("nan")
    if metric == "cosine":
        D = _safe_cosine_distances(X, X)
    else:
        D = _cdist(np.asarray(X, dtype=np.float64), np.asarray(X, dtype=np.float64), metric=metric)

    counts = np.bincount(inv, minlength=k)
    s_vals = np.zeros(n, dtype=np.float64)
    for i in range(n):
        c_i = inv[i]
        if counts[c_i] <= 1:
            s_vals[i] = 0.0
            continue
        a_i = float(np.sum(D[i, inv == c_i]) / (counts[c_i] - 1))
        b_i = np.inf
        for c in range(k):
            if c != c_i:
                mean_d = float(np.mean(D[i, inv == c]))
                if mean_d < b_i:
                    b_i = mean_d
        denom = max(a_i, b_i)
        s_vals[i] = (b_i - a_i) / denom if denom > 0.0 else 0.0
    return float(np.mean(s_vals))


def silhouette_score_safe(
    X: np.ndarray,
    labels: np.ndarray,
    metric: str = "euclidean",
    max_n: int = 5000,
    seed: int = 42,
    sub_indices: Optional[np.ndarray] = None,
) -> float:
    """
    Compute Silhouette score safely: exact for N <= max_n, deterministic stratified
    subsample of size max_n for N > max_n. Returns NaN if k_effective < 2 or >= N.
    """
    valid_mask, mapped, k_eff = _canonical_non_noise_labels(labels)
    if k_eff < 2:
        return float("nan")

    X_arr = np.asarray(X)
    if not np.all(valid_mask):
        X_valid = X_arr[valid_mask]
    else:
        X_valid = X_arr

    n_valid = len(mapped)
    if n_valid < 3 or k_eff >= n_valid:
        return float("nan")

    if sub_indices is not None and np.all(valid_mask):
        X_sub = X_valid[sub_indices]
        y_sub = mapped[sub_indices]
    elif n_valid > max_n:
        idx = _deterministic_stratified_subsample(mapped, max_n=max_n, seed=seed)
        X_sub = X_valid[idx]
        y_sub = mapped[idx]
    else:
        X_sub = X_valid
        y_sub = mapped

    uniq_sub = np.unique(y_sub)
    if len(uniq_sub) < 2 or len(uniq_sub) >= len(y_sub):
        return float("nan")

    if _SKLEARN_AVAILABLE:
        try:
            return float(_skm.silhouette_score(X_sub, y_sub, metric=metric))
        except Exception:
            pass
    return _silhouette_numpy(X_sub, y_sub, metric=metric)


def simplified_silhouette_score(
    X: np.ndarray,
    labels: np.ndarray,
    metric: str = "euclidean",
    chunk_size: int = 50000,
) -> float:
    """
    Exact O(NDK) centroid-based Simplified Silhouette (Hruschka et al., 2006)
    computed in chunked memory-safe passes for arbitrarily large N.
    Singleton clusters receive score 0.0.
    """
    valid_mask, mapped, k_eff = _canonical_non_noise_labels(labels)
    if k_eff < 2:
        return float("nan")

    X_arr = np.asarray(X)
    X_valid = X_arr if np.all(valid_mask) else X_arr[valid_mask]
    n_valid, d = X_valid.shape
    if n_valid < 2 or d == 0:
        return float("nan")

    counts = np.bincount(mapped, minlength=k_eff)
    centroids = np.zeros((k_eff, d), dtype=np.float64)
    for start in range(0, n_valid, chunk_size):
        end = min(n_valid, start + chunk_size)
        X_blk = np.asarray(X_valid[start:end], dtype=np.float64)
        y_blk = mapped[start:end]
        for c in range(k_eff):
            m_c = y_blk == c
            if np.any(m_c):
                centroids[c] += np.sum(X_blk[m_c], axis=0)
    centroids /= np.maximum(counts[:, None], 1)

    total_s = 0.0
    for start in range(0, n_valid, chunk_size):
        end = min(n_valid, start + chunk_size)
        X_blk = np.asarray(X_valid[start:end], dtype=np.float64)
        y_blk = mapped[start:end]

        if metric == "cosine":
            dists = _safe_cosine_distances(X_blk, centroids)
        else:
            dists = _cdist(X_blk, centroids, metric=metric)

        row_idx = np.arange(end - start)
        a = dists[row_idx, y_blk]
        dists_other = dists.copy()
        dists_other[row_idx, y_blk] = np.inf
        b = np.min(dists_other, axis=1)

        denom = np.maximum(a, b)
        s_blk = np.where(denom > 1e-15, (b - a) / denom, 0.0)
        singleton_mask = counts[y_blk] <= 1
        if np.any(singleton_mask):
            s_blk[singleton_mask] = 0.0
        total_s += float(np.sum(s_blk))

    return float(total_s / float(n_valid))


def _compute_centroids_and_scatter(
    X_valid: np.ndarray,
    mapped: np.ndarray,
    k_eff: int,
    chunk_size: int = 50000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Compute cluster sizes, centroids, per-cluster WSS, total WSS, and TSS in O(ND)
    chunked float64 accumulators without duplicating the full X matrix.
    """
    n_valid, d = X_valid.shape
    counts = np.bincount(mapped, minlength=k_eff)
    sums = np.zeros((k_eff, d), dtype=np.float64)
    sq_sums = np.zeros(k_eff, dtype=np.float64)

    for start in range(0, n_valid, chunk_size):
        end = min(n_valid, start + chunk_size)
        X_blk = np.asarray(X_valid[start:end], dtype=np.float64)
        y_blk = mapped[start:end]
        row_sq = np.einsum("ij,ij->i", X_blk, X_blk)
        for c in range(k_eff):
            m_c = y_blk == c
            if np.any(m_c):
                sums[c] += np.sum(X_blk[m_c], axis=0)
                sq_sums[c] += float(np.sum(row_sq[m_c]))

    centroids = sums / np.maximum(counts[:, None], 1)
    cluster_wss = np.maximum(0.0, sq_sums - counts * np.einsum("ij,ij->i", centroids, centroids))
    total_wss = float(np.sum(cluster_wss))

    grand_mean = np.sum(sums, axis=0) / float(n_valid)
    total_sq = float(np.sum(sq_sums))
    tss = max(0.0, total_sq - float(n_valid) * float(np.dot(grand_mean, grand_mean)))
    return counts, centroids, cluster_wss, total_wss, tss


def calinski_harabasz_score_safe(X: np.ndarray, labels: np.ndarray, chunk_size: int = 50000) -> float:
    """
    Exact O(ND) Calinski-Harabasz variance ratio index with safe guards for
    degenerate partitions and large N (float32-safe chunked accumulation).
    """
    valid_mask, mapped, k_eff = _canonical_non_noise_labels(labels)
    if k_eff < 2:
        return float("nan")

    X_arr = np.asarray(X)
    X_valid = X_arr if np.all(valid_mask) else X_arr[valid_mask]
    n_valid, d = X_valid.shape
    if n_valid <= k_eff or d == 0:
        return float("nan")

    _, _, _, wss, tss = _compute_centroids_and_scatter(X_valid, mapped, k_eff, chunk_size=chunk_size)
    bcss = max(0.0, tss - wss)
    if wss <= 1e-15:
        return float("nan") if bcss <= 1e-15 else 1.0
    return float((bcss / float(k_eff - 1)) / (wss / float(n_valid - k_eff)))


def davies_bouldin_score_safe(X: np.ndarray, labels: np.ndarray, chunk_size: int = 50000) -> float:
    """
    Exact O(ND + K^2 D) Davies-Bouldin index with safe guards for degenerate
    partitions and chunked accumulation for large N.
    """
    valid_mask, mapped, k_eff = _canonical_non_noise_labels(labels)
    if k_eff < 2:
        return float("nan")

    X_arr = np.asarray(X)
    X_valid = X_arr if np.all(valid_mask) else X_arr[valid_mask]
    n_valid, d = X_valid.shape
    if n_valid <= k_eff or d == 0:
        return float("nan")

    counts, centroids, _, _, _ = _compute_centroids_and_scatter(X_valid, mapped, k_eff, chunk_size=chunk_size)

    l2_scatter = np.zeros(k_eff, dtype=np.float64)
    for start in range(0, n_valid, chunk_size):
        end = min(n_valid, start + chunk_size)
        X_blk = np.asarray(X_valid[start:end], dtype=np.float64)
        y_blk = mapped[start:end]
        diff = X_blk - centroids[y_blk]
        norms = np.linalg.norm(diff, axis=1)
        for c in range(k_eff):
            m_c = y_blk == c
            if np.any(m_c):
                l2_scatter[c] += float(np.sum(norms[m_c]))
    s = l2_scatter / np.maximum(counts, 1)

    centroid_dists = _cdist(centroids, centroids, metric="euclidean")
    if np.all(centroid_dists <= 1e-15):
        return float("nan")

    intra = s[:, None] + s[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(centroid_dists > 1e-15, intra / centroid_dists, 0.0)
    np.fill_diagonal(ratio, -np.inf)
    max_r = np.max(ratio, axis=1)
    max_r = np.where(np.isfinite(max_r), max_r, 0.0)
    return float(np.mean(max_r))


def inertia_ratio_score(X: np.ndarray, labels: np.ndarray, chunk_size: int = 50000) -> float:
    """
    Compute WSS / TSS inertia ratio in [0, 1]. Lower indicates tighter clusters.
    Returns NaN if k_effective < 2 or TSS is zero.
    """
    valid_mask, mapped, k_eff = _canonical_non_noise_labels(labels)
    if k_eff < 2:
        return float("nan")

    X_arr = np.asarray(X)
    X_valid = X_arr if np.all(valid_mask) else X_arr[valid_mask]
    n_valid, d = X_valid.shape
    if n_valid < 2 or d == 0:
        return float("nan")

    _, _, _, wss, tss = _compute_centroids_and_scatter(X_valid, mapped, k_eff, chunk_size=chunk_size)
    if tss <= 1e-15:
        return float("nan")
    return float(np.clip(wss / tss, 0.0, 1.0))


def cophenetic_correlation_safe(
    X: np.ndarray,
    labels: np.ndarray,
    linkage_Z: Optional[np.ndarray],
    affinity_graph: Optional[np.ndarray] = None,
    core_indices: Optional[np.ndarray] = None,
    max_n: int = 3000,
) -> float:
    """
    Compute cophenetic correlation coefficient for hierarchical clustering linkage_Z
    against pairwise Euclidean pdist(X) or consensus distance (1 - S).
    Returns NaN if N > max_n (O(N^2) infeasible) or linkage_Z is None.
    """
    if linkage_Z is None:
        return float("nan")
    Z_arr = np.asarray(linkage_Z, dtype=np.float64)
    if Z_arr.ndim != 2 or Z_arr.shape[1] != 4:
        return float("nan")

    n_linkage = Z_arr.shape[0] + 1
    n_total = len(labels)
    if n_total > max_n or n_linkage > max_n or n_linkage < 3:
        return float("nan")

    _, _, k_eff = _canonical_non_noise_labels(labels)
    if k_eff < 2:
        return float("nan")

    if affinity_graph is not None:
        S = np.asarray(affinity_graph, dtype=np.float64)
        if core_indices is not None and len(core_indices) == n_linkage and S.shape[0] != n_linkage:
            S_sub = S[np.ix_(core_indices, core_indices)]
        elif S.shape[0] == n_linkage:
            S_sub = S
        else:
            S_sub = None
        if S_sub is not None:
            dist_mat = np.clip(1.0 - S_sub, 0.0, 1.0)
            np.fill_diagonal(dist_mat, 0.0)
            y_cond = dist_mat[np.triu_indices(n_linkage, k=1)]
            if len(y_cond) == 0 or np.std(y_cond) <= 1e-15:
                return float("nan")
            c, _ = _sch.cophenet(Z_arr, y_cond)
            return float(c)

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.shape[0] != n_linkage:
        return float("nan")
    y_cond = _pdist(X_arr, metric="euclidean")
    if len(y_cond) == 0 or np.std(y_cond) <= 1e-15:
        return float("nan")
    c, _ = _sch.cophenet(Z_arr, y_cond)
    return float(c)


def soft_partition_entropy_scores(membership_proba: np.ndarray) -> Dict[str, float]:
    """
    Compute Bezdek Partition Entropy (PE) and normalized PE in [0, 1] from soft
    cluster membership matrix U of shape (N, K).
    """
    U = np.asarray(membership_proba, dtype=np.float64)
    if U.ndim != 2 or U.shape[0] == 0 or U.shape[1] < 2:
        return {"partition_entropy": float("nan"), "partition_entropy_norm": float("nan")}
    n, k = U.shape
    row_sums = U.sum(axis=1, keepdims=True)
    U_norm = np.where(row_sums > 1e-15, U / np.maximum(row_sums, 1e-15), 1.0 / float(k))
    safe_U = np.where(U_norm > 1e-15, U_norm, 1.0)
    pe = -float(np.sum(np.where(U_norm > 1e-15, U_norm * np.log(safe_U), 0.0)) / float(n))
    pe_norm = float(np.clip(pe / np.log(float(k)), 0.0, 1.0))
    return {"partition_entropy": pe, "partition_entropy_norm": pe_norm}


def fuzzy_cvi_scores(
    X: np.ndarray,
    membership_proba: np.ndarray,
    centroids: Optional[np.ndarray] = None,
    m: float = 2.0,
    chunk_size: int = 8192,
) -> Dict[str, float]:
    """
    Compute Fuzzy C-Means internal validity indices in O(N) memory:
    FPC, FPC_norm, Partition Entropy (PE), PE_norm, and Xie-Beni (XB).
    """
    U = np.asarray(membership_proba, dtype=np.float64)
    if U.ndim != 2 or U.shape[0] == 0 or U.shape[1] < 2:
        return {
            "fpc": float("nan"),
            "fpc_norm": float("nan"),
            "partition_entropy": float("nan"),
            "partition_entropy_norm": float("nan"),
            "xie_beni": float("nan"),
        }

    n, k = U.shape
    fpc = 0.0
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        U_blk = U[start:end]
        fpc += float(np.sum(U_blk**2))
    fpc /= float(n)
    fpc_norm = float(np.clip((k * fpc - 1.0) / float(k - 1), 0.0, 1.0))

    pe_dict = soft_partition_entropy_scores(U)

    X_arr = np.asarray(X)
    d = X_arr.shape[1]
    if centroids is None:
        V = np.zeros((k, d), dtype=np.float64)
        denom = np.zeros(k, dtype=np.float64)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            Um_blk = U[start:end] ** m
            X_blk = np.asarray(X_arr[start:end], dtype=np.float64)
            V += Um_blk.T @ X_blk
            denom += np.sum(Um_blk, axis=0)
        V /= np.maximum(denom[:, None], 1e-12)
    else:
        V = np.asarray(centroids, dtype=np.float64)

    num = 0.0
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        X_blk = np.asarray(X_arr[start:end], dtype=np.float64)
        Um_blk = U[start:end] ** m
        d2_blk = _cdist(X_blk, V, metric="sqeuclidean")
        num += float(np.sum(Um_blk * d2_blk))

    d2_centers = _cdist(V, V, metric="sqeuclidean")
    np.fill_diagonal(d2_centers, np.inf)
    min_sep = max(float(np.min(d2_centers)), 1e-12)
    xb = float(num / (float(n) * min_sep))

    return {
        "fpc": float(fpc),
        "fpc_norm": fpc_norm,
        "partition_entropy": pe_dict["partition_entropy"],
        "partition_entropy_norm": pe_dict["partition_entropy_norm"],
        "xie_beni": xb,
    }


def _graph_cvis_from_cluster_stats(
    vols: np.ndarray,
    assocs: np.ndarray,
    total_vol: float,
) -> Dict[str, float]:
    """Compute NCut, Newman-Girvan Modularity, and mean/max Conductance from cluster stats."""
    k = len(vols)
    if k < 2 or total_vol <= 1e-15:
        return {
            "ncut": float("nan"),
            "modularity": float("nan"),
            "conductance_mean": float("nan"),
            "conductance_max": float("nan"),
        }

    cuts = np.maximum(0.0, vols - assocs)
    ncut = 0.0
    modularity = 0.0
    conductances = []

    for c in range(k):
        vol_c = float(vols[c])
        assoc_c = float(assocs[c])
        cut_c = float(cuts[c])
        if vol_c > 1e-15:
            ncut += cut_c / vol_c
        modularity += (assoc_c / total_vol) - (vol_c / total_vol) ** 2

        denom_cond = min(vol_c, total_vol - vol_c)
        if denom_cond > 1e-15:
            conductances.append(float(np.clip(cut_c / denom_cond, 0.0, 1.0)))
        else:
            conductances.append(0.0 if cut_c <= 1e-15 else 1.0)

    return {
        "ncut": float(ncut),
        "modularity": float(modularity),
        "conductance_mean": float(np.mean(conductances)),
        "conductance_max": float(np.max(conductances)),
    }


def bipartite_graph_cvis(bipartite_B: np.ndarray, labels: np.ndarray, chunk_size: int = 50000) -> Dict[str, float]:
    """
    Exact O(NL) bipartite graph CVIs on W = B @ B.T without ever forming N x N,
    using d = B @ (B.T @ 1) and assoc(C_k) = ||sum_{i in C_k} B[i]||_2^2.
    """
    valid_mask, mapped, k_eff = _canonical_non_noise_labels(labels)
    if k_eff < 2:
        return {
            "ncut": float("nan"),
            "modularity": float("nan"),
            "conductance_mean": float("nan"),
            "conductance_max": float("nan"),
        }

    B_arr = np.asarray(bipartite_B)
    B_valid = B_arr if np.all(valid_mask) else B_arr[valid_mask]
    n_valid, l_dim = B_valid.shape
    if n_valid < 2 or l_dim == 0:
        return {
            "ncut": float("nan"),
            "modularity": float("nan"),
            "conductance_mean": float("nan"),
            "conductance_max": float("nan"),
        }

    col_sum = np.zeros(l_dim, dtype=np.float64)
    cluster_sums = np.zeros((k_eff, l_dim), dtype=np.float64)

    for start in range(0, n_valid, chunk_size):
        end = min(n_valid, start + chunk_size)
        B_blk = np.asarray(B_valid[start:end], dtype=np.float64)
        y_blk = mapped[start:end]
        col_sum += np.sum(B_blk, axis=0)
        for c in range(k_eff):
            m_c = y_blk == c
            if np.any(m_c):
                cluster_sums[c] += np.sum(B_blk[m_c], axis=0)

    vols = cluster_sums @ col_sum
    assocs = np.einsum("ij,ij->i", cluster_sums, cluster_sums)
    total_vol = float(np.sum(vols))
    return _graph_cvis_from_cluster_stats(vols, assocs, total_vol)


def affinity_graph_cvis(
    affinity_graph: Any,
    labels: np.ndarray,
    zero_diagonal: bool = True,
) -> Dict[str, float]:
    """
    Compute NCut, Modularity, and mean/max Conductance on a dense or sparse
    symmetric nonnegative affinity matrix W of shape (N, N).
    """
    valid_mask, mapped, k_eff = _canonical_non_noise_labels(labels)
    if k_eff < 2:
        return {
            "ncut": float("nan"),
            "modularity": float("nan"),
            "conductance_mean": float("nan"),
            "conductance_max": float("nan"),
        }

    if _sp_sparse.issparse(affinity_graph):
        W = affinity_graph.tocsr().astype(np.float64)
        if not np.all(valid_mask):
            idx = np.flatnonzero(valid_mask)
            W = W[idx][:, idx]
        W = 0.5 * (W + W.T)
        if zero_diagonal:
            W.setdiag(0.0)
            W.eliminate_zeros()
        W.data = np.maximum(W.data, 0.0)
        deg = np.asarray(W.sum(axis=1)).ravel()
        vols = np.bincount(mapped, weights=deg, minlength=k_eff).astype(np.float64)
        assocs = np.zeros(k_eff, dtype=np.float64)
        for c in range(k_eff):
            idx_c = np.flatnonzero(mapped == c)
            if len(idx_c) > 0:
                assocs[c] = float(W[idx_c][:, idx_c].sum())
        total_vol = float(np.sum(vols))
        return _graph_cvis_from_cluster_stats(vols, assocs, total_vol)

    W_dense = np.asarray(affinity_graph, dtype=np.float64)
    if W_dense.ndim != 2 or W_dense.shape[0] != W_dense.shape[1]:
        return {
            "ncut": float("nan"),
            "modularity": float("nan"),
            "conductance_mean": float("nan"),
            "conductance_max": float("nan"),
        }
    if not np.all(valid_mask):
        W_dense = W_dense[np.ix_(valid_mask, valid_mask)]
    W_sym = 0.5 * (W_dense + W_dense.T)
    W_sym = np.maximum(W_sym, 0.0)
    if zero_diagonal:
        np.fill_diagonal(W_sym, 0.0)

    deg = np.sum(W_sym, axis=1)
    vols = np.bincount(mapped, weights=deg, minlength=k_eff).astype(np.float64)
    assocs = np.zeros(k_eff, dtype=np.float64)
    for c in range(k_eff):
        m_c = mapped == c
        if np.any(m_c):
            assocs[c] = float(np.sum(W_sym[np.ix_(m_c, m_c)]))
    total_vol = float(np.sum(vols))
    return _graph_cvis_from_cluster_stats(vols, assocs, total_vol)


def knn_graph_cvis(
    X: np.ndarray,
    labels: np.ndarray,
    k_nn: int = 15,
    metric: str = "euclidean",
    max_n: int = 5000,
    seed: int = 42,
    sub_indices: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Build symmetric sparse kNN affinity graph in ambient space (subsampled at
    max_n=5000 for N > 5000) and compute knn_ncut, knn_modularity,
    knn_conductance_mean, and knn_conductance_max.
    """
    nan_out = {
        "knn_ncut": float("nan"),
        "knn_modularity": float("nan"),
        "knn_conductance_mean": float("nan"),
        "knn_conductance_max": float("nan"),
    }
    valid_mask, mapped, k_eff = _canonical_non_noise_labels(labels)
    if k_eff < 2:
        return nan_out

    X_arr = np.asarray(X)
    X_valid = X_arr if np.all(valid_mask) else X_arr[valid_mask]
    n_valid = len(mapped)
    if n_valid < 3:
        return nan_out

    if sub_indices is not None and np.all(valid_mask):
        X_sub = X_valid[sub_indices]
        y_sub = mapped[sub_indices]
    elif n_valid > max_n:
        idx = _deterministic_stratified_subsample(mapped, max_n=max_n, seed=seed)
        X_sub = X_valid[idx]
        y_sub = mapped[idx]
    else:
        X_sub = X_valid
        y_sub = mapped

    n_sub = len(y_sub)
    if len(np.unique(y_sub)) < 2 or n_sub <= 2:
        return nan_out

    k_eff_nn = min(int(k_nn), n_sub - 1)
    if k_eff_nn < 1:
        return nan_out

    if _SKLEARN_AVAILABLE:
        from sklearn.neighbors import NearestNeighbors

        nn = NearestNeighbors(n_neighbors=k_eff_nn + 1, metric=metric)
        nn.fit(X_sub)
        dists, indices = nn.kneighbors(X_sub)
        # Drop self-neighbor (usually col 0, or handle arbitrary duplicate order)
        rows = np.repeat(np.arange(n_sub), k_eff_nn)
        cols = indices[:, 1 : k_eff_nn + 1].ravel()
        d_vals = np.maximum(dists[:, 1 : k_eff_nn + 1].ravel(), 0.0)
    else:
        if metric == "cosine":
            D = _safe_cosine_distances(X_sub, X_sub)
        else:
            D = _cdist(np.asarray(X_sub, dtype=np.float64), np.asarray(X_sub, dtype=np.float64), metric=metric)
        np.fill_diagonal(D, np.inf)
        nn_idx = np.argpartition(D, k_eff_nn - 1, axis=1)[:, :k_eff_nn]
        rows = np.repeat(np.arange(n_sub), k_eff_nn)
        cols = nn_idx.ravel()
        d_vals = D[rows, cols]

    pos_d = d_vals[d_vals > 1e-12]
    sigma = float(np.median(pos_d)) if len(pos_d) > 0 else 1.0
    sigma = max(sigma, 1e-8)
    weights = np.exp(-(d_vals**2) / (2.0 * sigma * sigma))

    A = _sp_sparse.csr_matrix((weights, (rows, cols)), shape=(n_sub, n_sub), dtype=np.float64)
    res = affinity_graph_cvis(A, y_sub, zero_diagonal=True)
    return {
        "knn_ncut": res["ncut"],
        "knn_modularity": res["modularity"],
        "knn_conductance_mean": res["conductance_mean"],
        "knn_conductance_max": res["conductance_max"],
    }


def dbcv_score(
    X: np.ndarray,
    labels: np.ndarray,
    max_n: int = 2000,
    seed: int = 42,
) -> float:
    """
    Fast MST-based Density-Based Clustering Validation (DBCV; Moulavi et al., SDM 2014),
    guarded with deterministic stratified subsampling at max_n=2000 and log-space
    all-points core distance computation so arbitrary high dimensionality D never overflows.
    Noise points (label == -1) are included in the denominator N weighting.
    """
    labels_arr = np.asarray(labels)
    n = len(labels_arr)
    if n < 3:
        return float("nan")

    _, _, k_eff = _canonical_non_noise_labels(labels_arr)
    if k_eff < 2:
        return float("nan")

    if n > max_n:
        sub_idx = _deterministic_stratified_subsample(labels_arr, max_n=max_n, seed=seed)
        X_sub = np.asarray(X[sub_idx], dtype=np.float64)
        y_sub = labels_arr[sub_idx]
    else:
        X_sub = np.asarray(X, dtype=np.float64)
        y_sub = labels_arr

    n_sub, d = X_sub.shape
    non_noise_clusters = [c for c in np.unique(y_sub) if c >= 0]
    if len(non_noise_clusters) < 2 or d == 0:
        return float("nan")

    # Compute per-cluster all-points core distance (log-sum-exp overflow-proof) and MST sparseness
    cluster_indices: Dict[int, np.ndarray] = {}
    core_dists: Dict[int, np.ndarray] = {}
    internal_local_idx: Dict[int, np.ndarray] = {}
    dsc: Dict[int, float] = {}

    for c in non_noise_clusters:
        idx_c = np.flatnonzero(y_sub == c)
        cluster_indices[c] = idx_c
        n_c = len(idx_c)
        if n_c <= 1:
            core_dists[c] = np.zeros(n_c, dtype=np.float64)
            internal_local_idx[c] = np.arange(n_c, dtype=np.int64)
            dsc[c] = 0.0
            continue

        X_c = X_sub[idx_c]
        D_c = _cdist(X_c, X_c, metric="euclidean")

        # All-points core distance in log-space:
        # core(o) = ( (1/(n_c - 1)) * sum_{j!=o} dist(o, j)^(-d) )^(-1/d)
        D_safe = np.maximum(D_c, 1e-12)
        np.fill_diagonal(D_safe, np.inf)
        neg_d_log = -float(d) * np.log(D_safe)
        np.fill_diagonal(neg_d_log, -np.inf)

        max_neg = np.max(neg_d_log, axis=1, keepdims=True)
        # If row is entirely -inf (degenerate identical points), min distance is ~1e-12
        exp_sum = np.sum(np.exp(neg_d_log - max_neg), axis=1)
        log_mean = max_neg[:, 0] + np.log(np.maximum(exp_sum, 1e-15)) - np.log(float(n_c - 1))
        c_dist = np.exp(-log_mean / float(d))
        c_dist = np.where(np.isfinite(c_dist), c_dist, 0.0)
        core_dists[c] = c_dist

        # Mutual reachability graph inside cluster C_c
        mrd = np.maximum(D_c, np.maximum(c_dist[:, None], c_dist[None, :]))
        np.fill_diagonal(mrd, 0.0)

        # Shift by +eps so 0-weight duplicate edges remain explicit in MST sparse matrix
        mrd_shifted = mrd + 1e-15
        np.fill_diagonal(mrd_shifted, 0.0)
        mst = _mst(mrd_shifted)
        mst_sym = mst + mst.T
        rows_e, cols_e = mst_sym.nonzero()
        degrees = np.bincount(rows_e, minlength=n_c)
        int_nodes = np.flatnonzero(degrees >= 2)
        if len(int_nodes) == 0:
            int_nodes = np.arange(n_c, dtype=np.int64)
        internal_local_idx[c] = int_nodes

        int_set = set(int_nodes.tolist())
        int_edge_weights = [
            float(mrd[u, v])
            for u, v in zip(rows_e, cols_e)
            if u < v and (int(u) in int_set and int(v) in int_set)
        ]
        if int_edge_weights:
            dsc[c] = max(int_edge_weights)
        else:
            all_weights = [float(mrd[u, v]) for u, v in zip(rows_e, cols_e) if u < v]
            dsc[c] = max(all_weights) if all_weights else 0.0

    # Between-cluster density separation over internal nodes
    valid_c_list = [c for c in non_noise_clusters if len(cluster_indices[c]) >= 2]
    if len(valid_c_list) < 2:
        return 0.0

    total_score = 0.0
    for c_i in valid_c_list:
        idx_i = cluster_indices[c_i][internal_local_idx[c_i]]
        core_i = core_dists[c_i][internal_local_idx[c_i]]
        min_dspc = np.inf

        for c_j in valid_c_list:
            if c_j == c_i:
                continue
            idx_j = cluster_indices[c_j][internal_local_idx[c_j]]
            core_j = core_dists[c_j][internal_local_idx[c_j]]
            d_ij = _cdist(X_sub[idx_i], X_sub[idx_j], metric="euclidean")
            mrd_ij = np.maximum(d_ij, np.maximum(core_i[:, None], core_j[None, :]))
            pair_min = float(np.min(mrd_ij))
            if pair_min < min_dspc:
                min_dspc = pair_min

        dsc_i = dsc[c_i]
        denom = max(min_dspc, dsc_i)
        v_i = (min_dspc - dsc_i) / denom if denom > 1e-15 else 0.0
        total_score += (float(len(cluster_indices[c_i])) / float(n_sub)) * v_i

    return float(np.clip(total_score, -1.0, 1.0))


def _canonical_method_key(method_name: str) -> str:
    norm = method_name.strip().lower().replace("-", "_").replace(" ", "_")
    if norm.startswith("run_single_"):
        norm = norm[len("run_single_") :]
    elif norm.startswith("run_"):
        norm = norm[len("run_") :]
    if norm in ("k_means",):
        norm = "kmeans"
    elif norm in ("gac", "icc"):
        norm = "icc_v2"
    elif norm.startswith("fastmvc"):
        norm = "fastmvc"
    elif norm.startswith("leiden"):
        norm = "leiden_snn"
    elif norm.startswith("gmm"):
        norm = "gmm"
    elif norm.startswith("hdbscan"):
        norm = "hdbscan"
    return norm


def _compute_space_euclidean_cvis(
    Z: np.ndarray,
    labels: np.ndarray,
    prefix: str = "",
    metric: str = "euclidean",
    max_n: int = 5000,
    seed: int = 42,
    sub_indices: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Silhouette, Simplified Silhouette, Calinski-Harabasz, and Davies-Bouldin on space Z."""
    return {
        f"{prefix}silhouette": silhouette_score_safe(Z, labels, metric=metric, max_n=max_n, seed=seed, sub_indices=sub_indices),
        f"{prefix}simplified_silhouette": simplified_silhouette_score(Z, labels, metric=metric),
        f"{prefix}calinski_harabasz": calinski_harabasz_score_safe(Z, labels),
        f"{prefix}davies_bouldin": davies_bouldin_score_safe(Z, labels),
    }


def evaluate_internal_cvis(
    X_amb: np.ndarray,
    labels: np.ndarray,
    method_name: str,
    model_meta: Optional[Any] = None,
    metric_geometry: str = "euclidean",
    k_target: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate algorithm-matched internal cluster validity indices (CVIs) in both
    ambient standardized space (`X_amb`) and learned active/subspace/embedding space
    (`Z_act`), together with strictly label-free non-degeneracy diagnostics.

    Parameters
    ----------
    X_amb : np.ndarray of shape (N, D)
        Ambient preprocessed feature matrix.
    labels : np.ndarray of shape (N,)
        Predicted cluster assignments (-1 reserved for noise).
    method_name : str
        Algorithm name (e.g., 'kmeans', 'fcm', 'ward', 'spectral', 'fcag',
        'fastmvc', 'icc_v1', 'icc_v2', 'icc_v3', 'dec', 'cohirf', etc.).
    model_meta : ModelMetadata, dict, or None
        Internal model artifacts exposed by the clustering algorithm.
    metric_geometry : str, default='euclidean'
        Ambient metric geometry ('euclidean' or 'cosine').
    k_target : int, optional
        Target cluster count for degeneracy screening (falls back to model_meta['n_clusters']).
    seed : int, default=42
        Random seed for deterministic subsampling on large N.

    Returns
    -------
    dict
        Combined dictionary of non-degeneracy flags, ambient CVIs, active/subspace CVIs,
        and method-family internal validity metrics.
    """
    meta = _as_mapping(model_meta)
    labels_arr = np.asarray(labels)
    X_arr = np.asarray(X_amb)
    n_samples, n_features = X_arr.shape

    if k_target is None and "n_clusters" in meta:
        try:
            kt = int(meta["n_clusters"])
            if kt >= 1:
                k_target = kt
        except Exception:
            pass

    results: Dict[str, Any] = {}
    screen = compute_non_degeneracy_screen(labels_arr, k_target=k_target)
    results.update(screen)

    method_key = _canonical_method_key(method_name)

    # Precompute shared deterministic stratified subsample for N > 5000
    valid_mask, mapped_valid, k_eff = _canonical_non_noise_labels(labels_arr)
    sub_indices_5k: Optional[np.ndarray] = None
    if k_eff >= 2 and np.all(valid_mask) and n_samples > 5000:
        sub_indices_5k = _deterministic_stratified_subsample(mapped_valid, max_n=5000, seed=seed)

    # 1. Ambient standardized space CVIs (computed across all methods)
    results.update(
        _compute_space_euclidean_cvis(
            X_arr,
            labels_arr,
            prefix="",
            metric=metric_geometry,
            max_n=5000,
            seed=seed,
            sub_indices=sub_indices_5k,
        )
    )

    # 2. Active / Learned Embedding or Feature Subspace CVIs
    embedding = meta.get("embedding", meta.get("U_emb"))
    feature_weights = meta.get("feature_weights", meta.get("w"))
    selected_features = meta.get("selected_features")

    if embedding is not None:
        emb_arr = np.asarray(embedding)
        if emb_arr.ndim == 2 and emb_arr.shape[0] == n_samples and emb_arr.shape[1] >= 1:
            results.update(
                _compute_space_euclidean_cvis(
                    emb_arr,
                    labels_arr,
                    prefix="active_",
                    metric="euclidean",
                    max_n=5000,
                    seed=seed,
                    sub_indices=sub_indices_5k,
                )
            )
        if selected_features is not None:
            sel_idx = np.asarray(selected_features, dtype=np.int64)
            if sel_idx.size >= 1 and np.all((sel_idx >= 0) & (sel_idx < n_features)):
                Z_sub = X_arr[:, sel_idx]
                results.update(
                    _compute_space_euclidean_cvis(
                        Z_sub,
                        labels_arr,
                        prefix="subspace_",
                        metric=metric_geometry,
                        max_n=5000,
                        seed=seed,
                        sub_indices=sub_indices_5k,
                    )
                )
    elif feature_weights is not None:
        w_arr = np.asarray(feature_weights, dtype=np.float64).ravel()
        if len(w_arr) == n_features:
            nz = w_arr > 1e-12
            if np.any(nz):
                Z_w = np.asarray(X_arr[:, nz], dtype=np.float64) * np.sqrt(w_arr[nz])[None, :]
            else:
                Z_w = np.asarray(X_arr, dtype=np.float64) * np.sqrt(np.maximum(w_arr, 0.0))[None, :]
            results.update(
                _compute_space_euclidean_cvis(
                    Z_w,
                    labels_arr,
                    prefix="active_",
                    metric="euclidean",
                    max_n=5000,
                    seed=seed,
                    sub_indices=sub_indices_5k,
                )
            )
    elif selected_features is not None:
        sel_idx = np.asarray(selected_features, dtype=np.int64)
        if sel_idx.size >= 1 and np.all((sel_idx >= 0) & (sel_idx < n_features)):
            Z_sub = X_arr[:, sel_idx]
            results.update(
                _compute_space_euclidean_cvis(
                    Z_sub,
                    labels_arr,
                    prefix="active_",
                    metric=metric_geometry,
                    max_n=5000,
                    seed=seed,
                    sub_indices=sub_indices_5k,
                )
            )

    # 3. Fuzzy / Probabilistic soft CVIs
    membership_proba = meta.get("membership_proba")
    if membership_proba is not None and np.asarray(membership_proba).shape[0] != n_samples:
        membership_proba = None
    if method_key == "fcm" and membership_proba is not None:
        fcm_scores = fuzzy_cvi_scores(
            X_arr,
            membership_proba,
            centroids=meta.get("centroids"),
            m=float(meta.get("fuzziness", 2.0)),
        )
        results.update(fcm_scores)
    elif membership_proba is not None and method_key in ("dec", "gmm"):
        results.update(soft_partition_entropy_scores(membership_proba))

    if method_key == "dec" and "reconstruction_mse" in meta:
        try:
            results["reconstruction_mse"] = float(meta["reconstruction_mse"])
        except Exception:
            results["reconstruction_mse"] = float("nan")

    if method_key == "gmm":
        if "bic" in meta:
            results["bic"] = float(meta["bic"])
        if "icl" in meta:
            results["icl"] = float(meta["icl"])

    # 4. Hierarchical CVIs
    hierarchical_methods = {"ward", "standard_consensus", "li_et_al_2019", "cohirf"}
    centroid_methods = {"kmeans", "sparse_kmeans", "icc_v2", "icc_v3", "rabc"}
    if method_key in hierarchical_methods or method_key in centroid_methods:
        results["inertia_ratio"] = inertia_ratio_score(X_arr, labels_arr)

    if method_key in {"ward", "standard_consensus", "li_et_al_2019"}:
        results["cophenetic_corr"] = cophenetic_correlation_safe(
            X_arr,
            labels_arr,
            linkage_Z=meta.get("linkage_Z"),
            affinity_graph=meta.get("affinity_graph"),
            core_indices=meta.get("core_indices"),
            max_n=3000,
        )

    # 5. Graph / Spectral / Anchor-Graph / Consensus / Density CVIs
    graph_methods = {
        "spectral",
        "spectral_snn",
        "leiden_snn",
        "fcag",
        "fastmvc",
        "fastmice",
        "standard_consensus",
        "li_et_al_2019",
        "icc_v1",
        "icc_v2",
        "icc_v3",
        "rabc",
    }
    density_methods = {"hdbscan", "dbscan"}

    if method_key in graph_methods:
        results.update(
            knn_graph_cvis(
                X_arr,
                labels_arr,
                k_nn=min(15, max(1, n_samples - 1)),
                metric=metric_geometry,
                max_n=5000,
                seed=seed,
                sub_indices=sub_indices_5k,
            )
        )

        bipartite_B = meta.get("bipartite_B", meta.get("B_norm"))
        affinity_graph = meta.get("affinity_graph")
        if bipartite_B is not None and np.asarray(bipartite_B).shape[0] == n_samples:
            native = bipartite_graph_cvis(bipartite_B, labels_arr)
            results.update({f"native_{k_name}": val for k_name, val in native.items()})
        elif affinity_graph is not None and n_samples <= 5000 and affinity_graph.shape[0] == n_samples:
            native = affinity_graph_cvis(affinity_graph, labels_arr, zero_diagonal=True)
            results.update({f"native_{k_name}": val for k_name, val in native.items()})

    if method_key in graph_methods or method_key in density_methods:
        results["dbcv"] = dbcv_score(X_arr, labels_arr, max_n=2000, seed=seed)

    return results
