"""
Invariant Core Consensus Version 3 (ICC-v3):
Regime-Adaptive Unsupervised Multi-Geometry SNN & Bipartite Consensus.

Principled, strictly unsupervised (X and K only), dataset-agnostic,
O(NL)-memory in consensus/anchor operations, and inductive via predict(X_query).

Mathematical Architecture:
1. Unsupervised Regime & Spectral Profiling:
   - Zero-variance feature screening and sparse directional regime detection
     (high zero-fraction with uncentered mean structure -> preserves ray geometry).
   - Memory-safe Truncated SVD (randomized SVD up to N=80k; deterministic
     subsampled covariance + chunked float32 projection for N > 80k) with
     Marchenko-Pastur denoising rank r_sig >= min(K + 4, nc).
   - Occupancy-adjusted winsorized Sarle bimodality omega(a_d) * b_d^{wins}
     filtering zero-variance winsorized columns to form high-D/N signal pools.
2. Multi-Geometry Spectral & Partitioning Bank:
   - Exact sparse CSR Jaccard Shared-Nearest-Neighbor (SNN) spectral eigenspace
     for N <= 3200 (switching cleanly to O(NL) K-scaled k-means++ Anchor
     Bipartite Transfer-Cut when N > 3200) across Euclidean (E), Spherical (S),
     Square-Root Balanced (B), and Equalized/Whitened (U) singular views.
   - Bimodal-pool views (pS, pB, pU, pKM) when D/N > 3 and D >= 400.
   - Low/moderate-D convex, hierarchical subspace, and compact elliptical views
     (tcE, tcS, k-means++, spherical k-means++, subspace CoHiRF, diag/full GMM, Ward).
3. View-Native Internal Selection & Rank-1 Confounder Regularization:
   - Compares ALL candidate views apples-to-apples in each candidate's native
     working representation (Jaccard-SNN modularity + native-space Silhouette +
     between-SS ratio + entropy-equilibrium balance), strictly avoiding spectral
     eigenspace silhouette inflation.
   - Unsupervised binary rank-1 confounder guard: damps solutions aligned with
     unimodal or >25%-variance leading PC spikes when K=2, D/N > 3, D >= 400.
   - Full-genome strong-manifold guard: discounts greedy 15% subset bias when
     the full-genome SNN manifold already achieves modularity >= 0.65.
4. O(N) Proposition-2 Determinacy, O(NL) Bipartite Graph & Inductive Extension:
   - Forms weighted consensus co-association / core-anchor bipartite representation
     B_norm in R^(N x L) with exact O(N) Proposition-2 determinacy stability_,
     K-scaled anchors, Transfer-Cut embedding U_emb_, and inductive predict /
     predict_proba / predict_with_stability.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from scipy.stats import kurtosis, skew
from sklearn.cluster import AgglomerativeClustering, KMeans, kmeans_plusplus
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd

from .aspp import ASPPConfig, AnchorSpacePerturbationProfiler


def _row_l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Safely L2-normalize matrix rows while preserving dtype cleanly."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    one = np.array(1.0, dtype=X.dtype if np.issubdtype(X.dtype, np.floating) else np.float64)
    safe_norms = np.where(norms > eps, norms, one)
    return X / safe_norms


def _fast_kmeans(
    Z: np.ndarray,
    k: int,
    seed: int,
    n_init: int = 10,
    spherical: bool = False,
    max_iter: int = 100,
) -> np.ndarray:
    """Fast k-means++ (Euclidean or spherical) with chunked large-N scaling and duplicate guards."""
    N = Z.shape[0]
    if N <= k:
        return np.arange(N, dtype=np.int64) % max(1, k)
    Z_work = _row_l2_normalize(Z) if spherical else np.asarray(Z)

    if N <= 35000:
        Z_fit = np.asarray(Z_work, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            km = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=n_init,
                max_iter=max_iter,
                random_state=seed,
            )
            return km.fit_predict(Z_fit).astype(np.int64)

    # Large-N O(NDK) chunked Lloyd path starting from deterministic subsampled k-means++
    rng = np.random.default_rng(seed)
    n_seed = min(N, 15000)
    sub_idx = rng.choice(N, size=n_seed, replace=False)
    Z_sub = np.asarray(Z_work[sub_idx], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        km_init = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=max(1, min(3, n_init)),
            max_iter=30,
            random_state=seed,
        )
        km_init.fit(Z_sub)
    centers = km_init.cluster_centers_.copy()
    if spherical:
        centers = _row_l2_normalize(centers)

    D = Z_work.shape[1]
    labels = np.zeros(N, dtype=np.int64)
    chunk = 32768
    for _ in range(10):
        new_sums = np.zeros((k, D), dtype=np.float64)
        new_counts = np.zeros(k, dtype=np.int64)
        c_sq = np.sum(centers**2, axis=1)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            blk = np.asarray(Z_work[s:e], dtype=np.float64)
            if spherical:
                lbl = np.argmax(blk @ centers.T, axis=1)
            else:
                lbl = np.argmin(c_sq[None, :] - 2.0 * (blk @ centers.T), axis=1)
            labels[s:e] = lbl
            for c in range(k):
                m_c = lbl == c
                if np.any(m_c):
                    new_sums[c] += np.sum(blk[m_c], axis=0)
                    new_counts[c] += int(np.sum(m_c))
        for c in range(k):
            if new_counts[c] > 0:
                centers[c] = new_sums[c] / float(new_counts[c])
        if spherical:
            centers = _row_l2_normalize(centers)
    return labels


def _select_kmeans_pp_anchors(
    Z: np.ndarray,
    n_anchors: int,
    seed: int,
    spherical: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select diversified anchor coordinates and indices via k-means++ seeding."""
    N = Z.shape[0]
    m = min(N, max(2, int(n_anchors)))
    Z_work = _row_l2_normalize(Z) if spherical else Z

    if N <= 25000:
        Z_fit = np.asarray(Z_work, dtype=np.float64)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                centers, idx = kmeans_plusplus(Z_fit, n_clusters=m, random_state=seed)
            return centers, idx.astype(np.int64)
        except Exception:
            rng = np.random.default_rng(seed)
            idx = rng.choice(N, size=m, replace=False)
            return Z_fit[idx], idx.astype(np.int64)

    rng = np.random.default_rng(seed)
    cand_n = min(N, max(12000, m * 40))
    cand_idx = rng.choice(N, size=cand_n, replace=False)
    Z_cand = np.asarray(Z_work[cand_idx], dtype=np.float64)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            centers, local_idx = kmeans_plusplus(Z_cand, n_clusters=m, random_state=seed)
        return centers, cand_idx[local_idx].astype(np.int64)
    except Exception:
        pick = rng.choice(cand_n, size=m, replace=False)
        return Z_cand[pick], cand_idx[pick].astype(np.int64)


def _construct_anchor_bipartite(
    Z: np.ndarray,
    anchors: np.ndarray,
    s: int = 5,
    spherical: bool = False,
    chunk_size: int = 8192,
) -> np.ndarray:
    """
    Construct O(NL) adaptive-neighbor sample-to-anchor bipartite graph (Nie et al. TPAMI 2024).
    Automatically stores float32 when N >= 40,000 for strict memory efficiency.
    """
    Z_arr = _row_l2_normalize(Z) if spherical else Z
    A_arr = _row_l2_normalize(anchors) if spherical else anchors
    N = Z_arr.shape[0]
    m = A_arr.shape[0]
    s_eff = max(1, min(s, m - 1)) if m > 1 else 1
    out_dtype = np.float32 if (N >= 40000 or Z_arr.dtype == np.float32) else np.float64
    B = np.zeros((N, m), dtype=out_dtype)

    A64 = np.asarray(A_arr, dtype=np.float64)
    a_sq = np.sum(A64**2, axis=1)

    step = N if N <= 15000 else chunk_size
    for start in range(0, N, step):
        end = min(N, start + step)
        blk = np.asarray(Z_arr[start:end], dtype=np.float64)
        b_sq = np.sum(blk**2, axis=1, keepdims=True)
        dist = np.maximum(0.0, b_sq + a_sq[None, :] - 2.0 * (blk @ A64.T))

        if m > s_eff + 1:
            idx = np.argpartition(dist, s_eff, axis=1)[:, : s_eff + 1]
            sub_dist = np.take_along_axis(dist, idx, axis=1)
            sub_order = np.argsort(sub_dist, axis=1)
            sorted_idx = np.take_along_axis(idx, sub_order, axis=1)
            sorted_dist = np.take_along_axis(sub_dist, sub_order, axis=1)

            d_s1 = sorted_dist[:, s_eff : s_eff + 1]
            d_top = sorted_dist[:, :s_eff]
            denom = s_eff * d_s1 - np.sum(d_top, axis=1, keepdims=True)
            w = np.where(denom > 1e-12, (d_s1 - d_top) / np.maximum(denom, 1e-12), 1.0 / s_eff)
            B_blk = np.zeros((end - start, m), dtype=out_dtype)
            np.put_along_axis(B_blk, sorted_idx[:, :s_eff], w.astype(out_dtype), axis=1)
        else:
            inv_d = 1.0 / (dist + 1e-6)
            B_blk = (inv_d / inv_d.sum(axis=1, keepdims=True)).astype(out_dtype)

        rs = B_blk.sum(axis=1, keepdims=True)
        rs[rs < 1e-12] = 1.0
        B_blk /= rs
        B[start:end] = B_blk
    return B


def _transfer_cut_from_bipartite(
    B: np.ndarray,
    k: int,
    seed: int,
    n_init: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Transfer-Cut spectral embedding and k-means++ partition from bipartite graph B (N x L)."""
    N, L = B.shape
    row_sums = B.sum(axis=1, keepdims=True)
    row_sums[row_sums < 1e-12] = 1.0
    B_norm = B / row_sums

    dc = np.sum(B_norm, axis=0, dtype=np.float64)
    dc_inv_sqrt = 1.0 / np.sqrt(np.fmax(dc, 1e-12))

    if B_norm.dtype == np.float32 and N >= 40000:
        BTB = np.zeros((L, L), dtype=np.float64)
        for s in range(0, N, 32768):
            blk = np.asarray(B_norm[s : min(N, s + 32768)], dtype=np.float64)
            BTB += blk.T @ blk
    else:
        B64 = np.asarray(B_norm, dtype=np.float64)
        BTB = B64.T @ B64

    M_mat = (dc_inv_sqrt[:, None] * BTB) * dc_inv_sqrt[None, :]
    M_mat = 0.5 * (M_mat + M_mat.T)
    evals, evecs = sla.eigh(M_mat)

    k_eff = min(k, L)
    top_idx = np.argsort(evals)[::-1][:k_eff]
    lam = np.fmax(evals[top_idx], 1e-9)
    V_top = evecs[:, top_idx]
    proj = ((dc_inv_sqrt[:, None] * V_top) / np.sqrt(lam)[None, :]).astype(B_norm.dtype, copy=False)

    if B_norm.dtype == np.float32 and N >= 40000:
        U_emb = np.empty((N, k_eff), dtype=np.float32)
        for s in range(0, N, 32768):
            blk = B_norm[s : min(N, s + 32768)] @ proj
            nrms = np.linalg.norm(blk, axis=1, keepdims=True)
            nrms = np.where(nrms > 1e-12, nrms, np.array(1.0, dtype=np.float32))
            U_emb[s : min(N, s + 32768)] = blk / nrms
    else:
        U_emb = _row_l2_normalize(np.asarray(B_norm @ proj, dtype=np.float64))

    ni = n_init if N <= 25000 else min(3, n_init)
    labels = _fast_kmeans(U_emb, k, seed=seed, n_init=ni, spherical=False)
    return labels, U_emb


def _compute_weighted_determinacy(
    partitions: np.ndarray,
    weights: np.ndarray,
    k: int,
) -> np.ndarray:
    """
    Proposition 2 exact linear-time weighted consensus determinacy:
        S_i = sum_{m,m'} alpha_m alpha_{m'} C^{(m,m')}_{pi^{(m)}(i), pi^{(m')}(i)}
    Computed via exact M^2 contingency matrices C^{(m,m')} in O(M^2 (N + K^2))
    time and O(N) auxiliary memory (zero N x N matrix materialization).
    """
    M, N = partitions.shape
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        w = np.ones(M, dtype=np.float64) / float(M)
    else:
        w = w / w_sum

    det = np.zeros(N, dtype=np.float64)
    for m1 in range(M):
        p1 = partitions[m1]
        wm1 = w[m1]
        for m2 in range(m1, M):
            p2 = partitions[m2]
            wm2 = w[m2]
            flat = p1.astype(np.int64) * k + p2.astype(np.int64)
            C = np.bincount(flat, minlength=k * k).reshape(k, k) / float(N)
            contrib = (wm1 * wm2) * C[p1, p2]
            if m1 == m2:
                det += contrib
            else:
                det += 2.0 * contrib
    return np.clip(det, 0.0, 1.0)


def _winsorized_occupancy_bimodality(X: np.ndarray, col_var: np.ndarray) -> np.ndarray:
    """
    Occupancy-adjusted winsorized Sarle bimodality: w_d = omega(a_d) * b_d^{wins}.
    Explicitly guards zero-variance columns before AND after quantile winsorization
    to avoid NaNs propagating into feature ranking.
    """
    N, D = X.shape
    valid = col_var > 1e-12
    out = np.zeros(D, dtype=np.float64)
    if not np.any(valid) or N < 4:
        return out

    Xv = np.asarray(X[:, valid], dtype=np.float64)
    c_min = np.min(Xv, axis=0)
    c_max = np.max(Xv, axis=0)
    c_med = np.median(Xv, axis=0)
    c_rng = np.fmax(c_max - c_min, 1e-12)
    sf = np.maximum(
        np.maximum(np.mean(np.abs(Xv) <= 1e-12, axis=0), np.mean(np.abs(Xv - c_med) <= 1e-5 * c_rng, axis=0)),
        np.maximum(np.mean(Xv <= c_min + 1e-5 * c_rng, axis=0), np.mean(Xv >= c_max - 1e-5 * c_rng, axis=0)),
    )
    occ = np.clip(1.0 - sf, 0.0, 1.0)
    ow = np.where(occ < 0.5, 4.0 * occ * (1.0 - occ), 1.0)

    q_lo = max(0.01, min(0.05, 1.5 / float(max(N, 1))))
    qs = np.quantile(Xv, [q_lo, 1.0 - q_lo], axis=0)
    Xw = np.clip(Xv, qs[0], qs[1])
    vw = np.var(Xw, axis=0) > 1e-12
    bw = np.zeros(Xv.shape[1], dtype=np.float64)
    if np.any(vw):
        Xvw = Xw[:, vw]
        sk = np.nan_to_num(skew(Xvw, axis=0, bias=False), nan=0.0, posinf=0.0, neginf=0.0)
        ku = np.nan_to_num(kurtosis(Xvw, axis=0, bias=False), nan=0.0, posinf=0.0, neginf=0.0)
        fc = 3.0 * ((N - 1) ** 2) / float((N - 2) * (N - 3))
        bw[vw] = np.clip((sk**2 + 1.0) / np.fmax(ku + fc, 1e-5), 0.0, 1.0)

    out[valid] = ow * bw
    return out


def _explained_r2(vec: np.ndarray, lbl: np.ndarray, k: int) -> float:
    """Fraction of variance in 1D vector vec explained by partition lbl."""
    mu = float(np.mean(vec))
    tot = float(np.sum((vec - mu) ** 2))
    if tot <= 1e-12:
        return 0.0
    bet = 0.0
    for c in range(k):
        m = lbl == c
        if np.any(m):
            bet += float(np.sum(m)) * float(np.mean(vec[m]) - mu) ** 2
    return float(np.clip(bet / tot, 0.0, 1.0))


def _between_ss_ratio(Z_work: np.ndarray, lbl: np.ndarray, k: int) -> float:
    """Bounded Calinski-style between-cluster variance fraction B/(W+B) in Z_work."""
    mu = np.mean(Z_work, axis=0)
    tot = float(np.sum((Z_work - mu[None, :]) ** 2))
    if tot <= 1e-12:
        return 0.0
    bet = 0.0
    for c in range(k):
        m = lbl == c
        if np.any(m):
            diff = np.mean(Z_work[m], axis=0) - mu
            bet += float(np.sum(m)) * float(np.sum(diff**2))
    return float(np.clip(bet / tot, 0.0, 1.0))


def _fast_silhouette_safe(X: np.ndarray, labels: np.ndarray, max_n: int = 1800) -> float:
    """Fast view-space Euclidean silhouette with deterministic stratified subsample bound."""
    from sklearn.metrics import silhouette_score

    n = len(labels)
    if len(np.unique(labels)) < 2 or n < 4:
        return 0.0
    if n > max_n:
        idx = np.linspace(0, n - 1, max_n, dtype=int)
        Xs, ls = X[idx], labels[idx]
        if len(np.unique(ls)) < 2:
            return 0.0
    else:
        Xs, ls = X, labels
    try:
        return float(silhouette_score(np.asarray(Xs, dtype=np.float64), ls, metric="euclidean"))
    except Exception:
        return 0.0


def _build_jaccard_snn(Z: np.ndarray, spherical: bool = True, k_nn: int = 15) -> Tuple[sp.csr_matrix, np.ndarray]:
    """Build symmetric CSR Jaccard Shared-Nearest-Neighbor (SNN) similarity graph for N <= 3200."""
    N = Z.shape[0]
    Zw = _row_l2_normalize(Z) if spherical else np.asarray(Z, dtype=np.float64)
    knn = max(2, min(k_nn, N - 1))
    nn = NearestNeighbors(n_neighbors=knn + 1, metric="euclidean").fit(Zw)
    idx = nn.kneighbors(Zw, return_distance=False)[:, 1:]
    rows = np.repeat(np.arange(N), knn)
    cols = idx.ravel()
    A = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(N, N))
    inter = (A @ A.T).tocoo()
    mask = inter.row != inter.col
    r, c, v = inter.row[mask], inter.col[mask], inter.data[mask]
    denom = 2.0 * knn - v
    jac = np.where(denom > 0, v / denom, 0.0)
    W = sp.csr_matrix((jac, (r, c)), shape=(N, N), dtype=np.float64)
    W = 0.5 * (W + W.T)
    W.setdiag(1e-4)
    W.eliminate_zeros()
    return W, Zw


def _modularity_and_equilibrium_balance(W: Optional[sp.csr_matrix], lbl: np.ndarray, k: int) -> Tuple[float, float]:
    """
    Compute sparse graph modularity alongside entropy-equilibrium balance factor.
    Tolerates genuine unequal minority classes (>= 2 samples) while strictly
    down-weighting empty cluster collapse or >92% giant single-cluster collapse.
    """
    n = len(lbl)
    counts = np.bincount(lbl, minlength=k)
    n_nonempty = int(np.sum(counts > 0))
    if n_nonempty < k:
        bal = 0.05 * (n_nonempty / max(1, k))
    else:
        probs = counts / float(max(n, 1))
        max_f = float(np.max(probs))
        nz = probs[probs > 0]
        ent_norm = float(-np.sum(nz * np.log(nz)) / max(np.log(k), 1e-12)) if k > 1 else 1.0
        min_c = int(np.min(counts))
        if max_f > 0.92 and k >= 3:
            bal = 0.20
        elif max_f > 0.96 and k == 2:
            bal = 0.20
        elif min_c == 1 and k <= 4:
            bal = 0.55
        elif min_c == 1 and k > 4:
            bal = 0.78 + 0.22 * ent_norm
        else:
            bal = 0.85 + 0.15 * min(1.0, ent_norm / 0.55)

    if W is None:
        return 0.0, float(bal)
    two_m = float(W.sum())
    if two_m <= 1e-12:
        return 0.0, float(bal)
    deg = np.asarray(W.sum(axis=1)).ravel()
    mod = 0.0
    for c in range(k):
        mask = lbl == c
        if not np.any(mask):
            continue
        idx = np.flatnonzero(mask)
        e_cc = float(W[idx][:, idx].sum())
        a_c = float(deg[idx].sum())
        mod += (e_cc / two_m) - (a_c / two_m) ** 2
    return float(mod), float(bal)


def _score_view_partition(
    Zw: np.ndarray,
    lbl: np.ndarray,
    k: int,
    W_snn: Optional[sp.csr_matrix] = None,
    k_nn: int = 15,
) -> Tuple[float, float, float, float, Optional[sp.csr_matrix]]:
    """Score partition strictly inside candidate working view Zw (no spectral U_emb bias)."""
    N = Zw.shape[0]
    if N <= 3200:
        if W_snn is None:
            W_snn, _ = _build_jaccard_snn(Zw, spherical=False, k_nn=k_nn)
        mod, bal = _modularity_and_equilibrium_balance(W_snn, lbl, k)
        sil = _fast_silhouette_safe(Zw, lbl, max_n=1800)
        r2_b = _between_ss_ratio(Zw, lbl, k)
        return mod, bal, sil, r2_b, W_snn

    n_sub = 1800
    sub_idx = np.linspace(0, N - 1, n_sub, dtype=int)
    Zw_sub = np.asarray(Zw[sub_idx], dtype=np.float64)
    W_sub, _ = _build_jaccard_snn(Zw_sub, spherical=False, k_nn=min(k_nn, n_sub - 1))
    mod_sub, _ = _modularity_and_equilibrium_balance(W_sub, lbl[sub_idx], k)
    _, bal_full = _modularity_and_equilibrium_balance(None, lbl, k)
    sil = _fast_silhouette_safe(Zw_sub, lbl[sub_idx], max_n=n_sub)
    r2_b = _between_ss_ratio(Zw_sub, lbl[sub_idx], k)
    return mod_sub, bal_full, sil, r2_b, None


def _snn_spectral_on_view(
    Z: np.ndarray,
    k: int,
    seed: int,
    spherical: bool = True,
    k_nn: int = 15,
    use_snn_spectral: bool = True,
    use_k_scaled_anchors: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[sp.csr_matrix], np.ndarray]:
    """
    Compute SNN normalized spectral partition for moderate N <= 3200,
    scaling seamlessly to O(NL) k-means++ Anchor Transfer-Cut for N > 3200.
    Returns (labels, working_Z, W_snn_or_None, embedding).
    """
    N = Z.shape[0]
    Zw = _row_l2_normalize(Z) if spherical else Z
    if use_snn_spectral and N <= 3200 and N > k + 2:
        W, Zw_f = _build_jaccard_snn(Zw, spherical=False, k_nn=k_nn)
        deg = np.asarray(W.sum(axis=1)).ravel()
        d_inv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        S_norm = sp.diags(d_inv) @ W @ sp.diags(d_inv)
        n_ev = min(k, N - 2)
        try:
            _, evecs = spla.eigsh(S_norm, k=n_ev, which="LA")
            U_emb = _row_l2_normalize(evecs[:, ::-1])
            if len(np.unique(np.round(U_emb, 7), axis=0)) >= k:
                lbl = _fast_kmeans(U_emb, k, seed=seed, n_init=12, spherical=False)
                return lbl, Zw_f, W, U_emb
        except Exception:
            pass

    L_v = min(N, max(80, 10 * k), 300) if use_k_scaled_anchors else min(N, 40)
    anc, _ = _select_kmeans_pp_anchors(Zw, L_v, seed=seed, spherical=False)
    B = _construct_anchor_bipartite(Zw, anc, s=min(7, max(1, len(anc) - 1)), spherical=False)
    lbl, U_emb = _transfer_cut_from_bipartite(B, k, seed=seed, n_init=10)
    return lbl, Zw, None, U_emb


def _subspace_cohirf_view(Z: np.ndarray, k: int, seed: int) -> Optional[np.ndarray]:
    """Lightweight multi-subspace hierarchical agreement view (inspired by CoHiRF) for N <= 2500."""
    N, D = Z.shape
    if D < 4 or N > 2500 or N <= k + 2:
        return None
    rng = np.random.default_rng(seed + 77)
    d_sub = max(2, min(D, max(3, min(10, int(0.65 * D)))))
    reps = 20
    parts = np.empty((N, reps), dtype=np.int32)
    Z64 = np.asarray(Z, dtype=np.float64)
    for m in range(reps):
        cols = rng.choice(D, size=d_sub, replace=False) if d_sub < D else np.arange(D)
        parts[:, m] = _fast_kmeans(Z64[:, cols], min(k, N), seed=seed + 13 * m, n_init=2, spherical=False)

    co = np.zeros((N, N), dtype=np.float32)
    for m in range(reps):
        p = parts[:, m]
        co += p[:, None] == p[None, :]
    co /= float(reps)
    n_comp, comp_lbl = connected_components((co >= 0.80).astype(np.int32), directed=False)
    if n_comp < k or n_comp > int(0.9 * N):
        return _fast_kmeans(Z64, k, seed=seed, n_init=10, spherical=False)
    centroids = np.array([Z64[comp_lbl == c].mean(axis=0) for c in range(n_comp)], dtype=np.float64)
    km_c = _fast_kmeans(centroids, k, seed=seed, n_init=12, spherical=False)
    return km_c[comp_lbl].astype(np.int64)


def _streaming_col_stats(X: np.ndarray, chunk_size: int = 32768) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute column mean, variance, and zero fraction in streaming chunks without full float64 copy."""
    N, D = X.shape
    sum_c = np.zeros(D, dtype=np.float64)
    sq_c = np.zeros(D, dtype=np.float64)
    nz_zeros = 0
    for s in range(0, N, chunk_size):
        e = min(N, s + chunk_size)
        blk = np.asarray(X[s:e], dtype=np.float64)
        sum_c += np.sum(blk, axis=0)
        sq_c += np.sum(blk**2, axis=0)
        nz_zeros += int(np.sum(np.abs(blk) <= 1e-12))
    mean_c = sum_c / float(max(N, 1))
    var_c = np.maximum(0.0, (sq_c / float(max(N, 1))) - mean_c**2)
    zero_frac = float(nz_zeros / float(max(N * D, 1)))
    return mean_c, var_c, zero_frac


class InvariantCoreConsensusV3:
    """
    Invariant Core Consensus Version 3 (ICC-v3):
    Regime-Adaptive Multi-Geometry SNN & O(NL) Bipartite Consensus.
    """

    def __init__(
        self,
        n_clusters: int = 2,
        n_base_models: int = 12,
        n_anchors: Optional[int] = None,
        core_quantile: float = 0.50,
        random_state: Optional[int] = 42,
        # Principled module ablation toggles for Exp C
        use_bimodal_pool: bool = True,
        use_snn_spectral: bool = True,
        use_balanced_svd: bool = True,
        use_pc1_guard: bool = True,
        use_k_scaled_anchors: bool = True,
        use_consensus_fusion: bool = True,
        **kwargs: Any,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.k = self.n_clusters
        self.n_base_models = int(n_base_models)
        self.M = self.n_base_models
        self.n_anchors = n_anchors
        self.core_quantile = float(core_quantile)
        self.random_state = 42 if random_state is None else int(random_state)

        self.use_bimodal_pool = bool(use_bimodal_pool)
        self.use_snn_spectral = bool(use_snn_spectral)
        self.use_balanced_svd = bool(use_balanced_svd)
        self.use_pc1_guard = bool(use_pc1_guard)
        self.use_k_scaled_anchors = bool(use_k_scaled_anchors)
        self.use_consensus_fusion = bool(use_consensus_fusion)

        # Fitted model state
        self.labels_: Optional[np.ndarray] = None
        self.stability_: Optional[np.ndarray] = None
        self.core_mask_: Optional[np.ndarray] = None
        self.core_indices_: Optional[np.ndarray] = None
        self.anchor_indices_: Optional[np.ndarray] = None
        self.anchor_coords_: Optional[np.ndarray] = None
        self.B_norm_: Optional[np.ndarray] = None
        self.U_emb_: Optional[np.ndarray] = None
        self.feature_scores_: Optional[np.ndarray] = None
        self.selected_features_: Optional[np.ndarray] = None
        self.anchor_centroids_: Optional[np.ndarray] = None
        self.latent_centroids_: Optional[np.ndarray] = None
        self.n_anchors_used_: int = 0
        self.selected_view_: str = "none"
        self.regime_profile_: Dict[str, Any] = {}

        # Inductive projection parameters
        self._D_orig: int = 0
        self._valid_mask: Optional[np.ndarray] = None
        self._win_pool_idx: Optional[np.ndarray] = None
        self._col_mean: Optional[np.ndarray] = None
        self._V_proj: Optional[np.ndarray] = None
        self._s_scale: Optional[np.ndarray] = None
        self._win_spherical: bool = False
        self._win_is_raw_low: bool = False
        self._win_is_convex: bool = False
        self._anchor_zw_coords: Optional[np.ndarray] = None
        self._anchor_soft_targets: Optional[np.ndarray] = None

    def _fit_large_scale_svd(
        self,
        X: np.ndarray,
        valid: np.ndarray,
        col_mean: np.ndarray,
        is_sparse_dir: bool,
        nc: int,
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute memory-safe SVD (subsampled covariance + chunked projection when N > 80,000)."""
        N = X.shape[0]
        D_v = int(np.sum(valid))
        if N <= 80000:
            if is_sparse_dir:
                X_in = np.asarray(X[:, valid], dtype=np.float32 if N >= 40000 else np.float64)
            else:
                if N >= 40000:
                    X_in = np.asarray(X[:, valid], dtype=np.float32) - col_mean.astype(np.float32)[None, :]
                else:
                    X_in = np.asarray(X[:, valid], dtype=np.float64) - col_mean[None, :]
            U, s, Vt = randomized_svd(X_in, n_components=nc, n_iter=3, random_state=seed)
            return np.asarray(U, dtype=np.float32 if N >= 40000 else np.float64), np.asarray(s, dtype=np.float64), np.asarray(Vt.T, dtype=np.float64)

        # N > 80,000 (e.g., covertype 581k, unsw_nb15 2.28M):
        # Estimate right-singular basis Vt from deterministic 60k subsample, then project chunk-wise in float32.
        rng = np.random.default_rng(seed)
        sub_n = min(N, 60000)
        sub_idx = rng.choice(N, size=sub_n, replace=False)
        X_sub = np.asarray(X[sub_idx][:, valid], dtype=np.float64)
        if not is_sparse_dir:
            X_sub = X_sub - col_mean[None, :]
        _, s_sub, Vt = randomized_svd(X_sub, n_components=nc, n_iter=3, random_state=seed)
        s_est = s_sub * np.sqrt(float(N) / float(sub_n))
        V_basis = Vt.T.astype(np.float32)
        s_inv = (1.0 / np.maximum(s_est, 1e-8)).astype(np.float32)
        mean32 = col_mean.astype(np.float32)

        Z_proj = np.empty((N, nc), dtype=np.float32)
        U_out = np.empty((N, nc), dtype=np.float32)
        chunk = 32768
        for start in range(0, N, chunk):
            end = min(N, start + chunk)
            blk = np.asarray(X[start:end][:, valid], dtype=np.float32)
            if not is_sparse_dir:
                blk -= mean32[None, :]
            Z_blk = blk @ V_basis
            Z_proj[start:end] = Z_blk
            U_out[start:end] = Z_blk * s_inv[None, :]
        return U_out, s_est.astype(np.float64), Vt.T.astype(np.float64)

    def _transform_to_working_view(self, X_query: np.ndarray) -> np.ndarray:
        """Transform queries deterministically into the fitted winning working representation."""
        Xq = np.asarray(X_query)
        if self._win_pool_idx is not None:
            X_sub = Xq[:, self._win_pool_idx]
        else:
            X_sub = Xq[:, self._valid_mask]
        if self._win_is_raw_low:
            return np.asarray(X_sub, dtype=np.float64)
        X_c = np.asarray(X_sub, dtype=np.float64)
        if self._col_mean is not None:
            X_c = X_c - self._col_mean[None, :]
        if self._V_proj is not None and self._s_scale is not None:
            Z = (X_c @ self._V_proj) * self._s_scale[None, :]
        else:
            Z = X_c
        return _row_l2_normalize(Z) if self._win_spherical else Z

    def fit(self, X: np.ndarray, y: Any = None) -> "InvariantCoreConsensusV3":
        """Fit strictly unsupervised ICC-v3 clustering model using X and n_clusters only."""
        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError("X must be a 2D array.")
        N, D = X_arr.shape
        self._D_orig = D
        k = self.k

        if N <= k or D == 0:
            self.labels_ = np.arange(N, dtype=np.int64) % max(1, k)
            self.stability_ = np.ones(N, dtype=np.float64)
            self.core_mask_ = np.ones(N, dtype=bool)
            self.core_indices_ = np.arange(N, dtype=np.int64)
            self.feature_scores_ = np.zeros(D, dtype=np.float64)
            self.selected_features_ = np.arange(D, dtype=np.int64)
            return self

        if N >= 40000:
            col_mean_all, col_var, zero_frac = _streaming_col_stats(X_arr)
        else:
            X64 = np.asarray(X_arr, dtype=np.float64)
            col_mean_all = np.mean(X64, axis=0)
            col_var = np.var(X64, axis=0)
            zero_frac = float(np.mean(np.abs(X64) <= 1e-12))

        valid = col_var > 1e-12
        if not np.any(valid):
            valid = np.ones(D, dtype=bool)
        self._valid_mask = valid
        D_eff = int(np.sum(valid))
        cv_v = col_var[valid]
        cm_v = col_mean_all[valid]

        is_sp = (zero_frac >= 0.50) and (
            float(np.median(np.abs(cm_v))) > 1e-4 or float(np.mean(np.abs(cm_v))) > 1e-3
        )
        nc = min(80 if is_sp else 44, max(2, N - 1), D_eff)
        U, s, V_full = self._fit_large_scale_svd(X_arr, valid, cm_v, is_sp, nc, self.random_state)

        cv_ref = float(np.mean(cv_v)) if is_sp else float(np.median(cv_v))
        mp_thresh = np.sqrt(max(cv_ref, 1e-12)) * (np.sqrt(N) + np.sqrt(D_eff))
        r_mp = int(np.sum(s > mp_thresh))
        r_sig = max(min(k + 4, nc), min(r_mp, nc))
        r_sig = min(r_sig, U.shape[1])

        d_over_n = float(D) / float(max(1, N))
        self.regime_profile_ = {
            "N": N,
            "D": D,
            "D_eff": D_eff,
            "K": k,
            "D_over_N": d_over_n,
            "zero_fraction": zero_frac,
            "sparse_directional": is_sp,
            "r_mp": r_mp,
            "r_sig": r_sig,
        }

        # Default feature importance scores (updated cleanly if bimodal pool computed)
        f_scores = np.zeros(D, dtype=np.float64)
        f_scores[valid] = np.sqrt(np.maximum(cv_v, 0.0))

        # ------------------------------------------------------------------
        # Sparse Directional Regime (e.g., TF-IDF document bags)
        # ------------------------------------------------------------------
        if is_sp:
            s_scales = s[: U.shape[1]]
            Z_sph = _row_l2_normalize(U * s_scales[None, :].astype(U.dtype, copy=False))
            L_v = self.n_anchors if self.n_anchors is not None else (
                min(N, max(80, 10 * k), 320) if self.use_k_scaled_anchors else min(N, 40)
            )
            anc_coords, anc_idx = _select_kmeans_pp_anchors(Z_sph, L_v, seed=self.random_state, spherical=False)
            B_norm = _construct_anchor_bipartite(Z_sph, anc_coords, s=min(7, max(1, len(anc_coords) - 1)), spherical=False)
            lbl, U_emb = _transfer_cut_from_bipartite(B_norm, k, seed=self.random_state, n_init=12)

            # Fast O(N) Proposition-2 determinacy over anchor-perturbed partitions in sparse manifold
            parts_sp = [lbl]
            n_sp_pert = 4 if N <= 30000 else 2
            for m in range(n_sp_pert):
                rng_sp = np.random.default_rng(self.random_state + 41 * (m + 1))
                sub_cols = rng_sp.choice(Z_sph.shape[1], size=max(min(k + 2, Z_sph.shape[1]), int(0.85 * Z_sph.shape[1])), replace=False)
                Zm_sp = _row_l2_normalize(Z_sph[:, sub_cols])
                anc_m, _ = _select_kmeans_pp_anchors(Zm_sp, min(L_v, max(k + 2, N)), seed=self.random_state + 41 * (m + 1), spherical=False)
                Bm = _construct_anchor_bipartite(Zm_sp, anc_m, s=min(7, max(1, len(anc_m) - 1)), spherical=False)
                lm, _ = _transfer_cut_from_bipartite(Bm, k, seed=self.random_state + 41 * (m + 1), n_init=3)
                parts_sp.append(lm)
            w_sp = np.ones(len(parts_sp), dtype=np.float64)
            w_sp[0] = 2.0
            det_sp = _compute_weighted_determinacy(np.asarray(parts_sp, dtype=np.int32), w_sp, k)
            q_thr_sp = np.quantile(det_sp, max(0.0, min(1.0, 1.0 - self.core_quantile)))
            core_sp = det_sp >= q_thr_sp
            if np.sum(core_sp) < max(k * 2, 8):
                core_sp = np.ones(N, dtype=bool)

            self.labels_ = lbl
            self.stability_ = det_sp
            self.core_mask_ = core_sp
            self.core_indices_ = np.flatnonzero(core_sp)
            self.U_emb_ = U_emb
            self.B_norm_ = B_norm
            self.anchor_indices_ = anc_idx
            self.anchor_coords_ = anc_coords
            self.n_anchors_used_ = int(B_norm.shape[1])
            self.selected_view_ = "spTC"
            self.feature_scores_ = f_scores
            self.selected_features_ = np.argsort(f_scores)[-max(k, min(D, int(0.25 * D))) :]
            self._win_pool_idx = None
            self._col_mean = None
            self._V_proj = V_full[:, : U.shape[1]]
            self._s_scale = np.ones(U.shape[1], dtype=np.float64)
            self._win_spherical = True
            self._win_is_raw_low = False
            self._win_is_convex = False
            self._finalize_core_and_centroids(X_arr, Z_sph, lbl, k)
            return self

        # ------------------------------------------------------------------
        # Dense / Multi-Domain Manifold + Partitioning Regime
        # ------------------------------------------------------------------
        tot_e = float(np.sum(cv_v) * N + 1e-12)
        ev = (s[: min(3, len(s))] ** 2) / tot_e
        n_pc_chk = min(2, U.shape[1])
        U_chk = np.asarray(U[: min(N, 15000), :n_pc_chk], dtype=np.float64)
        bc_pcs = _winsorized_occupancy_bimodality(U_chk, np.var(U_chk, axis=0))

        conf_pcs: List[int] = []
        if self.use_pc1_guard and k == 2 and d_over_n > 3.0 and D >= 400:
            for j in range(len(bc_pcs)):
                if (bc_pcs[j] < 0.54 and ev[j] > 0.10) or (j == 0 and ev[j] > 0.25):
                    conf_pcs.append(j)

        knn_ad = min(N - 1, max(12, min(20, int(np.sqrt(float(N) / float(max(k, 2)))) + 5)))

        s_r = s[:r_sig]
        V_r = V_full[:, :r_sig]
        U_r = np.asarray(U[:, :r_sig], dtype=np.float32 if N >= 40000 else np.float64)
        Z_e = U_r * s_r[None, :].astype(U_r.dtype, copy=False)
        Z_b = U_r * np.sqrt(np.maximum(s_r, 1e-8))[None, :].astype(U_r.dtype, copy=False)
        Z_u = U_r

        cands: List[Dict[str, Any]] = []
        full_mods: List[float] = []

        def _compute_q(
            lbl: np.ndarray,
            Zw: np.ndarray,
            W_snn: Optional[sp.csr_matrix],
            linear_spike: bool = False,
            is_subset: bool = False,
            full_strong: bool = False,
        ) -> Tuple[float, float]:
            mod, bal, sil, r2_b, _ = _score_view_partition(Zw, lbl, k, W_snn=W_snn, k_nn=knn_ad)
            q = (0.55 * mod + 0.30 * max(0.0, sil) + 0.15 * r2_b) * bal if bal > 0 else -10.0
            if len(conf_pcs) > 0:
                r2_c = max(_explained_r2(U[: N, j], lbl, k) for j in conf_pcs)
                if r2_c > 0.08:
                    q *= float(np.exp(-2.4 * (r2_c - 0.08)))
            if self.use_pc1_guard and (k == 2) and (d_over_n > 3.0) and (len(ev) > 0 and ev[0] > 0.25) and linear_spike:
                q *= 0.85
            if is_subset and full_strong:
                q *= 0.84
            return float(q), float(mod)

        def _register(
            name: str,
            lbl: np.ndarray,
            Zw: np.ndarray,
            W_snn: Optional[sp.csr_matrix],
            U_emb_c: Optional[np.ndarray],
            spherical: bool,
            pool_idx: Optional[np.ndarray],
            col_m: Optional[np.ndarray],
            V_p: Optional[np.ndarray],
            s_sc: Optional[np.ndarray],
            is_raw_low: bool,
            linear_spike: bool = False,
            is_subset: bool = False,
            full_strong: bool = False,
        ) -> None:
            q, mod = _compute_q(lbl, Zw, W_snn, linear_spike=linear_spike, is_subset=is_subset, full_strong=full_strong)
            if not is_subset:
                full_mods.append(mod)
            cands.append(
                {
                    "name": name,
                    "lbl": lbl,
                    "q": q,
                    "Zw": Zw,
                    "W_snn": W_snn,
                    "U_emb": U_emb_c,
                    "spherical": spherical,
                    "pool_idx": pool_idx,
                    "col_mean": col_m,
                    "V_proj": V_p,
                    "s_scale": s_sc,
                    "is_raw_low": is_raw_low,
                    "linear_spike": linear_spike,
                    "is_subset": is_subset,
                    "full_strong": full_strong,
                }
            )

        # 1. Core SVD Spectral Geometry Bank
        svd_views: List[Tuple[str, np.ndarray, bool, bool, np.ndarray]] = [
            ("E", Z_e, False, True, np.ones(r_sig, dtype=np.float64)),
            ("S", Z_e, True, True, np.ones(r_sig, dtype=np.float64)),
        ]
        if self.use_balanced_svd:
            svd_views.extend(
                [
                    ("B", Z_b, True, False, 1.0 / np.sqrt(np.maximum(s_r, 1e-8))),
                    ("U", Z_u, True, False, 1.0 / np.maximum(s_r, 1e-8)),
                ]
            )

        W_eucl = None
        for nm, Zv, sph, lsp, s_sc in svd_views:
            lbl, Zw, W_tmp, U_emb_tmp = _snn_spectral_on_view(
                Zv, k, self.random_state, spherical=sph, k_nn=knn_ad,
                use_snn_spectral=self.use_snn_spectral,
                use_k_scaled_anchors=self.use_k_scaled_anchors,
            )
            if nm == "E":
                W_eucl = W_tmp
            _register(nm, lbl, Zw, W_tmp, U_emb_tmp, sph, None, cm_v, V_r, s_sc, False, linear_spike=lsp)

        full_strong = (len(full_mods) > 0 and max(full_mods) >= 0.65)

        # 2. High-D/N Bimodal Subspace Pool OR Low/Mod-D Multi-Geometry Views
        if self.use_bimodal_pool and d_over_n > 3.0 and D >= 400:
            X64_full = np.asarray(X_arr, dtype=np.float64)
            bc = _winsorized_occupancy_bimodality(X64_full, col_var)
            f_scores = bc
            n_pool = max(k, min(D, int(0.15 * D)))
            pool_idx = np.argsort(bc)[-n_pool:]
            Xp = X64_full[:, pool_idx]
            mean_p = np.mean(Xp, axis=0)
            ncp = min(30, max(2, N - 1), len(pool_idx))
            Up, sp_v, Vtp = randomized_svd((Xp - mean_p[None, :]), n_components=ncp, n_iter=3, random_state=self.random_state)
            rp = min(r_sig, Up.shape[1])
            Vp = Vtp.T[:, :rp]
            sp_r = sp_v[:rp]
            Zp_e = Up[:, :rp] * sp_r[None, :]
            Zp_b = Up[:, :rp] * np.sqrt(np.maximum(sp_r, 1e-8))[None, :]
            Zp_u = Up[:, :rp]

            bim_views: List[Tuple[str, np.ndarray, bool, np.ndarray]] = [
                ("pS", Zp_e, True, np.ones(rp, dtype=np.float64)),
            ]
            if self.use_balanced_svd:
                bim_views.extend(
                    [
                        ("pB", Zp_b, False, 1.0 / np.sqrt(np.maximum(sp_r, 1e-8))),
                        ("pU", Zp_u, False, 1.0 / np.maximum(sp_r, 1e-8)),
                    ]
                )
            W_p, Z_p_b_ref, U_p_b_ref = None, _row_l2_normalize(Zp_b), None
            for nm, Zv, lsp, s_sc in bim_views:
                lbl, Zw, Wt, Ut = _snn_spectral_on_view(
                    Zv, k, self.random_state, spherical=True, k_nn=knn_ad,
                    use_snn_spectral=self.use_snn_spectral,
                    use_k_scaled_anchors=self.use_k_scaled_anchors,
                )
                if nm == "pB":
                    W_p, U_p_b_ref = Wt, Ut
                _register(nm, lbl, Zw, Wt, Ut, True, pool_idx, mean_p, Vp, s_sc, False, linear_spike=lsp, is_subset=True, full_strong=full_strong)

            if W_p is None and N <= 3200:
                W_p, _ = _build_jaccard_snn(Z_p_b_ref, spherical=False, k_nn=knn_ad)
            pkm = _fast_kmeans(Z_p_b_ref, k, seed=self.random_state, n_init=12, spherical=False)
            _register(
                "pKM", pkm, Z_p_b_ref, W_p, U_p_b_ref, True, pool_idx, mean_p, Vp,
                1.0 / np.sqrt(np.maximum(sp_r, 1e-8)), False, is_subset=True, full_strong=full_strong
            )
            self.selected_features_ = pool_idx.astype(np.int64)
        else:
            use_raw_low = (D_eff <= 80 and N <= 35000)
            Z_low = np.asarray(X_arr[:, valid], dtype=np.float64) if use_raw_low else Z_e
            V_low = None if use_raw_low else V_r
            cm_low = None if use_raw_low else cm_v
            s_low = None if use_raw_low else np.ones(r_sig, dtype=np.float64)
            W_low = (
                W_eucl
                if not use_raw_low
                else (_build_jaccard_snn(Z_low, spherical=False, k_nn=knn_ad)[0] if N <= 3200 else None)
            )
            L_v = self.n_anchors if self.n_anchors is not None else (
                min(N, max(80, 10 * k), 280) if self.use_k_scaled_anchors else min(N, 40)
            )

            for nm, Zb, sph, Vp, cmp, sc, rawf, Wc in [
                ("tcE", Z_low, False, V_low, cm_low, s_low, use_raw_low, W_low),
                ("tcS", Z_e, True, V_r, cm_v, np.ones(r_sig, dtype=np.float64), False, None),
            ]:
                Zw = _row_l2_normalize(Zb) if sph else Zb
                anc, _ = _select_kmeans_pp_anchors(Zw, L_v, seed=self.random_state, spherical=False)
                B_tc = _construct_anchor_bipartite(Zw, anc, s=min(5, max(1, len(anc) - 1)), spherical=False)
                lbl, U_emb_tc = _transfer_cut_from_bipartite(B_tc, k, seed=self.random_state, n_init=10)
                W_use = Wc if Wc is not None else (_build_jaccard_snn(Zw, spherical=False, k_nn=knn_ad)[0] if N <= 3200 else None)
                _register(nm, lbl, Zw, W_use, U_emb_tc, sph, None, cmp, Vp, sc, rawf)

            km_lbl = _fast_kmeans(Z_low, k, seed=self.random_state, n_init=12, spherical=False)
            _register("KM", km_lbl, Z_low, W_low, None, False, None, cm_low, V_low, s_low, use_raw_low)

            Zw_s = _row_l2_normalize(Z_e)
            kms_lbl = _fast_kmeans(Zw_s, k, seed=self.random_state, n_init=12, spherical=False)
            W_s = _build_jaccard_snn(Zw_s, spherical=False, k_nn=knn_ad)[0] if N <= 3200 else None
            _register("KMs", kms_lbl, Zw_s, W_s, None, True, None, cm_v, V_r, np.ones(r_sig, dtype=np.float64), False)

            coh_lbl = _subspace_cohirf_view(Z_low, k, seed=self.random_state)
            if coh_lbl is not None:
                _register("CoH", coh_lbl, Z_low, W_low, None, False, None, cm_low, V_low, s_low, use_raw_low)

            if N <= 3000 and Z_low.shape[1] <= 64:
                try:
                    cov_type = "full" if (N >= 5 * Z_low.shape[1] and Z_low.shape[1] <= 30) else "diag"
                    gmm_lbl = GaussianMixture(
                        n_components=k, covariance_type=cov_type, n_init=4, random_state=self.random_state, reg_covar=1e-4
                    ).fit_predict(Z_low)
                    _register("GMM", gmm_lbl, Z_low, W_low, None, False, None, cm_low, V_low, s_low, use_raw_low)
                except Exception:
                    pass
                if N <= 1200:
                    try:
                        w_lbl = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z_low)
                        _register("Ward", w_lbl, Z_low, W_low, None, False, None, cm_low, V_low, s_low, use_raw_low)
                    except Exception:
                        pass

            self.selected_features_ = np.argsort(f_scores)[-max(k, min(D, int(0.25 * D))) :]

        self.feature_scores_ = f_scores

        # Select winning candidate by view-native quality score
        win = max(cands, key=lambda c: c["q"])
        best_lbl = win["lbl"]
        Zw_w = win["Zw"]
        W_w = win["W_snn"]

        # Store fitted view transform for inductive prediction
        self._win_pool_idx = win["pool_idx"]
        self._col_mean = win["col_mean"]
        self._V_proj = win["V_proj"]
        self._s_scale = win["s_scale"]
        self._win_spherical = win["spherical"]
        self._win_is_raw_low = win["is_raw_low"]
        self._win_is_convex = win["name"] in ("KM", "KMs", "pKM", "GMM", "Ward", "CoH")

        # ------------------------------------------------------------------
        # Stage 3: Coherent HBGF Bipartite Consensus & O(NL) Core-Anchor Graph
        # ------------------------------------------------------------------
        top_q = win["q"]
        parts_list = [best_lbl]
        weights_list = [2.0]
        for c in cands:
            if c["name"] != win["name"] and c["q"] >= 0.90 * top_q and c["q"] > 0:
                parts_list.append(c["lbl"])
                weights_list.append(float(max(0.1, c["q"] / max(top_q, 1e-12))))

        # Ensure ensemble has >= 3 partitions by adding deterministic within-view anchor perturbations if needed
        if len(parts_list) == 1 and self.use_consensus_fusion:
            rng_p = np.random.default_rng(self.random_state)
            L_p = min(N, max(48, 6 * k), 200)
            r_w = Zw_w.shape[1]
            for m in range(min(4, max(2, self.M // 3))):
                if r_w >= max(4, min(k + 2, r_w)):
                    cols = rng_p.choice(r_w, size=max(min(k + 1, r_w), int(np.ceil(0.85 * r_w))), replace=False)
                    Zm = _row_l2_normalize(Zw_w[:, cols]) if win["spherical"] else Zw_w[:, cols]
                else:
                    Zm = Zw_w
                if N <= 35000:
                    anc_p, _ = _select_kmeans_pp_anchors(Zm, min(L_p, max(k + 2, int(0.8 * N))), seed=self.random_state + 37 * (m + 1), spherical=False)
                    Bp = _construct_anchor_bipartite(Zm, anc_p, s=min(5, max(1, len(anc_p) - 1)), spherical=False)
                    lp, _ = _transfer_cut_from_bipartite(Bp, k, seed=self.random_state + 37 * (m + 1), n_init=3)
                else:
                    lp = _fast_kmeans(Zm, k, seed=self.random_state + 37 * (m + 1), n_init=2, spherical=False)
                parts_list.append(lp)
                weights_list.append(0.5)

        P_mat = np.asarray(parts_list, dtype=np.int32)
        W_vec = np.asarray(weights_list, dtype=np.float64)
        det = _compute_weighted_determinacy(P_mat, W_vec, k)
        self.stability_ = det

        q_thr = np.quantile(det, max(0.0, min(1.0, 1.0 - self.core_quantile)))
        core_mask = det >= q_thr
        if np.sum(core_mask) < max(k * 2, 8):
            core_mask = np.ones(N, dtype=bool)
        self.core_mask_ = core_mask
        self.core_indices_ = np.flatnonzero(core_mask)

        # Build HBGF bipartite ensemble consensus when coherent diversity improves internal score
        lbl_final = best_lbl
        chosen_name = win["name"]
        if self.use_consensus_fusion and len(parts_list) >= 2 and any(not np.array_equal(p, best_lbl) for p in parts_list[1:]):
            out_dt = np.float32 if N >= 40000 else np.float64
            H_cols = []
            for p, w in zip(P_mat, W_vec):
                H = np.zeros((N, k), dtype=out_dt)
                H[np.arange(N), p % k] = out_dt(w)
                H_cols.append(H)
            B_cons = np.hstack(H_cols)
            lbl_cons, U_cons = _transfer_cut_from_bipartite(B_cons, k, seed=self.random_state, n_init=8)
            q_cons, _ = _compute_q(
                lbl_cons, Zw_w, W_w,
                linear_spike=win["linear_spike"],
                is_subset=win["is_subset"],
                full_strong=win["full_strong"],
            )
            if q_cons > top_q * 1.005:
                lbl_final = lbl_cons
                chosen_name = f"{win['name']}+C"
                self.U_emb_ = U_cons
                self.B_norm_ = B_cons / np.maximum(B_cons.sum(axis=1, keepdims=True), 1e-12)
                self.anchor_indices_ = np.arange(B_cons.shape[1], dtype=np.int64)
                self.anchor_coords_ = None
                self.n_anchors_used_ = int(B_cons.shape[1])

        if self.B_norm_ is None:
            # Construct certified O(NL) K-scaled anchor bipartite representation in the winning manifold
            L_final = self.n_anchors if self.n_anchors is not None else (
                min(N, max(64, 8 * k), 320) if self.use_k_scaled_anchors else min(N, 40)
            )
            feat_src = win["U_emb"] if win["U_emb"] is not None else Zw_w
            anc_coords, anc_local = _select_kmeans_pp_anchors(feat_src[core_mask], min(L_final, int(np.sum(core_mask))), seed=self.random_state, spherical=False)
            B_raw = _construct_anchor_bipartite(feat_src, anc_coords, s=min(5, max(1, len(anc_coords) - 1)), spherical=False)
            self.B_norm_ = B_raw / np.maximum(B_raw.sum(axis=1, keepdims=True), 1e-12)
            self.anchor_indices_ = self.core_indices_[anc_local] if len(anc_local) <= len(self.core_indices_) else anc_local
            self.anchor_coords_ = anc_coords
            self.n_anchors_used_ = int(B_raw.shape[1])
            if win["U_emb"] is not None:
                self.U_emb_ = win["U_emb"]
            else:
                _, self.U_emb_ = _transfer_cut_from_bipartite(self.B_norm_, k, seed=self.random_state, n_init=6)

        self.labels_ = lbl_final.astype(np.int64)
        self.selected_view_ = chosen_name
        self._finalize_core_and_centroids(X_arr, Zw_w, self.labels_, k)
        return self

    def _finalize_core_and_centroids(self, X_orig: np.ndarray, Zw: np.ndarray, labels: np.ndarray, k: int) -> None:
        """Compute latent view centroids and ambient weighted centroids for inductive inference."""
        N, D = X_orig.shape
        r = Zw.shape[1]
        weights = self.stability_ if (self.stability_ is not None and len(self.stability_) == N) else np.ones(N, dtype=np.float64)

        latent_c = np.zeros((k, r), dtype=np.float64)
        ambient_c = np.zeros((k, D), dtype=np.float64)
        mean_zw = np.mean(Zw, axis=0, dtype=np.float64)
        mean_amb = np.mean(X_orig[: min(N, 20000)], axis=0, dtype=np.float64) if N >= 40000 else np.mean(X_orig, axis=0, dtype=np.float64)

        for c in range(k):
            mask = labels == c
            if np.any(mask):
                wc = weights[mask][:, None]
                wsum = float(np.sum(wc))
                if wsum > 1e-12:
                    latent_c[c] = np.sum(np.asarray(Zw[mask], dtype=np.float64) * wc, axis=0) / wsum
                    if N >= 40000:
                        idx_c = np.flatnonzero(mask)
                        if len(idx_c) > 20000:
                            idx_c = idx_c[:20000]
                        ambient_c[c] = np.mean(X_orig[idx_c], axis=0, dtype=np.float64)
                    else:
                        ambient_c[c] = np.sum(np.asarray(X_orig[mask], dtype=np.float64) * wc, axis=0) / wsum
                    continue
            latent_c[c] = mean_zw
            ambient_c[c] = mean_amb

        if self._win_spherical:
            latent_c = _row_l2_normalize(latent_c)
        self.latent_centroids_ = latent_c
        self.anchor_centroids_ = ambient_c

        # Inductive Nyström anchor-interpolation table in winning working coordinates Zw
        L_ind = min(N, max(80, 16 * k), 512)
        fit_mask = self.core_mask_ if (self.core_mask_ is not None and int(np.sum(self.core_mask_)) >= L_ind) else np.ones(N, dtype=bool)
        anc_zw, _ = _select_kmeans_pp_anchors(Zw[fit_mask], min(L_ind, int(np.sum(fit_mask))), seed=self.random_state, spherical=False)
        B_zw = _construct_anchor_bipartite(Zw, anc_zw, s=min(2, max(1, len(anc_zw) - 1)), spherical=False)
        Y_onehot = np.zeros((N, k), dtype=np.float64)
        Y_onehot[np.arange(N), labels % k] = weights
        num = B_zw.T @ Y_onehot
        den = np.sum(num, axis=1, keepdims=True)
        # Fallback to global cluster prior for any zero-weight anchor
        prior = np.bincount(labels, minlength=k).astype(np.float64)[None, :] / float(max(N, 1))
        self._anchor_zw_coords = np.asarray(anc_zw, dtype=np.float64)
        self._anchor_soft_targets = np.where(den > 1e-12, num / np.maximum(den, 1e-12), prior)

    def fit_predict(self, X: np.ndarray, y: Any = None) -> np.ndarray:
        self.fit(X, y=y)
        assert self.labels_ is not None
        return self.labels_

    def transform(self, X_query: np.ndarray) -> np.ndarray:
        """Project out-of-sample queries into fitted normalized working representation."""
        if self.latent_centroids_ is None:
            raise RuntimeError("Model must be fitted before transform().")
        return self._transform_to_working_view(X_query)

    def predict_proba(self, X_query: np.ndarray) -> np.ndarray:
        """Compute inductive soft cluster posterior probabilities in the fitted working view."""
        if self.latent_centroids_ is None:
            raise RuntimeError("Model must be fitted before predict_proba().")
        Z_q = np.asarray(self._transform_to_working_view(X_query), dtype=np.float64)
        if (not self._win_is_convex) and (self._anchor_zw_coords is not None) and (self._anchor_soft_targets is not None):
            B_q = _construct_anchor_bipartite(
                Z_q,
                self._anchor_zw_coords,
                s=min(2, max(1, len(self._anchor_zw_coords) - 1)),
                spherical=False,
            )
            probs = B_q @ self._anchor_soft_targets
            row_s = np.sum(probs, axis=1, keepdims=True)
            return np.where(row_s > 1e-12, probs / np.maximum(row_s, 1e-12), 1.0 / float(self.k))

        C = self.latent_centroids_
        if self._win_spherical:
            sim = Z_q @ C.T
            scale = 8.0
            logits = scale * (sim - np.max(sim, axis=1, keepdims=True))
        else:
            z_sq = np.sum(Z_q**2, axis=1, keepdims=True)
            c_sq = np.sum(C**2, axis=1)[None, :]
            dists = np.maximum(0.0, z_sq + c_sq - 2.0 * (Z_q @ C.T))
            med = float(np.median(dists))
            scale = 1.0 / max(med, 1e-6)
            logits = -scale * (dists - np.min(dists, axis=1, keepdims=True))
        exp_l = np.exp(np.clip(logits, -50.0, 50.0))
        return exp_l / np.maximum(np.sum(exp_l, axis=1, keepdims=True), 1e-12)

    def predict(self, X_query: np.ndarray) -> np.ndarray:
        """Inductive hard cluster assignment for out-of-sample queries."""
        probs = self.predict_proba(X_query)
        return np.argmax(probs, axis=1).astype(np.int64)

    def predict_with_stability(self, X_query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Inductive cluster predictions paired with normalized posterior confidence (max p_c)."""
        probs = self.predict_proba(X_query)
        labels = np.argmax(probs, axis=1).astype(np.int64)
        conf = np.max(probs, axis=1).astype(np.float64)
        return labels, conf

    def profile_perturbations(self, X: np.ndarray, seed: Optional[int] = None) -> Any:
        """Profile anchor-space perturbation stability using ASPP over fitted features."""
        Z = self._transform_to_working_view(X)
        profiler = AnchorSpacePerturbationProfiler(ASPPConfig(n_clusters=self.k))
        return profiler.fit(Z, seed=self.random_state if seed is None else int(seed))


RABC = InvariantCoreConsensusV3
ICC_v3 = InvariantCoreConsensusV3
__all__ = ["RABC", "InvariantCoreConsensusV3", "ICC_v3"]
