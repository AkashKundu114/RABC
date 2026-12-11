"""
Statistical hypothesis testing, effect sizes, and multi-algorithm comparison tests.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats


def hodges_lehmann_estimator(diffs: np.ndarray, alpha: float = 0.05) -> Tuple[float, Tuple[float, float]]:
    """
    Computes Hodges-Lehmann pseudomedian estimator and asymptotic (1 - alpha) CI.
    """
    diffs = np.asarray(diffs, dtype=np.float64)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    if n == 0:
        return 0.0, (0.0, 0.0)

    i_idx, j_idx = np.triu_indices(n)
    walsh = np.sort(0.5 * (diffs[i_idx] + diffs[j_idx]))
    estimate = float(np.median(walsh))

    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    nw = len(walsh)
    sigma_w = float(np.sqrt(n * (n + 1) * (2 * n + 1) / 24))
    k_lower = max(int(np.floor(0.5 * nw - z_crit * sigma_w)), 0)
    k_upper = min(int(np.ceil(0.5 * nw + z_crit * sigma_w)) - 1, nw - 1)

    ci_lower = float(walsh[k_lower])
    ci_upper = float(walsh[k_upper])
    return estimate, (ci_lower, ci_upper)


def tost_equivalence_test(
    diffs: np.ndarray,
    margin: float = 0.02,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Executes Two One-Sided Tests (TOST) for operational equivalence within [-margin, +margin].
    """
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    if n < 2:
        return {
            "p_tost": 1.0,
            "hl_estimate": float(np.mean(diffs)) if n == 1 else 0.0,
            "ci_90_lower": -margin,
            "ci_90_upper": margin,
            "decision": "INCONCLUSIVE",
            "margin": margin,
        }

    diffs_lower = diffs - (-margin)
    try:
        res_lower = stats.wilcoxon(diffs_lower, alternative="greater")
        p1 = float(res_lower.pvalue)
    except Exception:
        p1 = 1.0

    diffs_upper = diffs - (+margin)
    try:
        res_upper = stats.wilcoxon(diffs_upper, alternative="less")
        p2 = float(res_upper.pvalue)
    except Exception:
        p2 = 1.0

    p_tost = max(p1, p2)

    z_crit = float(stats.norm.ppf(1 - alpha))
    walsh_list: List[float] = []
    for i in range(n):
        for j in range(i, n):
            walsh_list.append(float(0.5 * (diffs[i] + diffs[j])))
    walsh = np.sort(np.asarray(walsh_list, dtype=np.float64))
    nw = len(walsh)
    sigma_w = float(np.sqrt(n * (n + 1) * (2 * n + 1) / 24))
    k_lower = max(int(np.floor(0.5 * nw - z_crit * sigma_w)), 0)
    k_upper = min(int(np.ceil(0.5 * nw + z_crit * sigma_w)) - 1, nw - 1)

    ci_90_lower = float(walsh[k_lower])
    ci_90_upper = float(walsh[k_upper])
    hl_estimate = float(np.median(walsh))

    if ci_90_lower > -margin and ci_90_upper < margin:
        decision = "EQUIVALENT"
    elif ci_90_upper < -margin or ci_90_lower > margin:
        decision = "NON_EQUIVALENT"
    else:
        decision = "INCONCLUSIVE"

    return {
        "p_tost": p_tost,
        "hl_estimate": hl_estimate,
        "ci_90_lower": ci_90_lower,
        "ci_90_upper": ci_90_upper,
        "decision": decision,
        "margin": margin,
    }


def friedman_test(*args: np.ndarray) -> Dict[str, float]:
    """
    Computes the Friedman non-parametric two-way ANOVA by ranks.
    """
    res = stats.friedmanchisquare(*args)
    return {"statistic": float(res.statistic), "pvalue": float(res.pvalue)}


def nemenyi_critical_distance(k: int, n: int, alpha: float = 0.05) -> float:
    """
    Computes the exact Nemenyi post-hoc critical distance for comparing mean ranks
    of `k` classifiers across `n` datasets using the Studentized range distribution
    q_alpha = Q(1 - alpha; k, inf) / sqrt(2) (Demsar, JMLR 2006).
    """
    if k < 2:
        raise ValueError(f"k must be >= 2 for Nemenyi critical distance, got {k}")
    if n < 1:
        raise ValueError(f"n must be >= 1 for Nemenyi critical distance, got {n}")
    q_alpha = float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0))
    return float(q_alpha * np.sqrt(k * (k + 1) / (6.0 * n)))


def wilcoxon_signed_rank_test(x: np.ndarray, y: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Computes Wilcoxon signed-rank test for paired samples or one sample vs zero.
    """
    x = np.asarray(x, dtype=np.float64)
    if y is not None:
        y = np.asarray(y, dtype=np.float64)
        d = x - y
    else:
        d = x
    d_nonzero = d[d != 0]
    if len(d_nonzero) == 0:
        return {"statistic": 0.0, "pvalue": 1.0}
    res = stats.wilcoxon(d_nonzero)
    return {"statistic": float(res.statistic), "pvalue": float(res.pvalue)}


def bonferroni_correction(p_values: np.ndarray) -> np.ndarray:
    """
    Applies Bonferroni multiple testing correction, capping adjusted p-values at 1.0.
    """
    p_arr = np.asarray(p_values, dtype=np.float64)
    m = len(p_arr)
    return np.minimum(p_arr * m, 1.0)


def holm_correction(p_values: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    """
    Applies step-down Holm-Bonferroni multiple testing correction, capping at 1.0.
    Preserves NaN positions without altering valid comparisons.
    """
    p_arr = np.asarray(p_values, dtype=np.float64)
    if p_arr.size == 0:
        return p_arr.copy()

    adjusted = np.full_like(p_arr, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(p_arr)
    p_fin = np.clip(p_arr[finite_mask], 0.0, 1.0)
    m = len(p_fin)
    if m == 0:
        return adjusted

    order = np.argsort(p_fin, kind="mergesort")
    sorted_p = p_fin[order]
    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    scaled = sorted_p * multipliers
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))

    adj_fin = np.empty(m, dtype=np.float64)
    adj_fin[order] = adj_sorted
    adjusted[finite_mask] = adj_fin
    return adjusted


def _to_score_dataframe(score_matrix: Union[pd.DataFrame, np.ndarray]) -> Tuple[pd.DataFrame, bool]:
    if isinstance(score_matrix, pd.DataFrame):
        return score_matrix.copy(), True
    arr = np.asarray(score_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"score_matrix must be 2D (n_datasets, n_methods), got shape {arr.shape}")
    cols = [f"method_{j}" for j in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols), False


def compute_rank_matrix(
    score_matrix: Union[pd.DataFrame, np.ndarray],
    higher_is_better: bool = True,
) -> Union[pd.DataFrame, np.ndarray]:
    """
    Compute per-dataset fractional mid-ranks (1 = best, K = worst) via scipy.stats.rankdata.
    NaNs / non-finite failures receive the worst rank(s) in each dataset row.
    """
    df, is_df = _to_score_dataframe(score_matrix)
    vals = df.to_numpy(dtype=np.float64)
    n_datasets, n_methods = vals.shape
    ranks = np.empty_like(vals, dtype=np.float64)

    for i in range(n_datasets):
        row = vals[i].copy()
        non_finite = ~np.isfinite(row)
        if higher_is_better:
            row[non_finite] = -np.inf
            ranks[i] = stats.rankdata(-row, method="average")
        else:
            row[non_finite] = np.inf
            ranks[i] = stats.rankdata(row, method="average")

    if is_df:
        return pd.DataFrame(ranks, index=df.index, columns=df.columns)
    return ranks


def friedman_iman_davenport(
    score_matrix: Union[pd.DataFrame, np.ndarray],
    higher_is_better: bool = True,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Compute tie-corrected Friedman chi-square, Iman-Davenport F-statistic, Nemenyi CD,
    and per-method rank statistics (mean, median, Q25, Q75, IQR, top-1/top-3 counts).
    """
    df, _ = _to_score_dataframe(score_matrix)
    vals = df.to_numpy(dtype=np.float64)
    # Exclude rows where every method failed / is non-finite
    valid_rows = np.any(np.isfinite(vals), axis=1)
    df_valid = df.loc[valid_rows]
    vals_valid = vals[valid_rows]

    n_datasets, n_methods = vals_valid.shape
    methods = list(df_valid.columns)

    if n_datasets < 2 or n_methods < 2:
        nan_map = {m: float("nan") for m in methods}
        zero_map = {m: 0 for m in methods}
        return {
            "n_datasets": int(n_datasets),
            "n_methods": int(n_methods),
            "chi2": float("nan"),
            "p_friedman": float("nan"),
            "f_stat": float("nan"),
            "p_iman_davenport": float("nan"),
            "nemenyi_cd_05": float("nan"),
            "nemenyi_cd": float("nan"),
            "mean_rank": nan_map,
            "median_rank": nan_map,
            "q25_rank": nan_map,
            "q75_rank": nan_map,
            "iqr_rank": nan_map,
            "top1_count": zero_map,
            "top3_count": zero_map,
            "rank_matrix": pd.DataFrame(columns=methods),
            "summary_df": pd.DataFrame(),
        }

    rank_df = compute_rank_matrix(df_valid, higher_is_better=higher_is_better)
    assert isinstance(rank_df, pd.DataFrame)
    R = rank_df.to_numpy(dtype=np.float64)

    mean_ranks = np.mean(R, axis=0)
    q_raw = (12.0 * n_datasets / (n_methods * (n_methods + 1.0))) * np.sum(
        (mean_ranks - (n_methods + 1.0) / 2.0) ** 2
    )

    tie_sum = 0.0
    for i in range(n_datasets):
        _, counts = np.unique(R[i], return_counts=True)
        tie_sum += float(np.sum(counts**3 - counts))

    denom_tie = float(n_datasets * n_methods * (n_methods**2 - 1))
    c_tie = 1.0 - (tie_sum / denom_tie) if denom_tie > 0 else 1.0

    if c_tie <= 1e-15:
        chi2 = 0.0
        p_friedman = 1.0
    else:
        chi2 = float(q_raw / c_tie)
        p_friedman = float(stats.chi2.sf(chi2, df=n_methods - 1))

    denom_f = float(n_datasets * (n_methods - 1)) - chi2
    if denom_f <= 1e-15:
        f_stat = float("inf") if chi2 > 0 else 0.0
        p_iman = 0.0 if chi2 > 0 else 1.0
    else:
        f_stat = float(((n_datasets - 1) * chi2) / denom_f)
        p_iman = float(stats.f.sf(f_stat, dfn=n_methods - 1, dfd=(n_methods - 1) * (n_datasets - 1)))

    cd_05 = nemenyi_critical_distance(n_methods, n_datasets, alpha=0.05)
    cd_alpha = nemenyi_critical_distance(n_methods, n_datasets, alpha=alpha)

    mean_map: Dict[Any, float] = {}
    median_map: Dict[Any, float] = {}
    q25_map: Dict[Any, float] = {}
    q75_map: Dict[Any, float] = {}
    iqr_map: Dict[Any, float] = {}
    top1_map: Dict[Any, int] = {}
    top3_map: Dict[Any, int] = {}

    summary_rows = []
    for j, m in enumerate(methods):
        col_r = R[:, j]
        q25, med, q75 = np.percentile(col_r, [25.0, 50.0, 75.0])
        iqr = float(q75 - q25)

        t1 = 0
        t3 = 0
        for i in range(n_datasets):
            if np.isfinite(vals_valid[i, j]):
                fin_r = R[i, np.isfinite(vals_valid[i])]
                best_r = float(np.min(fin_r))
                if abs(R[i, j] - best_r) <= 1e-9:
                    t1 += 1
                if R[i, j] <= 3.0 + 1e-9:
                    t3 += 1

        mean_map[m] = float(mean_ranks[j])
        median_map[m] = float(med)
        q25_map[m] = float(q25)
        q75_map[m] = float(q75)
        iqr_map[m] = iqr
        top1_map[m] = int(t1)
        top3_map[m] = int(t3)

        summary_rows.append(
            {
                "method": m,
                "mean_rank": float(mean_ranks[j]),
                "median_rank": float(med),
                "q25_rank": float(q25),
                "q75_rank": float(q75),
                "iqr_rank": iqr,
                "top1_count": int(t1),
                "top3_count": int(t3),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("mean_rank", ascending=True).reset_index(drop=True)

    return {
        "n_datasets": int(n_datasets),
        "n_methods": int(n_methods),
        "chi2": float(chi2),
        "p_friedman": float(p_friedman),
        "f_stat": float(f_stat),
        "p_iman_davenport": float(p_iman),
        "nemenyi_cd_05": float(cd_05),
        "nemenyi_cd": float(cd_alpha),
        "mean_rank": mean_map,
        "median_rank": median_map,
        "q25_rank": q25_map,
        "q75_rank": q75_map,
        "iqr_rank": iqr_map,
        "top1_count": top1_map,
        "top3_count": top3_map,
        "rank_matrix": rank_df,
        "summary_df": summary_df,
    }


def pairwise_wilcoxon_holm(
    score_matrix: Union[pd.DataFrame, np.ndarray],
    reference_col: Union[str, int],
    higher_is_better: bool = True,
    tie_tol: float = 0.005,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Compare `reference_col` against every other method column via paired two-sided
    Wilcoxon signed-rank tests with Holm-Bonferroni correction, Win/Tie/Loss counts
    (from the reference method's perspective: win => reference outperforms baseline),
    Hodges-Lehmann shift + CI, and matched-pairs rank-biserial correlation.
    """
    df, is_df = _to_score_dataframe(score_matrix)
    if not is_df and isinstance(reference_col, int):
        ref_key: Any = df.columns[reference_col]
    else:
        ref_key = reference_col

    if ref_key not in df.columns:
        raise KeyError(f"Reference column '{reference_col}' not found in score_matrix columns: {list(df.columns)}")

    ref_vals = df[ref_key].to_numpy(dtype=np.float64)
    records = []
    p_raw_list = []

    for col in df.columns:
        if col == ref_key:
            continue
        other_vals = df[col].to_numpy(dtype=np.float64)

        wins = 0
        ties = 0
        losses = 0
        for r_val, o_val in zip(ref_vals, other_vals):
            r_ok = np.isfinite(r_val)
            o_ok = np.isfinite(o_val)
            if r_ok and o_ok:
                diff = float(r_val - o_val) if higher_is_better else float(o_val - r_val)
                if diff > tie_tol:
                    wins += 1
                elif diff < -tie_tol:
                    losses += 1
                else:
                    ties += 1
            elif r_ok and not o_ok:
                wins += 1
            elif not r_ok and o_ok:
                losses += 1
            else:
                ties += 1

        both_ok = np.isfinite(ref_vals) & np.isfinite(other_vals)
        n_paired = int(np.sum(both_ok))
        if n_paired == 0:
            w_stat = float("nan")
            p_raw = 1.0
            hl_shift, ci_low, ci_high = float("nan"), float("nan"), float("nan")
            r_rb = float("nan")
        else:
            d_paired = (
                ref_vals[both_ok] - other_vals[both_ok]
                if higher_is_better
                else other_vals[both_ok] - ref_vals[both_ok]
            )
            hl_shift, (ci_low, ci_high) = hodges_lehmann_estimator(d_paired, alpha=alpha)
            d_nz = d_paired[d_paired != 0.0]
            if len(d_nz) == 0:
                w_stat = 0.0
                p_raw = 1.0
                r_rb = 0.0
            else:
                res = stats.wilcoxon(d_nz, alternative="two-sided")
                w_stat = float(res.statistic)
                p_raw = float(res.pvalue)
                abs_ranks = stats.rankdata(np.abs(d_nz), method="average")
                w_plus = float(np.sum(abs_ranks[d_nz > 0]))
                w_minus = float(np.sum(abs_ranks[d_nz < 0]))
                denom_rb = w_plus + w_minus
                r_rb = float((w_plus - w_minus) / denom_rb) if denom_rb > 0 else 0.0

        p_raw_list.append(p_raw)
        records.append(
            {
                "method": col,
                "n_paired": n_paired,
                "wilcoxon_stat": w_stat,
                "p_raw": p_raw,
                "p_holm": float("nan"),
                "wins": int(wins),
                "ties": int(ties),
                "losses": int(losses),
                "hl_shift": float(hl_shift),
                "hl_ci_low": float(ci_low),
                "hl_ci_high": float(ci_high),
                "rank_biserial": float(r_rb),
            }
        )

    out_df = pd.DataFrame(records)
    if len(out_df) > 0:
        out_df["p_holm"] = holm_correction(np.asarray(p_raw_list, dtype=np.float64))
    return out_df
