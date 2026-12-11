"""
Unit tests for non-parametric multi-method statistical ranking tests (src/icc/stats/testing.py).
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from icc.stats.testing import (
    bonferroni_correction,
    compute_rank_matrix,
    friedman_iman_davenport,
    friedman_test,
    hodges_lehmann_estimator,
    holm_correction,
    nemenyi_critical_distance,
    pairwise_wilcoxon_holm,
    tost_equivalence_test,
    wilcoxon_signed_rank_test,
)


def test_nemenyi_critical_distance_arbitrary_k():
    # Demsar (2006) Table 5 reference q_0.05 values: k=2->1.960, k=5->2.728, k=10->3.164
    cd2 = nemenyi_critical_distance(2, 10, alpha=0.05)
    assert cd2 == pytest.approx(1.960 * np.sqrt(2 * 3 / 60.0), abs=1e-3)

    cd5 = nemenyi_critical_distance(5, 20, alpha=0.05)
    assert cd5 == pytest.approx(2.728 * np.sqrt(5 * 6 / 120.0), abs=1e-3)

    # Arbitrary large k > 14 (beyond hardcoded legacy table)
    cd18 = nemenyi_critical_distance(18, 45, alpha=0.05)
    q18 = float(stats.studentized_range.ppf(0.95, 18, np.inf) / np.sqrt(2.0))
    assert cd18 == pytest.approx(q18 * np.sqrt(18 * 19 / (6.0 * 45.0)), rel=1e-12)

    with pytest.raises(ValueError):
        nemenyi_critical_distance(1, 10)
    with pytest.raises(ValueError):
        nemenyi_critical_distance(3, 0)


def test_holm_correction():
    p = np.array([0.04, 0.01, 0.03, 0.20])
    # Sorted: 0.01 (x4=0.04), 0.03 (x3=0.09), 0.04 (x2=0.08 -> monotonic 0.09), 0.20 (x1=0.20)
    expected = np.array([0.09, 0.04, 0.09, 0.20])
    adj = holm_correction(p)
    np.testing.assert_allclose(adj, expected, atol=1e-12)

    # Preserves NaNs
    p_nan = np.array([0.01, np.nan, 0.04])
    adj_nan = holm_correction(p_nan)
    assert adj_nan[0] == pytest.approx(0.02)
    assert np.isnan(adj_nan[1])
    assert adj_nan[2] == pytest.approx(0.04)


def test_compute_rank_matrix_ties_and_nan_worst_rank():
    scores = pd.DataFrame(
        {
            "A": [0.90, 0.50, np.nan],
            "B": [0.80, 0.50, 0.70],
            "C": [0.70, 0.30, 0.40],
        },
        index=["d1", "d2", "d3"],
    )
    ranks = compute_rank_matrix(scores, higher_is_better=True)
    # Row 0: A=1, B=2, C=3
    np.testing.assert_allclose(ranks.loc["d1"].to_numpy(), [1.0, 2.0, 3.0])
    # Row 1: A & B tie at 0.50 -> 1.5, C -> 3.0
    np.testing.assert_allclose(ranks.loc["d2"].to_numpy(), [1.5, 1.5, 3.0])
    # Row 2: A=NaN gets worst rank 3.0, B=1.0, C=2.0
    np.testing.assert_allclose(ranks.loc["d3"].to_numpy(), [3.0, 1.0, 2.0])

    # Lower is better (e.g. Davies-Bouldin or NCut)
    ranks_low = compute_rank_matrix(scores, higher_is_better=False)
    np.testing.assert_allclose(ranks_low.loc["d1"].to_numpy(), [3.0, 2.0, 1.0])
    np.testing.assert_allclose(ranks_low.loc["d3"].to_numpy(), [3.0, 2.0, 1.0])


def test_friedman_iman_davenport_matches_scipy_with_ties():
    df = pd.DataFrame(
        {
            "icc_v2": [0.90, 0.85, 0.75, 0.92, 0.88, 0.80],
            "kmeans": [0.70, 0.75, 0.75, 0.65, 0.70, 0.60],
            "ward": [0.65, 0.70, 0.60, 0.60, 0.75, 0.55],
            "fcm": [0.55, 0.60, 0.50, 0.50, 0.55, 0.50],
        }
    )
    res = friedman_iman_davenport(df, higher_is_better=True)

    # Compare tie-corrected Friedman chi2 & p-value against scipy
    sp_res = stats.friedmanchisquare(*[df[c].to_numpy() for c in df.columns])
    assert res["chi2"] == pytest.approx(sp_res.statistic, rel=1e-10)
    assert res["p_friedman"] == pytest.approx(sp_res.pvalue, rel=1e-10)
    assert res["p_friedman"] < 0.05
    assert res["p_iman_davenport"] < 0.05
    assert res["f_stat"] > 0.0
    assert res["nemenyi_cd_05"] > 0.0

    # icc_v2 is best (mean_rank close to 1)
    assert res["mean_rank"]["icc_v2"] < res["mean_rank"]["kmeans"]
    assert res["median_rank"]["icc_v2"] == pytest.approx(1.0)
    assert res["iqr_rank"]["icc_v2"] == pytest.approx(res["q75_rank"]["icc_v2"] - res["q25_rank"]["icc_v2"])
    assert res["top1_count"]["icc_v2"] == 6
    assert res["top3_count"]["icc_v2"] == 6


def test_pairwise_wilcoxon_holm():
    rng = np.random.default_rng(42)
    n = 20
    ref = rng.uniform(0.75, 0.95, size=n)
    m1 = ref - rng.uniform(0.05, 0.15, size=n)  # ref clearly wins
    m2 = ref + rng.normal(0.0, 0.001, size=n)  # mostly ties within 0.005
    m3 = ref - rng.uniform(0.20, 0.35, size=n)
    m3[0] = np.nan  # one failed run

    df = pd.DataFrame({"icc_v2": ref, "kmeans": m1, "ward": m2, "fcm": m3})
    out = pairwise_wilcoxon_holm(df, reference_col="icc_v2", higher_is_better=True, tie_tol=0.005)

    expected_cols = {
        "method",
        "wilcoxon_stat",
        "p_raw",
        "p_holm",
        "wins",
        "ties",
        "losses",
        "hl_shift",
        "hl_ci_low",
        "hl_ci_high",
        "rank_biserial",
    }
    assert expected_cols.issubset(set(out.columns))
    assert len(out) == 3

    row_km = out[out["method"] == "kmeans"].iloc[0]
    assert row_km["wins"] == n
    assert row_km["losses"] == 0
    assert row_km["hl_shift"] > 0.0
    assert row_km["hl_ci_low"] <= row_km["hl_shift"] <= row_km["hl_ci_high"]
    assert row_km["rank_biserial"] == pytest.approx(1.0)
    assert row_km["p_holm"] >= row_km["p_raw"]
    assert row_km["p_holm"] < 0.01

    row_ward = out[out["method"] == "ward"].iloc[0]
    assert row_ward["ties"] >= 15

    row_fcm = out[out["method"] == "fcm"].iloc[0]
    assert row_fcm["n_paired"] == n - 1
    assert row_fcm["wins"] == n  # NaN failure counts as win for reference


def test_backward_compatible_functions():
    diffs = np.array([0.04, 0.06, 0.05, 0.07, 0.08, 0.05])
    est, (lo, hi) = hodges_lehmann_estimator(diffs)
    assert lo <= est <= hi
    tost = tost_equivalence_test(diffs, margin=0.2)
    assert tost["decision"] == "EQUIVALENT"
    fr = friedman_test(diffs, diffs - 0.1, diffs - 0.2)
    assert fr["pvalue"] < 0.05
    w = wilcoxon_signed_rank_test(diffs)
    assert w["pvalue"] < 0.05
    b = bonferroni_correction([0.01, 0.04, 0.6])
    np.testing.assert_allclose(b, [0.03, 0.12, 1.0])
