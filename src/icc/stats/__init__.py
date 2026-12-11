"""
Statistical hypothesis testing and post-hoc comparisons.
"""

from .testing import (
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

__all__ = [
    "hodges_lehmann_estimator",
    "tost_equivalence_test",
    "friedman_test",
    "nemenyi_critical_distance",
    "wilcoxon_signed_rank_test",
    "bonferroni_correction",
    "holm_correction",
    "compute_rank_matrix",
    "friedman_iman_davenport",
    "pairwise_wilcoxon_holm",
]
