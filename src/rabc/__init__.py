"""
RABC: Regime-Adaptive Bipartite Consensus.

Standalone public package interface re-exporting RABC alongside the
benchmarking, internal-CVI, and non-parametric statistical testing suite.
"""

from icc.baselines.consensus import run_rabc
from icc.benchmarks import BenchmarkResult, BenchmarkRunner
from icc.consensus.rabc import RABC, InvariantCoreConsensusV3
from icc.evaluation import (
    adjusted_rand_score,
    evaluate_all,
    evaluate_internal_cvis,
    normalized_mutual_info_score,
)
from icc.stats.testing import friedman_iman_davenport, pairwise_wilcoxon_holm

__all__ = [
    "RABC",
    "InvariantCoreConsensusV3",
    "run_rabc",
    "BenchmarkRunner",
    "BenchmarkResult",
    "evaluate_all",
    "evaluate_internal_cvis",
    "adjusted_rand_score",
    "normalized_mutual_info_score",
    "friedman_iman_davenport",
    "pairwise_wilcoxon_holm",
]
