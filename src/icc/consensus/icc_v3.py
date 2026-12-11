"""
Backward-compatibility shim for `icc.consensus.icc_v3`.
Canonical implementation lives in `icc.consensus.rabc` (`RABC`).
"""

from .rabc import (
    ICC_v3,
    RABC,
    InvariantCoreConsensusV3,
    _between_ss_ratio,
    _build_jaccard_snn,
    _compute_weighted_determinacy,
    _construct_anchor_bipartite,
    _explained_r2,
    _fast_kmeans,
    _modularity_and_equilibrium_balance,
    _row_l2_normalize,
    _score_view_partition,
    _select_kmeans_pp_anchors,
    _snn_spectral_on_view,
    _subspace_cohirf_view,
    _transfer_cut_from_bipartite,
    _winsorized_occupancy_bimodality,
)

__all__ = [
    "RABC",
    "InvariantCoreConsensusV3",
    "ICC_v3",
    "_row_l2_normalize",
    "_fast_kmeans",
    "_select_kmeans_pp_anchors",
    "_construct_anchor_bipartite",
    "_transfer_cut_from_bipartite",
    "_compute_weighted_determinacy",
    "_winsorized_occupancy_bimodality",
    "_explained_r2",
    "_between_ss_ratio",
    "_build_jaccard_snn",
    "_modularity_and_equilibrium_balance",
    "_score_view_partition",
    "_snn_spectral_on_view",
    "_subspace_cohirf_view",
]
