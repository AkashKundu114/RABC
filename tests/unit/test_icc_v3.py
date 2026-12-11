"""
Unit tests for InvariantCoreConsensusV3 (src/icc/consensus/icc_v3.py).
"""

import numpy as np
import pytest

from icc.consensus.icc_v3 import ICC_v3, InvariantCoreConsensusV3
from rabc import RABC, run_rabc


def _make_highd_bimodal(seed: int = 42):
    rng = np.random.default_rng(seed)
    n, k = 80, 2
    y = np.repeat([0, 1], n // 2)
    X_sig = np.vstack([
        rng.normal(loc=-2.5, scale=0.6, size=(n // 2, 12)),
        rng.normal(loc=2.5, scale=0.6, size=(n // 2, 12)),
    ])
    # Add unimodal PC1 confounder gradient + pure high-D Gaussian noise
    tech = rng.normal(loc=0.0, scale=4.0, size=(n, 1))
    X_conf = tech @ rng.normal(size=(1, 150))
    X_noise = rng.normal(loc=0.0, scale=1.0, size=(n, 440))
    X = np.hstack([X_sig, X_conf, X_noise])
    return X, y, k


def test_icc_v3_alias_and_init():
    m = ICC_v3(n_clusters=3, random_state=42)
    m_rabc = RABC(n_clusters=3, random_state=42)
    assert isinstance(m, InvariantCoreConsensusV3)
    assert isinstance(m_rabc, RABC)
    assert RABC is InvariantCoreConsensusV3
    assert m.n_clusters == 3
    assert m.k == 3

    rng = np.random.default_rng(0)
    X_tiny = np.vstack([rng.normal(-3, 0.3, (15, 4)), rng.normal(3, 0.3, (15, 4))])
    lbl, rt, meta = run_rabc(X_tiny, k=2, seed=42)
    assert lbl.shape == (30,)
    assert meta.get("method") == "rabc"


def test_icc_v3_highd_bimodal_and_attributes():
    X, y, k = _make_highd_bimodal(42)
    model = InvariantCoreConsensusV3(n_clusters=k, random_state=42)
    labels = model.fit_predict(X)
    N, D = X.shape

    assert labels.shape == (N,)
    assert len(np.unique(labels)) == k
    assert np.array_equal(labels, model.labels_)
    assert model.stability_ is not None and model.stability_.shape == (N,)
    assert np.all(np.isfinite(model.stability_))
    assert model.core_mask_ is not None and model.core_mask_.dtype == bool
    assert model.core_indices_ is not None and len(model.core_indices_) > 0
    assert model.B_norm_ is not None and model.B_norm_.shape[0] == N
    assert model.B_norm_.shape[1] < N or model.B_norm_.shape[1] <= 320
    assert model.U_emb_ is not None and model.U_emb_.shape[0] == N
    assert model.feature_scores_ is not None and model.feature_scores_.shape == (D,)
    assert model.selected_features_ is not None and len(model.selected_features_) > 0
    assert model.anchor_centroids_ is not None and model.anchor_centroids_.shape == (k, D)


def test_icc_v3_inductive_and_zero_leakage():
    rng = np.random.default_rng(7)
    X_tr = np.vstack([
        rng.normal([-5, 0, 0], 0.4, (45, 3)),
        rng.normal([5, 0, 0], 0.4, (45, 3)),
        rng.normal([0, 5, 0], 0.4, (45, 3)),
    ])
    X_tr = np.hstack([X_tr, rng.normal(0, 0.2, (135, 10))])
    X_te = np.vstack([
        rng.normal([-5, 0, 0], 0.4, (15, 3)),
        rng.normal([5, 0, 0], 0.4, (15, 3)),
        rng.normal([0, 5, 0], 0.4, (15, 3)),
    ])
    X_te = np.hstack([X_te, rng.normal(0, 0.2, (45, 10))])
    y_te = np.repeat([0, 1, 2], 15)

    from sklearn.metrics import adjusted_rand_score

    m1 = InvariantCoreConsensusV3(n_clusters=3, random_state=42).fit(X_tr)
    m2 = InvariantCoreConsensusV3(n_clusters=3, random_state=42).fit(X_tr, y=rng.integers(0, 3, size=135))
    assert adjusted_rand_score(m1.labels_, m2.labels_) == pytest.approx(1.0)

    Z_te = m1.transform(X_te)
    assert Z_te.shape[0] == len(X_te)
    probs = m1.predict_proba(X_te)
    assert probs.shape == (len(X_te), 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    preds, conf = m1.predict_with_stability(X_te)
    assert preds.shape == (len(X_te),)
    assert conf.shape == (len(X_te),)

    assert adjusted_rand_score(y_te, preds) >= 0.90


def test_icc_v3_sparse_directional_and_duplicates():
    rng = np.random.default_rng(11)
    # Sparse directional blocks (non-negative sparse bags)
    X_sp = np.zeros((90, 120), dtype=np.float64)
    for c in range(3):
        sl = slice(c * 30, (c + 1) * 30)
        cols = slice(c * 25, (c + 1) * 25)
        mask = rng.random((30, 25)) < 0.35
        X_sp[sl, cols] = mask * rng.uniform(1.0, 5.0, size=(30, 25))
    m_sp = InvariantCoreConsensusV3(n_clusters=3, random_state=42).fit(X_sp)
    assert m_sp.regime_profile_["sparse_directional"] is True
    assert m_sp.selected_view_ == "spTC"
    assert m_sp.stability_ is not None and m_sp.core_mask_ is not None
    assert m_sp.predict(X_sp).shape == (90,)

    # Edge case with duplicate samples
    X_dup = np.vstack([np.ones((20, 6)), -np.ones((20, 6)), np.zeros((20, 6))])
    m_dup = InvariantCoreConsensusV3(n_clusters=3, random_state=42).fit(X_dup)
    assert m_dup.labels_.shape == (60,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"use_bimodal_pool": False},
        {"use_snn_spectral": False},
        {"use_balanced_svd": False},
        {"use_pc1_guard": False},
        {"use_k_scaled_anchors": False},
        {"use_consensus_fusion": False},
    ],
)
def test_icc_v3_ablation_toggles(kwargs):
    X, _, k = _make_highd_bimodal(42)
    model = InvariantCoreConsensusV3(n_clusters=k, random_state=42, **kwargs).fit(X)
    assert model.labels_ is not None and len(np.unique(model.labels_)) >= 2
