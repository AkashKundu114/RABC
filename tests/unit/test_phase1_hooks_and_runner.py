"""
Unit and integration tests for Phase 1 Baseline Metadata Hooks, Fairness Fixes,
Scalability Vectorization, and Unified BenchmarkRunner / CLI.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from icc.baselines import (
    get_model,
    run_cohirf,
    run_fastmvc,
    run_fcag,
    run_fcm,
    run_icc_v1,
    run_icc_v2,
    run_kmeans,
    run_li_et_al_2019,
    run_spectral,
    run_standard_consensus,
    run_ward,
)
from icc.baselines.anchor import construct_anchor_bipartite_graph
from icc.baselines.probabilistic import run_gmm
from icc.baselines.sparse_kmeans import run_sparse_kmeans
from icc.benchmarks.runner import BenchmarkRunner
from icc.evaluation.metrics import evaluate_internal_cvis


def _blobs(n_per=25, k=3, d=10, seed=42):
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []
    for c in range(k):
        center = np.zeros(d)
        center[c % d] = c * 5.0
        X_list.append(center + rng.normal(scale=0.5, size=(n_per, d)))
        y_list.append(np.full(n_per, c, dtype=np.int64))
    return np.vstack(X_list), np.concatenate(y_list)


def test_baseline_metadata_hooks_populated():
    X, _ = _blobs(n_per=20, k=3, d=12, seed=42)
    N, D = X.shape
    k = 3

    # KMeans: centroids + k-means++
    lab_km, _, meta_km = run_kmeans(X, k, seed=42)
    assert meta_km["centroids"].shape == (k, D)
    cvis_km = evaluate_internal_cvis(X, lab_km, "kmeans", model_meta=meta_km)
    assert np.isfinite(cvis_km["silhouette"]) and np.isfinite(cvis_km["simplified_silhouette"])

    # Ward: linkage_Z for N <= 3000
    lab_w, _, meta_w = run_ward(X, k, seed=42)
    assert meta_w["linkage_Z"].shape == (N - 1, 4)
    cvis_w = evaluate_internal_cvis(X, lab_w, "ward", model_meta=meta_w)
    assert np.isfinite(cvis_w["cophenetic_corr"])

    # Spectral: affinity_graph for N <= 3000 (and embedding when available)
    lab_sp, _, meta_sp = run_spectral(X, k, seed=42)
    assert meta_sp["affinity_graph"] is not None and meta_sp["affinity_graph"].shape == (N, N)
    cvis_sp = evaluate_internal_cvis(X, lab_sp, "spectral", model_meta=meta_sp)
    assert np.isfinite(cvis_sp["native_ncut"]) and np.isfinite(cvis_sp["knn_modularity"])

    # FCM: membership_proba, centroids
    lab_fcm, _, meta_fcm = run_fcm(X, k, seed=42)
    assert meta_fcm["membership_proba"].shape == (N, k)
    assert meta_fcm["centroids"].shape == (k, D)
    cvis_fcm = evaluate_internal_cvis(X, lab_fcm, "fcm", model_meta=meta_fcm)
    assert np.isfinite(cvis_fcm["fpc"]) and np.isfinite(cvis_fcm["xie_beni"])

    # Consensus baselines
    lab_sc, _, meta_sc = run_standard_consensus(X, k, n_base_models=6, seed=42)
    assert meta_sc["linkage_Z"] is not None and meta_sc["affinity_graph"].shape == (N, N)
    cvis_sc = evaluate_internal_cvis(X, lab_sc, "standard_consensus", model_meta=meta_sc)
    assert np.isfinite(cvis_sc["cophenetic_corr"]) and np.isfinite(cvis_sc["native_modularity"])

    lab_li, _, meta_li = run_li_et_al_2019(X, k, n_base_models=6, seed=42)
    assert meta_li["stability"].shape == (N,)
    assert meta_li["core_indices"] is not None
    cvis_li = evaluate_internal_cvis(X, lab_li, "li_et_al_2019", model_meta=meta_li)
    assert np.isfinite(cvis_li["cophenetic_corr"])

    lab_v1, _, meta_v1 = run_icc_v1(X, k, n_base_models=6, n_anchors=12, seed=42)
    assert meta_v1["embedding"].shape == (N, k)
    assert meta_v1["bipartite_B"].shape[0] == N
    cvis_v1 = evaluate_internal_cvis(X, lab_v1, "icc_v1", model_meta=meta_v1)
    assert np.isfinite(cvis_v1["native_ncut"]) and np.isfinite(cvis_v1["active_silhouette"])

    lab_v2, _, meta_v2 = run_icc_v2(X, k, n_base_models=6, n_anchors=12, seed=42)
    assert meta_v2["embedding"].shape == (N, k)
    assert meta_v2["bipartite_B"].shape[0] == N
    assert meta_v2["selected_features"] is not None
    assert meta_v2["centroids"].shape == (k, D)
    cvis_v2 = evaluate_internal_cvis(X, lab_v2, "icc_v2", model_meta=meta_v2)
    assert np.isfinite(cvis_v2["native_ncut"]) and np.isfinite(cvis_v2["subspace_silhouette"])

    # FCAG & FastMVC
    lab_fc, _, meta_fc = run_fcag(X, k, n_anchors=15, seed=42)
    assert meta_fc["embedding"].shape == (N, k)
    assert meta_fc["bipartite_B"].shape == (N, 15)
    assert meta_fc["centroids"].shape == (15, D)

    lab_fm, _, meta_fm = run_fastmvc(X, k, n_anchors=15, n_views=4, seed=42)
    assert meta_fm["embedding"].shape == (N, k)
    assert meta_fm["bipartite_B"].shape == (N, 15)
    assert meta_fm["centroids"].shape == (15, D)

    # CoHiRF
    lab_ch, _, meta_ch = run_cohirf(X, k, repetitions=10, seed=42)
    assert meta_ch["method"] == "cohirf"
    assert meta_ch["centroids"].shape[1] == D
    assert "n_levels" in meta_ch

    # GMM & Sparse KMeans
    lab_gmm, _, meta_gmm = run_gmm(X, k, seed=42)
    assert meta_gmm["membership_proba"].shape == (N, k)
    assert meta_gmm["centroids"].shape == (k, D)
    cvis_gmm = evaluate_internal_cvis(X, lab_gmm, "gmm", model_meta=meta_gmm)
    assert np.isfinite(cvis_gmm["bic"]) and np.isfinite(cvis_gmm["partition_entropy"])

    _, _, meta_skm = run_sparse_kmeans(X, k, seed=42)
    assert meta_skm["selected_features"] is not None
    assert meta_skm["centroids"].shape == (k, D)

    # Registry dispatch for newly exposed aliases
    assert callable(get_model("spectral_snn"))
    assert callable(get_model("gmm_bic"))


def test_chunked_anchor_bipartite_parity_and_cohirf_vectorized_scale():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 8))
    anchors = X[:15]
    Z_full = construct_anchor_bipartite_graph(X, anchors, s=5, chunk_size=1000)
    Z_chunk = construct_anchor_bipartite_graph(X, anchors, s=5, chunk_size=17)
    # Note: chunking triggers only when N > 15000 by default; call inner logic or verify exact row stochasticity
    np.testing.assert_allclose(Z_full, Z_chunk, atol=1e-12)
    np.testing.assert_allclose(Z_full.sum(axis=1), 1.0, atol=1e-12)

    # Verify CoHiRF handles N > 2000 (triggers vectorized void-view path & pointer doubling) rapidly
    X_mid, y_mid = _blobs(n_per=1000, k=3, d=12, seed=99)  # N=3000
    labels, rt, meta = run_cohirf(X_mid, k=3, repetitions=10, seed=42)
    assert labels.shape == (3000,)
    assert len(np.unique(labels)) >= 2
    assert rt < 10.0


def test_dec_metadata_and_minibatch_path():
    pytest.importorskip("tensorflow")
    pytest.importorskip("keras")
    from icc.baselines.deep import run_dec

    X, _ = _blobs(n_per=20, k=2, d=8, seed=12)
    labels, rt, meta = run_dec(
        X.astype(np.float32),
        k=2,
        seed=42,
        pretrain_epochs=3,
        finetune_epochs=3,
        dims=[8, 32, 4],
        batch_size=16,
    )
    assert labels.shape == (40,)
    assert meta["embedding"].shape == (40, 4)
    assert meta["membership_proba"].shape == (40, 2)
    assert meta["centroids"].shape == (2, 4)
    assert np.isfinite(meta["reconstruction_mse"])

    cvis = evaluate_internal_cvis(X, labels, "dec", model_meta=meta)
    assert np.isfinite(cvis["active_silhouette"])
    assert np.isfinite(cvis["partition_entropy"])
    assert np.isfinite(cvis["reconstruction_mse"])


def test_benchmark_runner_o_n2_guard_cvis_stability_and_null_mode(tmp_path):
    # 1. O(N^2) guard (using max_o_n2_n=80 on synthetic N=150)
    cfg = {
        "algorithms": ["icc_v2", "kmeans", "ward", "standard_consensus", "leiden_snn"],
        "datasets": ["synthetic_a", "synthetic_b"],
        "seeds": [42],
        "synthetic_noise_dim": 20,
        "synthetic_n_per_cluster": 40,  # N=120 > max_o_n2_n=80
        "max_o_n2_n": 80,
        "stability_mode": True,
        "n_stability_subsamples": 3,
        "output_dir": str(tmp_path),
    }
    runner = BenchmarkRunner(cfg, output_dir=tmp_path)
    results = runner.run_all()
    assert len(results) == 10

    by_algo = {}
    for r in results:
        by_algo.setdefault(r.algorithm, []).append(r)

    for o_n2_algo in ("ward", "standard_consensus", "leiden_snn"):
        for r in by_algo[o_n2_algo]:
            assert r.status == "INFEASIBLE_O_N2"

    for ok_algo in ("icc_v2", "kmeans"):
        for r in by_algo[ok_algo]:
            assert r.status == "SUCCESS"
            assert "ari" in r.metrics
            assert "silhouette" in r.internal_cvis
            assert "is_degenerate" in r.non_degeneracy
            assert "subsample_pairwise_ari_mean" in r.stability_metrics

    # JSON serialization must succeed with single .json file
    json_files = list(tmp_path.glob("*.json"))
    assert len(json_files) == 1

    # Ranking summary
    ranking = runner.compute_ranking_summary(results, metric="ari", reference_col="icc_v2")
    assert ranking and ranking["friedman"]["n_datasets"] == 2

    # 2. Null mode test (column-permuted features should yield near-chance ARI)
    cfg_null = {
        "algorithms": ["kmeans"],
        "datasets": ["synthetic_null"],
        "seeds": [42],
        "synthetic_noise_dim": 5,
        "synthetic_n_per_cluster": 50,
        "null_mode": True,
        "output_dir": str(tmp_path / "null_out"),
    }
    runner_null = BenchmarkRunner(cfg_null)
    res_null = runner_null.run_all()
    assert res_null[0].status == "SUCCESS"
    assert abs(res_null[0].metrics["ari"]) < 0.15


def test_cli_run_and_evaluate_end_to_end(tmp_path):
    root = Path(__file__).resolve().parents[2]
    out_dir = tmp_path / "cli_out"
    csv_path = tmp_path / "cli_out" / "cells.csv"

    res_run = subprocess.run(
        [
            sys.executable,
            "scripts/run.py",
            "--datasets",
            "synthetic_d1",
            "synthetic_d2",
            "--algorithms",
            "icc_v2",
            "kmeans",
            "--seeds",
            "42",
            "--stability-mode",
            "--output-dir",
            str(out_dir),
            "--output-csv",
            str(csv_path),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    assert res_run.returncode == 0, res_run.stderr
    assert csv_path.is_file()
    json_files = list(out_dir.glob("run_*.json"))
    assert len(json_files) == 1
    assert (out_dir / "cells_ranking_summary.csv").is_file()
    assert (out_dir / "cells_wilcoxon_holm.csv").is_file()
    assert (out_dir / "cells_ranking.json").is_file()

    # Run scripts/evaluate.py on the generated JSON
    eval_csv = tmp_path / "eval_summary.csv"
    eval_rank_csv = tmp_path / "eval_rank.csv"
    eval_rank_json = tmp_path / "eval_rank.json"
    res_eval = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--results",
            str(json_files[0]),
            "--metric",
            "ari",
            "--reference",
            "icc_v2",
            "--output-csv",
            str(eval_csv),
            "--output-ranking-csv",
            str(eval_rank_csv),
            "--output-ranking-json",
            str(eval_rank_json),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    assert res_eval.returncode == 0, res_eval.stderr
    assert eval_csv.is_file()
    assert eval_rank_csv.is_file()
    assert eval_rank_json.is_file()
    payload = json.loads(eval_rank_json.read_text(encoding="utf-8"))
    assert payload["n_datasets"] == 2
    assert payload["n_methods"] == 2
