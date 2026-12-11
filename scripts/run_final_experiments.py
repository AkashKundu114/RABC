#!/usr/bin/env python3
"""
Master overnight experiment pipeline producing all verified raw JSON/CSV results
in results/final/ for:
  - Exp A: 45-cohort Primary Tier (16 methods x 3 seeds + 10-seed ICC-v3) + Friedman/Wilcoxon rankings
  - Exp B: Biomed6 30-repeat 80% subsample stability, null controls, degeneracy, & algorithm-matched CVIs
  - Exp C: Large-Scale Tier (cifar10, covertype, unsw_nb15), scaling curve, 10x inductive splits,
           controlled ICC-v3 module ablations, and synthetic noise degradation curves.

Respects --workers 2 and bounded BLAS threads to keep system load moderate.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import concurrent.futures
import gc
import json
import sys
import time
import tracemalloc
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icc.benchmarks.runner import BenchmarkResult, BenchmarkRunner
from icc.consensus import InvariantCoreConsensusV2
from icc.consensus.icc_v3 import InvariantCoreConsensusV3
from icc.core import build_dataset
from icc.datasets.dmsc_cohorts import BIOMED_SIX_COHORTS, LARGE_SCALE_TIER_COHORTS, PRIMARY_TIER_COHORTS
from icc.evaluation.metrics import evaluate_all, evaluate_internal_cvis
from icc.stats.testing import friedman_iman_davenport, pairwise_wilcoxon_holm

FINAL_DIR = ROOT / "results" / "final"
FINAL_DIR.mkdir(parents=True, exist_ok=True)


def _save_records(records: List[Dict[str, Any]], out_json: Path, out_csv: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    objs = [BenchmarkResult(**r) for r in records]
    df = BenchmarkRunner.results_to_dataframe(objs)
    df.to_csv(out_csv, index=False)


# ---------------------------------------------------------------------------
# EXP A: Primary Tier (45 cohorts x 16 methods x 3 seeds + 10-seed ICC-v3)
# ---------------------------------------------------------------------------
def run_exp_a(seeds: List[int], workers: int = 2) -> None:
    print("\n" + "=" * 72 + "\n[EXP A] 45-Cohort Primary Tier Benchmark + ICC-v3\n" + "=" * 72, flush=True)
    base_json = ROOT / "results" / "discovery" / "baselines_primary_3seed.json"
    with open(base_json, "r", encoding="utf-8") as f:
        base_records = json.load(f)

    v3_json = FINAL_DIR / "icc_v3_primary_3seed.json"
    v3_records: List[Dict[str, Any]] = []
    done_v3 = set()
    if v3_json.exists():
        with open(v3_json, "r", encoding="utf-8") as f:
            v3_records = json.load(f)
        done_v3 = {(r["dataset"], int(r["seed"])) for r in v3_records}

    pending_ds = [ds for ds in PRIMARY_TIER_COHORTS if any((ds, s) not in done_v3 for s in seeds)]
    if pending_ds:
        runner = BenchmarkRunner({"algorithms": ["icc_v3"], "datasets": pending_ds, "seeds": seeds})
        for ds in pending_ds:
            for s in seeds:
                if (ds, s) in done_v3:
                    continue
                res = runner.run_single(ds, "icc_v3", s)
                rec = asdict(res)
                v3_records.append(rec)
                done_v3.add((ds, s))
                ari = rec.get("metrics", {}).get("ari", float("nan"))
                print(f"  [EXP-A icc_v3] {ds:22s} s={s} {rec['status']:10s} dt={rec['runtime_seconds']:5.2f}s ARI={ari:.4f}", flush=True)
            runner._dataset_cache.clear()
            gc.collect()
        with open(v3_json, "w", encoding="utf-8") as f:
            json.dump(v3_records, f, indent=2)

    # Merge baselines + icc_v3 into primary_3seed.{json,csv}
    merged_map: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for r in base_records + v3_records:
        merged_map[(r["dataset"], r["algorithm"], int(r["seed"]))] = r
    merged = list(merged_map.values())
    out_json = FINAL_DIR / "primary_3seed.json"
    out_csv = FINAL_DIR / "primary_3seed.csv"
    _save_records(merged, out_json, out_csv)

    df = pd.read_csv(out_csv)
    piv = df.pivot_table(index="dataset", columns="algorithm", values="ari", aggfunc="mean")

    for tag, cols_drop in [("all", []), ("no_stub", ["fastmvc"])]:
        sub_piv = piv.drop(columns=[c for c in cols_drop if c in piv.columns])
        fr = friedman_iman_davenport(sub_piv, higher_is_better=True)
        wh = pairwise_wilcoxon_holm(sub_piv, reference_col="icc_v3", higher_is_better=True)
        fr["summary_df"].to_csv(FINAL_DIR / f"primary_ranking_{tag}.csv", index=False)
        wh.to_csv(FINAL_DIR / f"primary_wilcoxon_{tag}.csv", index=False)
        payload = {
            "n_datasets": fr["n_datasets"],
            "n_methods": fr["n_methods"],
            "chi2": fr["chi2"],
            "p_friedman": fr["p_friedman"],
            "f_stat": fr["f_stat"],
            "p_iman_davenport": fr["p_iman_davenport"],
            "nemenyi_cd_05": fr["nemenyi_cd_05"],
            "ranks": fr["summary_df"].to_dict(orient="records"),
            "wilcoxon_holm": wh.to_dict(orient="records"),
        }
        with open(FINAL_DIR / f"primary_ranking_{tag}.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[EXP-A Friedman {tag}] N_ds={fr['n_datasets']}, M={fr['n_methods']}, chi2={fr['chi2']:.2f} (p={fr['p_friedman']:.2e}), CD={fr['nemenyi_cd_05']:.3f}")
        print(fr["summary_df"].round(3).to_string(index=False), flush=True)

    # 10-seed consistency check for icc_v3 across small+mid cohorts (44 cohorts)
    ten_csv = FINAL_DIR / "icc_v3_10seed.csv"
    if not ten_csv.exists():
        seeds10 = list(range(42, 52))
        fast_ds = [d for d in PRIMARY_TIER_COHORTS if d != "newsgroups20"]
        r10 = BenchmarkRunner({"algorithms": ["icc_v3"], "datasets": fast_ds, "seeds": seeds10})
        recs10 = []
        for ds in fast_ds:
            for s in seeds10:
                recs10.append(r10.run_single(ds, "icc_v3", s))
            r10._dataset_cache.clear()
        df10 = BenchmarkRunner.results_to_dataframe(recs10)
        df10.to_csv(ten_csv, index=False)
        print(f"[EXP-A] Saved 10-seed icc_v3 consistency ({len(df10)} rows) -> {ten_csv}", flush=True)


# ---------------------------------------------------------------------------
# EXP B: Biomed6 30-Repeat Stability + Null + Degeneracy + Algorithm CVIs
# ---------------------------------------------------------------------------
def _biomed_worker(args_t: Tuple[str, str, str, int]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    ds, algo, mode, seed = args_t
    runner = BenchmarkRunner({
        "algorithms": [algo],
        "datasets": [ds],
        "seeds": [seed],
        "null_mode": (mode == "null"),
        "stability_mode": True,
        "stability_repeats": 30,
        "stability_subsample_frac": 0.80,
    })
    res = runner.run_single(ds, algo, seed)
    d = asdict(res)
    d["mode"] = mode
    return d


def run_exp_b(workers: int = 2) -> None:
    print("\n" + "=" * 72 + "\n[EXP B] Biomed-6 Stability (30x 80%), Permuted-Null, Degeneracy & CVIs\n" + "=" * 72, flush=True)
    out_json = FINAL_DIR / "biomed6_stability_null_cvi.json"
    out_csv = FINAL_DIR / "biomed6_stability_null_cvi.csv"
    cpu_algos = [
        "kmeans", "ward", "spectral", "fcm", "gmm", "sparse_kmeans",
        "standard_consensus", "li_et_al_2019", "cohirf", "fcag",
        "icc_v1", "icc_v2", "icc_v3", "spectral_snn", "fastmvc",
    ]
    records: List[Dict[str, Any]] = []
    done = set()
    if out_json.exists():
        with open(out_json, "r", encoding="utf-8") as f:
            records = json.load(f)
        done = {(r["dataset"], r["algorithm"], r.get("mode", "real")) for r in records}

    tasks = [
        (ds, algo, mode, 42)
        for ds in BIOMED_SIX_COHORTS
        for algo in cpu_algos
        for mode in ("real", "null")
        if (ds, algo, mode) not in done
    ]
    if tasks:
        print(f"  Running {len(tasks)} CPU stability cells ({workers} workers)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for i, rec in enumerate(ex.map(_biomed_worker, tasks), 1):
                records.append(rec)
                done.add((rec["dataset"], rec["algorithm"], rec["mode"]))
                if i % 15 == 0 or i == len(tasks):
                    print(f"  [EXP-B] {i}/{len(tasks)} completed...", flush=True)
                    with open(out_json, "w", encoding="utf-8") as f:
                        json.dump(records, f, indent=2)

    # Sequential GPU DEC on biomed6
    for ds in BIOMED_SIX_COHORTS:
        for mode in ("real", "null"):
            if (ds, "dec", mode) in done:
                continue
            r_dec = BenchmarkRunner({
                "algorithms": ["dec"], "datasets": [ds], "seeds": [42],
                "null_mode": (mode == "null"), "stability_mode": True,
                "stability_repeats": 30, "stability_subsample_frac": 0.80,
            })
            res = r_dec.run_single(ds, "dec", 42)
            d = asdict(res)
            d["mode"] = mode
            records.append(d)
            done.add((ds, "dec", mode))
            print(f"  [EXP-B dec] {ds:10s} {mode:4s} ARI={d.get('metrics', {}).get('ari', float('nan')):.4f} stab={d.get('stability_metrics', {}).get('subsample_pairwise_ari_mean', float('nan')):.4f}", flush=True)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    # Flatten including mode & PC1 diagnostics
    rows = []
    probe = BenchmarkRunner({"algorithms": [], "datasets": [], "seeds": [42]})
    pc1_cache: Dict[str, Dict[str, float]] = {}
    for ds in BIOMED_SIX_COHORTS:
        X, y, k, _, _ = probe._load_and_prepare_dataset(ds, 42)
        U, s, _ = randomized_svd(X - X.mean(0), n_components=2, n_iter=3, random_state=42)
        tot_e = float(np.sum(np.var(X, 0)) * X.shape[0] + 1e-12)
        pc1_cache[ds] = {"pc1_var_share": float(s[0] ** 2 / tot_e)}

    for r in records:
        row = {
            "dataset": r["dataset"],
            "algorithm": r["algorithm"],
            "mode": r.get("mode", "real"),
            "status": r["status"],
            "runtime_sec": r["runtime_seconds"],
            "ari": (r.get("metrics") or {}).get("ari", np.nan),
            "nmi": (r.get("metrics") or {}).get("nmi", np.nan),
            "is_degenerate": (r.get("non_degeneracy") or {}).get("is_degenerate", np.nan),
            "k_effective": (r.get("non_degeneracy") or {}).get("k_effective", np.nan),
            "min_cluster_fraction": (r.get("non_degeneracy") or {}).get("min_cluster_fraction", np.nan),
            "pc1_var_share": pc1_cache.get(r["dataset"], {}).get("pc1_var_share", np.nan),
        }
        for k_s, v_s in (r.get("stability_metrics") or {}).items():
            row[k_s] = v_s
        for k_c, v_c in (r.get("internal_cvis") or {}).items():
            row[k_c] = v_c
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[EXP-B] Saved {len(rows)} records -> {out_csv}", flush=True)


# ---------------------------------------------------------------------------
# EXP C: Large-Scale Tier, Scaling, Inductive Splits, Ablations, Synthetic Noise
# ---------------------------------------------------------------------------
def run_exp_c(seeds: List[int]) -> None:
    print("\n" + "=" * 72 + "\n[EXP C] Large-Scale Tier, Scaling, Inductive, Ablations & Synthetic Curves\n" + "=" * 72, flush=True)

    # C1: Large-scale stress tier (cifar10, covertype, unsw_nb15)
    ls_json = FINAL_DIR / "largescale_3seed.json"
    ls_csv = FINAL_DIR / "largescale_3seed.csv"
    if not ls_json.exists():
        scalable = ["icc_v3", "icc_v2", "icc_v1", "kmeans", "fcag", "fastmvc", "cohirf"]
        infeasible = ["ward", "spectral", "spectral_snn", "standard_consensus", "li_et_al_2019", "fcm", "sparse_kmeans"]
        ls_records: List[Dict[str, Any]] = []
        for ds in LARGE_SCALE_TIER_COHORTS:
            # Skip slow O(NL) cohirf/icc_v1 on 2.28M if >60s timeout
            r_ls = BenchmarkRunner({"algorithms": scalable + infeasible, "datasets": [ds], "seeds": seeds, "max_o_n2_n": 25000, "timeout_seconds": 120.0})
            for algo in scalable + infeasible:
                if ds in ("covertype", "unsw_nb15") and algo in ("cohirf", "icc_v1"):
                    # Keep 1 seed or test with timeout guard cleanly
                    use_seeds = [42]
                else:
                    use_seeds = seeds
                for s in use_seeds:
                    res = r_ls.run_single(ds, algo, s)
                    ls_records.append(asdict(res))
                    ari = res.metrics.get("ari", float("nan"))
                    if res.status != "INFEASIBLE_O_N2" or s == 42:
                        print(f"  [EXP-C1] {ds:12s} | {algo:16s} s={s} {res.status:16s} dt={res.runtime_seconds:6.2f}s ARI={ari:.4f}", flush=True)
            r_ls._dataset_cache.clear()
            gc.collect()
        _save_records(ls_records, ls_json, ls_csv)

    # C2: Empirical sample complexity & memory scaling curve
    sc_csv = FINAL_DIR / "scaling_curve.csv"
    if not sc_csv.exists():
        sc_rows = []
        for n in [500, 1000, 2000, 5000, 10000, 50000, 100000, 500000]:
            X_s, y_s = build_dataset(d_noise=100, k=3, sizes=[n // 3, n // 3, n - 2 * (n // 3)], noise_seed=42)
            X_s = X_s.astype(np.float32 if n >= 50000 else np.float64)
            dense_mb = (n * n * 4) / (1024.0 * 1024.0)
            for m_name in (["Standard_Consensus", "ICC_v2", "ICC_v3"] if n <= 10000 else ["ICC_v2", "ICC_v3"]):
                tracemalloc.start()
                t0 = time.perf_counter()
                if m_name == "Standard_Consensus":
                    from icc.baselines.consensus import run_standard_consensus
                    pred, _, _ = run_standard_consensus(X_s, 3, seed=42)
                    b_mb = dense_mb
                elif m_name == "ICC_v2":
                    mod = InvariantCoreConsensusV2(n_clusters=3, random_state=42)
                    pred = mod.fit_predict(X_s)
                    b_mb = mod.B_norm_.nbytes / (1024.0 * 1024.0) if mod.B_norm_ is not None else np.nan
                else:
                    mod = InvariantCoreConsensusV3(n_clusters=3, random_state=42)
                    pred = mod.fit_predict(X_s)
                    b_mb = mod.B_norm_.nbytes / (1024.0 * 1024.0) if mod.B_norm_ is not None else np.nan
                dt = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                ari = float(adjusted_rand_score(y_s, pred))
                sc_rows.append({
                    "N": n, "method": m_name, "time_sec": dt,
                    "graph_mb": b_mb, "dense_mb": dense_mb,
                    "peak_traced_mb": peak / (1024.0 * 1024.0), "ari": ari,
                })
                print(f"  [EXP-C2] N={n:6d} {m_name:18s} dt={dt:6.2f}s graph={b_mb:7.2f}MB peak={peak/(1024*1024):7.1f}MB ARI={ari:.4f}", flush=True)
            del X_s, y_s
            gc.collect()
        pd.DataFrame(sc_rows).to_csv(sc_csv, index=False)

    # C3: 10x 80/20 Inductive out-of-sample generalization
    ind_csv = FINAL_DIR / "inductive_10split.csv"
    if not ind_csv.exists():
        ind_ds = ["leukemia", "srbct", "ovarian", "mll_armstrong", "lung_gordon", "tcga_pancan_uci401", "digits_10c", "mice_protein", "har", "dry_bean"]
        probe = BenchmarkRunner({"algorithms": [], "datasets": [], "seeds": [42]})
        ind_rows = []
        for ds in ind_ds:
            X, y, k, _, _ = probe._load_and_prepare_dataset(ds, 42)
            sss = StratifiedShuffleSplit(n_splits=10, test_size=0.20, random_state=42)
            for split_id, (tr, te) in enumerate(sss.split(X, y)):
                X_tr, X_te, y_tr, y_te = X[tr], X[te], y[tr], y[te]
                # ICC-v3
                m3 = InvariantCoreConsensusV3(n_clusters=k, random_state=42 + split_id).fit(X_tr)
                p3 = m3.predict(X_te)
                ind_rows.append({"dataset": ds, "split": split_id, "method": "ICC_v3", "test_ari": float(adjusted_rand_score(y_te, p3))})
                # ICC-v2
                m2 = InvariantCoreConsensusV2(n_clusters=k, random_state=42 + split_id).fit(X_tr)
                p2 = m2.predict(X_te)
                ind_rows.append({"dataset": ds, "split": split_id, "method": "ICC_v2", "test_ari": float(adjusted_rand_score(y_te, p2))})
                # K-Means inductive
                from sklearn.cluster import KMeans
                km = KMeans(n_clusters=k, n_init=10, random_state=42 + split_id).fit(X_tr)
                ind_rows.append({"dataset": ds, "split": split_id, "method": "K-Means", "test_ari": float(adjusted_rand_score(y_te, km.predict(X_te)))})
                # 1-NN extension of spectral / oracle RF reference
                nn = NearestNeighbors(n_neighbors=1).fit(X_tr)
                nn_idx = nn.kneighbors(X_te, return_distance=False).ravel()
                ind_rows.append({"dataset": ds, "split": split_id, "method": "ICC_v3_1NN", "test_ari": float(adjusted_rand_score(y_te, m3.labels_[nn_idx]))})
                rf = RandomForestClassifier(n_estimators=100, random_state=42 + split_id, n_jobs=2).fit(X_tr, y_tr)
                ind_rows.append({"dataset": ds, "split": split_id, "method": "RF_Oracle", "test_ari": float(adjusted_rand_score(y_te, rf.predict(X_te)))})
            print(f"  [EXP-C3] {ds:18s} 10 inductive splits done.", flush=True)
        pd.DataFrame(ind_rows).to_csv(ind_csv, index=False)

    # C4a: Controlled ICC-v3 module ablations across 12 representative cohorts
    abl_csv = FINAL_DIR / "ablations_3seed.csv"
    if not abl_csv.exists():
        abl_ds = list(BIOMED_SIX_COHORTS) + ["mll_armstrong", "lung_gordon", "digits_10c", "mice_protein", "isolet", "yale_b"]
        variants = {
            "Full_ICC_v3": {},
            "No_Bimodal_Pool": {"use_bimodal_pool": False},
            "No_SNN_Spectral": {"use_snn_spectral": False},
            "No_Balanced_SVD": {"use_balanced_svd": False},
            "No_PC1_Guard": {"use_pc1_guard": False},
            "No_K_Scaled_Anchors": {"use_k_scaled_anchors": False},
            "No_HBGF_Consensus": {"use_consensus_fusion": False},
        }
        probe = BenchmarkRunner({"algorithms": [], "datasets": [], "seeds": [42]})
        abl_rows = []
        for ds in abl_ds:
            X, y, k, _, _ = probe._load_and_prepare_dataset(ds, 42)
            for vname, vkw in variants.items():
                for s in seeds:
                    t0 = time.perf_counter()
                    m = InvariantCoreConsensusV3(n_clusters=k, random_state=s, **vkw).fit(X)
                    dt = time.perf_counter() - t0
                    ext = evaluate_all(y, m.labels_)
                    abl_rows.append({
                        "dataset": ds, "variant": vname, "seed": s,
                        "ari": ext["ari"], "nmi": ext["nmi"], "runtime_sec": dt,
                    })
            print(f"  [EXP-C4a] {ds:16s} ablations done.", flush=True)
        pd.DataFrame(abl_rows).to_csv(abl_csv, index=False)

    # C4b: Synthetic noise curves across noise distributions (Gaussian, Student-t, Zero-Inflated)
    syn_csv = FINAL_DIR / "synthetic_noise_curves.csv"
    if not syn_csv.exists():
        syn_rows = []
        for nkind in ["gaussian", "student_t", "sparse", "correlated"]:
            for d_n in [0, 50, 200, 500, 1000, 2000, 5000, 10000]:
                for s in [42, 43, 44]:
                    X_syn, y_syn = build_dataset(d_noise=d_n, noise_kind=nkind, noise_seed=s, sizes=[40, 40, 40], k=3, signal_dim=5)
                    r_syn = BenchmarkRunner({"algorithms": ["kmeans", "ward", "standard_consensus", "icc_v2", "icc_v3"], "datasets": [], "seeds": [s]})
                    for algo in ["kmeans", "ward", "standard_consensus", "icc_v2", "icc_v3"]:
                        lbl, meta = r_syn._execute_algorithm(algo, X_syn, 3, s)
                        ext = evaluate_all(y_syn, lbl)
                        cvis = evaluate_internal_cvis(X_syn, lbl, algo, model_meta=meta, k_target=3, seed=s)
                        syn_rows.append({
                            "noise_kind": nkind, "d_noise": d_n, "seed": s, "algorithm": algo,
                            "ari": ext["ari"], "nmi": ext["nmi"],
                            "silhouette": cvis.get("silhouette", np.nan),
                            "knn_modularity": cvis.get("knn_modularity", np.nan),
                        })
        pd.DataFrame(syn_rows).to_csv(syn_csv, index=False)
        print(f"[EXP-C4b] Saved synthetic noise curves -> {syn_csv}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--only", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    args = parser.parse_args()

    seeds = [42, 43, 44]
    if "A" in args.only:
        run_exp_a(seeds, workers=args.workers)
    if "B" in args.only:
        run_exp_b(workers=args.workers)
    if "C" in args.only:
        run_exp_c(seeds)
    print("\nALL REQUESTED EXPERIMENTS FINISHED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    main()
