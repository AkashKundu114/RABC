#!/usr/bin/env python3
"""
Parallelized, memory-guarded primary-tier baseline runner (45 deduplicated cohorts).
Separates GPU-bound DEC runs sequentially to prevent CUDA contention while
running CPU baselines safely across bounded worker pools with checkpointing.
"""

import argparse
import concurrent.futures
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icc.benchmarks.runner import BenchmarkResult, BenchmarkRunner
from icc.datasets.dmsc_cohorts import PRIMARY_TIER_COHORTS

CPU_BASELINES = [
    "kmeans",
    "ward",
    "spectral",
    "fcm",
    "gmm",
    "sparse_kmeans",
    "standard_consensus",
    "li_et_al_2019",
    "cohirf",
    "fcag",
    "icc_v1",
    "icc_v2",
    "spectral_snn",
    "fastmvc",
]
GPU_BASELINES = ["dec"]


def _run_isolated_cell(
    dataset: str,
    algo: str,
    seed: int,
    max_o_n2_n: int,
    timeout_sec: float,
    omp_threads: int = 4,
) -> Dict[str, Any]:
    """Run one (dataset, algo, seed) in an isolated subprocess with hard timeout & thread limits."""
    code = f"""
import json, sys
from pathlib import Path
from dataclasses import asdict
sys.path.insert(0, r"{str(ROOT / 'src')}")
from icc.benchmarks.runner import BenchmarkRunner

runner = BenchmarkRunner({{"algorithms": ["{algo}"], "datasets": ["{dataset}"], "seeds": [{seed}], "max_o_n2_n": {max_o_n2_n}}})
res = runner.run_single("{dataset}", "{algo}", {seed})
print("__RES_JSON__" + json.dumps(asdict(res)), flush=True)
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["OPENBLAS_NUM_THREADS"] = str(omp_threads)
    env["MKL_NUM_THREADS"] = str(omp_threads)

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith("__RES_JSON__"):
                return json.loads(line[len("__RES_JSON__") :])
        dt = time.perf_counter() - t0
        err_tail = ((proc.stderr or proc.stdout or "").strip().splitlines() or ["Process failed"])[-1]
        status = (
            "FAILED_OOM"
            if ("MemoryError" in (proc.stderr or "") or proc.returncode in (-9, 137, 3221225725))
            else "FAILED_EXECUTION"
        )
        return {
            "dataset": dataset,
            "algorithm": algo,
            "seed": seed,
            "n_samples": 0,
            "n_features": 0,
            "k_clusters": 0,
            "runtime_seconds": round(dt, 3),
            "metrics": {},
            "status": status,
            "error_message": err_tail[:300],
            "metadata": {},
            "internal_cvis": {},
            "non_degeneracy": {},
            "stability_metrics": {},
            "metric_geometry": "euclidean",
        }
    except subprocess.TimeoutExpired:
        return {
            "dataset": dataset,
            "algorithm": algo,
            "seed": seed,
            "n_samples": 0,
            "n_features": 0,
            "k_clusters": 0,
            "runtime_seconds": float(timeout_sec),
            "metrics": {},
            "status": "FAILED_TIMEOUT",
            "error_message": f"Exceeded {timeout_sec}s",
            "metadata": {},
            "internal_cvis": {},
            "non_degeneracy": {},
            "stability_metrics": {},
            "metric_geometry": "euclidean",
        }


def _run_small_dataset_cpu(args_tuple: Tuple[str, List[str], List[int], int]) -> List[Dict[str, Any]]:
    """Run all pending (algo, seed) pairs for a small dataset (N <= 5000) inside one worker."""
    ds, algos, seeds, max_o_n2_n = args_tuple
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    runner = BenchmarkRunner({"algorithms": algos, "datasets": [ds], "seeds": seeds, "max_o_n2_n": max_o_n2_n})
    out: List[Dict[str, Any]] = []
    for algo in algos:
        for seed in seeds:
            res = runner.run_single(ds, algo, seed)
            out.append(asdict(res))
    runner._dataset_cache.clear()
    gc.collect()
    return out


def _save_all(records: List[Dict[str, Any]], out_json: Path, out_csv: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    objs = [BenchmarkResult(**r) for r in records]
    df = BenchmarkRunner.results_to_dataframe(objs)
    df.to_csv(out_csv, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run primary-tier baseline benchmarks.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--max-o-n2-n", type=int, default=25000)
    parser.add_argument("--timeout", type=float, default=75.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-stem", type=str, default="results/discovery/baselines_primary_3seed")
    args = parser.parse_args()

    out_json = ROOT / f"{args.out_stem}.json"
    out_csv = ROOT / f"{args.out_stem}.csv"
    seeds = args.seeds

    records: List[Dict[str, Any]] = []
    done_keys = set()
    if out_json.exists():
        with open(out_json, "r", encoding="utf-8") as f:
            records = json.load(f)
        for r in records:
            done_keys.add((r["dataset"], r["algorithm"], int(r["seed"])))
        print(f"Resuming from {len(records)} existing records.", flush=True)

    # Partition datasets by size for safe parallelism
    small_ds: List[str] = []
    mid_ds: List[str] = []
    heavy_ds: List[str] = []

    probe_runner = BenchmarkRunner({"algorithms": [], "datasets": [], "seeds": [seeds[0]]})
    for ds in PRIMARY_TIER_COHORTS:
        X_tmp, _, k_tmp, _, _ = probe_runner._load_and_prepare_dataset(ds, seeds[0])
        N_ds, D_ds = X_tmp.shape
        del X_tmp
        probe_runner._dataset_cache.clear()
        if N_ds >= 15000 or N_ds * D_ds >= 50_000_000:
            heavy_ds.append(ds)
        elif N_ds >= 5000:
            mid_ds.append(ds)
        else:
            small_ds.append(ds)
    gc.collect()

    print(
        f"Dataset tiers: small={len(small_ds)}, mid={len(mid_ds)}, heavy={len(heavy_ds)} | seeds={seeds}",
        flush=True,
    )
    t_start = time.perf_counter()

    # 1. Parallel CPU execution on small datasets (N < 5000)
    small_tasks = []
    for ds in small_ds:
        pending_algos = sorted({a for a in CPU_BASELINES for s in seeds if (ds, a, s) not in done_keys})
        if pending_algos:
            small_tasks.append((ds, pending_algos, seeds, args.max_o_n2_n))

    if small_tasks:
        print(f"[Stage 1] Running CPU baselines on {len(small_tasks)} small datasets ({args.workers} workers)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            fut_map = {ex.submit(_run_small_dataset_cpu, t): t[0] for t in small_tasks}
            for fut in concurrent.futures.as_completed(fut_map):
                ds = fut_map[fut]
                batch_recs = fut.result()
                added = 0
                for rec in batch_recs:
                    key = (rec["dataset"], rec["algorithm"], int(rec["seed"]))
                    if key not in done_keys:
                        records.append(rec)
                        done_keys.add(key)
                        added += 1
                _save_all(records, out_json, out_csv)
                print(f"  [small] {ds:22s} +{added} records (elapsed {time.perf_counter()-t_start:.1f}s)", flush=True)

    # 2. Mid-scale datasets (5000 <= N < 15000) with 2 isolated subprocess workers
    for ds in mid_ds:
        pending = [(a, s) for a in CPU_BASELINES for s in seeds if (ds, a, s) not in done_keys]
        if not pending:
            continue
        print(f"[Stage 2] Mid-scale {ds} ({len(pending)} CPU cells, 2 workers)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
            futs = {
                ex.submit(_run_isolated_cell, ds, a, s, args.max_o_n2_n, args.timeout, 8): (a, s)
                for a, s in pending
            }
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                key = (rec["dataset"], rec["algorithm"], int(rec["seed"]))
                if key not in done_keys:
                    records.append(rec)
                    done_keys.add(key)
                ari = rec.get("metrics", {}).get("ari", float("nan"))
                print(
                    f"  [mid] {ds} | {rec['algorithm']:18s} s={rec['seed']} {rec['status']:16s} dt={rec['runtime_seconds']:5.1f}s ARI={ari:.4f}",
                    flush=True,
                )
        _save_all(records, out_json, out_csv)

    # 3. Heavy datasets (newsgroups20) with 2 isolated subprocess workers + hard timeout
    for ds in heavy_ds:
        pending = [(a, s) for a in CPU_BASELINES for s in seeds if (ds, a, s) not in done_keys]
        if not pending:
            continue
        print(f"[Stage 3] Heavy {ds} ({len(pending)} CPU cells, timeout={args.timeout}s, 2 workers)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
            futs = {
                ex.submit(_run_isolated_cell, ds, a, s, args.max_o_n2_n, args.timeout, 8): (a, s)
                for a, s in pending
            }
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                key = (rec["dataset"], rec["algorithm"], int(rec["seed"]))
                if key not in done_keys:
                    records.append(rec)
                    done_keys.add(key)
                ari = rec.get("metrics", {}).get("ari", float("nan"))
                print(
                    f"  [heavy] {ds} | {rec['algorithm']:18s} s={rec['seed']} {rec['status']:16s} dt={rec['runtime_seconds']:5.1f}s ARI={ari:.4f}",
                    flush=True,
                )
        _save_all(records, out_json, out_csv)

    # 4. Sequential GPU execution for DEC across all 45 datasets
    dec_runner = BenchmarkRunner({"algorithms": GPU_BASELINES, "datasets": list(PRIMARY_TIER_COHORTS), "seeds": seeds, "max_o_n2_n": args.max_o_n2_n})
    for ds in PRIMARY_TIER_COHORTS:
        pending_seeds = [s for s in seeds if (ds, "dec", s) not in done_keys]
        if not pending_seeds:
            continue
        for s in pending_seeds:
            res = dec_runner.run_single(ds, "dec", s)
            rec = asdict(res)
            records.append(rec)
            done_keys.add((ds, "dec", s))
            ari = rec.get("metrics", {}).get("ari", float("nan"))
            print(f"  [gpu-dec] {ds:20s} s={s} {rec['status']:16s} dt={rec['runtime_seconds']:5.1f}s ARI={ari:.4f}", flush=True)
        dec_runner._dataset_cache.clear()
        gc.collect()
        _save_all(records, out_json, out_csv)

    _save_all(records, out_json, out_csv)
    print(f"ALL DONE: {len(records)} records in {time.perf_counter()-t_start:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
