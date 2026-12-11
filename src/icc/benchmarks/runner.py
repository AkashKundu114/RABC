"""
Unified Experiment Runner for ICC benchmark evaluations.

Supports:
- Primary, Biomed-6, and Large-Scale cohorts via icc.datasets.registry.load_dataset
- Zero-leakage train/subsample preprocessing via ZeroLeakagePreprocessor
- O(N^2), memory (OOM), and per-run timeout guards
- External clustering metrics + algorithm-matched internal CVIs + non-degeneracy screen
- Optional subsample stability evaluation and column-permuted null control mode
- Unified JSON + per-cell CSV + Friedman/Nemenyi/Wilcoxon-Holm ranking summary exports
"""

import concurrent.futures
import inspect
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml

from ..algorithms import get_algorithm
from ..consensus.icc import InvariantCoreConsensusV2
from ..consensus.rabc import RABC
from ..data.preprocessing import build_dataset
from ..data.registry import load_dataset
from ..datasets.preprocessing import ZeroLeakagePreprocessor
from ..evaluation.metrics import (
    adjusted_rand_score,
    evaluate_all,
    evaluate_internal_cvis,
)
from ..stats.testing import friedman_iman_davenport, pairwise_wilcoxon_holm
from ..utils.helpers import Timer, configure_logging, set_seed

logger = configure_logging()

_O_N2_ALGORITHMS = {
    "standard_consensus",
    "li_et_al_2019",
    "icc_v1",
    "ward",
    "spectral",
    "spectral_snn",
    "leiden_snn",
    "leiden",
}

_NON_DEG_KEYS = {
    "k_effective",
    "min_cluster_fraction",
    "cluster_balance_entropy",
    "is_degenerate",
    "noise_fraction",
}


def _canonical_algo_name(algorithm_name: str) -> str:
    norm = algorithm_name.strip().lower().replace("-", "_").replace(" ", "_")
    if norm.startswith("run_single_"):
        norm = norm[len("run_single_") :]
    elif norm.startswith("run_"):
        norm = norm[len("run_") :]
    if norm == "k_means":
        norm = "kmeans"
    elif norm in ("gac", "icc"):
        norm = "icc_v2"
    elif norm == "leiden":
        norm = "leiden_snn"
    return norm


def _sanitize_metadata_for_json(model_meta: Any) -> Dict[str, Any]:
    """Strip large array artifacts and coerce NumPy scalars into JSON-safe types."""
    if model_meta is None:
        return {}
    raw = dict(getattr(model_meta, "_data", model_meta)) if not isinstance(model_meta, dict) else dict(model_meta)
    clean: Dict[str, Any] = {}
    skip_array_keys = {
        "embedding",
        "U_emb",
        "bipartite_B",
        "B_norm",
        "affinity_graph",
        "linkage_Z",
        "centroids",
        "membership_proba",
        "feature_weights",
        "feature_scores",
        "stability",
        "selected_features",
        "core_indices",
        "anchor_indices",
    }
    for k, v in raw.items():
        if k in skip_array_keys:
            if isinstance(v, np.ndarray):
                clean[f"{k}_shape"] = list(v.shape)
            continue
        if isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating,)):
            val = float(v)
            clean[k] = val if np.isfinite(val) else None
        elif isinstance(v, (np.bool_,)):
            clean[k] = bool(v)
        elif isinstance(v, np.ndarray):
            if v.size <= 32:
                clean[k] = v.tolist()
            else:
                clean[f"{k}_shape"] = list(v.shape)
        elif isinstance(v, dict):
            clean[str(k)] = {str(dk): (float(dv) if isinstance(dv, np.floating) else int(dv) if isinstance(dv, np.integer) else dv) for dk, dv in v.items()}
        elif isinstance(v, (str, int, float, bool)) or v is None:
            clean[k] = v
        elif isinstance(v, (list, tuple)):
            if len(v) <= 64:
                clean[k] = [int(x) if isinstance(x, np.integer) else float(x) if isinstance(x, np.floating) else x for x in v]
    return clean


@dataclass
class BenchmarkResult:
    """Container for a single benchmark evaluation run."""

    dataset: str
    algorithm: str
    seed: int
    n_samples: int
    n_features: int
    k_clusters: int
    runtime_seconds: float
    metrics: Dict[str, float]
    status: str = "SUCCESS"
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    internal_cvis: Dict[str, Any] = field(default_factory=dict)
    non_degeneracy: Dict[str, Any] = field(default_factory=dict)
    stability_metrics: Dict[str, Any] = field(default_factory=dict)
    metric_geometry: str = "euclidean"


class BenchmarkRunner:
    """
    Executes benchmark clustering evaluations across algorithms, datasets, and seeds.

    Parameters
    ----------
    config : dict or str or Path
        Configuration dictionary or path to a YAML configuration file.
    output_dir : str or Path, optional
        Directory where experiment results will be serialized.
    """

    def __init__(
        self,
        config: Union[Dict[str, Any], str, Path],
        output_dir: Optional[Union[str, Path]] = None,
    ):
        if isinstance(config, (str, Path)):
            with open(config, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
        else:
            self.config = dict(config)

        self.output_dir = Path(output_dir or self.config.get("output_dir", "results/experiments"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.algorithms = self.config.get("algorithms", ["icc_v2", "kmeans", "spectral", "ward"])
        self.datasets = self.config.get("datasets", ["synthetic_gaussian"])
        self.seeds = self.config.get("seeds", [42])

        self.max_o_n2_n = int(self.config.get("max_o_n2_n", 25000))
        self.timeout_seconds: Optional[float] = (
            float(self.config["timeout_seconds"]) if self.config.get("timeout_seconds") else None
        )
        self.stability_mode = bool(self.config.get("stability_mode", False))
        self.n_stability_subsamples = int(self.config.get("n_stability_subsamples", 5))
        self.stability_subsample_frac = float(self.config.get("stability_subsample_frac", 0.8))
        self.null_mode = bool(self.config.get("null_mode", False))
        self.subsample_n: Optional[int] = (
            int(self.config["subsample_n"]) if self.config.get("subsample_n") else None
        )
        self.cohorts_dir: Optional[str] = self.config.get("cohorts_dir")

        self._dataset_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, int, str, bool]] = {}

    def _load_and_prepare_dataset(
        self,
        dataset_name: str,
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, int, str, bool]:
        """
        Load dataset and apply zero-leakage train/subsample preprocessing
        and optional column-permuted null control.
        Returns (X, y, k, metric_geometry, was_raw_preprocessed).
        """
        sub_seed = int(self.config.get("subsample_seed", seed)) if self.subsample_n is not None else 0
        null_seed = (seed + 99991) if self.null_mode else 0
        cache_key = (dataset_name, self.subsample_n, sub_seed, self.null_mode, null_seed)
        if cache_key in self._dataset_cache:
            return self._dataset_cache[cache_key]

        # Evict prior cached datasets to keep peak RAM bounded across large tiers
        if len(self._dataset_cache) >= 2:
            self._dataset_cache.clear()

        if dataset_name.startswith("synthetic"):
            noise_dim = int(self.config.get("synthetic_noise_dim", 500))
            n_per = int(self.config.get("synthetic_n_per_cluster", 50))
            k = int(self.config.get("synthetic_k", 3))
            X_raw, y = build_dataset(
                n_per_cluster=n_per,
                k=k,
                signal_dim=2,
                noise_dim=noise_dim,
                noise_kind="gaussian",
                seed=seed,
            )
            metric_geometry = "euclidean"
            std_flag = True
            needs_prep = True
        else:
            load_kwargs: Dict[str, Any] = {"preprocess": False}
            if self.cohorts_dir is not None:
                load_kwargs["cohorts_dir"] = self.cohorts_dir
            try:
                X_raw, y, meta = load_dataset(dataset_name, **load_kwargs)
            except TypeError:
                X_raw, y, meta = load_dataset(dataset_name)
            k = int(meta.get("n_classes", meta.get("K", len(np.unique(y)))))
            metric_geometry = str(
                meta.get("metric_geometry", "cosine" if dataset_name.strip().lower() == "newsgroups20" else "euclidean")
            )
            std_flag = dataset_name.strip().lower() != "newsgroups20"
            needs_prep = not bool(meta.get("preprocessed", True)) or (self.subsample_n is not None)

        # Label-blind subsampling BEFORE zero-leakage preprocessing fit
        if self.subsample_n is not None and X_raw.shape[0] > self.subsample_n:
            rng_sub = np.random.default_rng(sub_seed)
            idx = rng_sub.choice(X_raw.shape[0], size=self.subsample_n, replace=False)
            idx.sort()
            X_raw = X_raw[idx]
            y = y[idx]
            k = int(len(np.unique(y)))

        if needs_prep:
            # Keep float32 safely for large N or when input is already float32
            prep = ZeroLeakagePreprocessor(standardize=std_flag)
            X = prep.fit_transform(X_raw)
        else:
            X = np.asarray(X_raw)

        # Preserve float32 up to N=20000 and for large N>=50000 without redundant float64 cast
        if X.dtype not in (np.float32, np.float64):
            target_dt = np.float32 if X.shape[0] >= 50000 else np.float64
            X = np.asarray(X, dtype=target_dt)

        if self.null_mode:
            rng_null = np.random.default_rng(null_seed)
            X = X.copy()
            n_rows = X.shape[0]
            for j in range(X.shape[1]):
                X[:, j] = X[rng_null.permutation(n_rows), j]

        entry = (X, np.asarray(y, dtype=np.int64), k, metric_geometry, needs_prep)
        self._dataset_cache[cache_key] = entry
        return entry

    def _execute_algorithm(
        self,
        algorithm_name: str,
        X: np.ndarray,
        k: int,
        seed: int,
    ) -> Tuple[np.ndarray, Any]:
        """Dispatch and execute algorithm on matrix X."""
        algo_norm = _canonical_algo_name(algorithm_name)
        if algo_norm in ("rabc", "icc_v3"):
            rabc_cfg = dict(self.config.get("rabc") or self.config.get("icc_v3") or {}) if isinstance(self.config, dict) else {}
            valid_params = set(inspect.signature(RABC.__init__).parameters.keys())
            filtered_kwargs = {key: val for key, val in rabc_cfg.items() if key in valid_params and key not in ("self", "n_clusters", "random_state")}
            rabc_model = RABC(
                n_clusters=k,
                random_state=seed,
                **filtered_kwargs,
            )
            labels = rabc_model.fit_predict(X)
            rabc_meta: Dict[str, Any] = {
                "method": algo_norm,
                "selected_view": rabc_model.selected_view_,
                "n_samples": X.shape[0],
                "n_features": X.shape[1],
                "n_clusters": k,
                "n_anchors": rabc_model.n_anchors_used_,
                "n_base": rabc_model.n_base_models,
                "n_core": len(rabc_model.core_indices_) if rabc_model.core_indices_ is not None else 0,
                "embedding": rabc_model.U_emb_,
                "bipartite_B": rabc_model.B_norm_,
                "selected_features": rabc_model.selected_features_,
                "centroids": rabc_model.anchor_centroids_,
                "stability": rabc_model.stability_,
                "feature_scores": rabc_model.feature_scores_,
                "status": "SUCCESS",
            }
            return np.asarray(labels), rabc_meta

        if algo_norm == "icc_v2":
            icc_cfg = dict(self.config.get("icc_v2") or {}) if isinstance(self.config, dict) else {}
            valid_params = set(inspect.signature(InvariantCoreConsensusV2.__init__).parameters.keys())
            filtered_kwargs = {key: val for key, val in icc_cfg.items() if key in valid_params and key not in ("self", "n_clusters", "random_state")}
            icc2_model = InvariantCoreConsensusV2(
                n_clusters=k,
                random_state=seed,
                **filtered_kwargs,
            )
            labels = icc2_model.fit_predict(X)
            icc2_meta: Dict[str, Any] = {
                "method": "icc_v2",
                "n_samples": X.shape[0],
                "n_features": X.shape[1],
                "n_clusters": k,
                "n_anchors": icc2_model.n_anchors,
                "n_base": icc2_model.n_base_models,
                "n_core": len(icc2_model.core_indices_) if icc2_model.core_indices_ is not None else 0,
                "embedding": icc2_model.U_emb_,
                "bipartite_B": icc2_model.B_norm_,
                "selected_features": icc2_model.selected_features_,
                "centroids": icc2_model.anchor_centroids_,
                "stability": icc2_model.stability_,
                "feature_scores": icc2_model.feature_scores_,
                "status": "SUCCESS",
            }
            return np.asarray(labels), icc2_meta

        algo_fn = get_algorithm(algorithm_name)
        extra_kwargs: Dict[str, Any] = {}
        try:
            sig_params = inspect.signature(algo_fn).parameters
            if "allow_fallback" in sig_params and "leiden_allow_fallback" in self.config:
                extra_kwargs["allow_fallback"] = bool(self.config["leiden_allow_fallback"])
        except Exception:
            pass

        res = algo_fn(X, k, seed=seed, **extra_kwargs)
        if isinstance(res, tuple):
            labels = res[0]
            model_meta = res[2] if len(res) > 2 else {}
        else:
            labels = res
            model_meta = {}
        return np.asarray(labels), model_meta

    def _compute_subsample_stability(
        self,
        X: np.ndarray,
        labels_full: np.ndarray,
        algorithm_name: str,
        k: int,
        seed: int,
    ) -> Dict[str, Any]:
        """Compute subsample stability via pairwise overlap ARI across repeated subsamples."""
        n = X.shape[0]
        sub_size = max(k + 2, int(round(self.stability_subsample_frac * n)))
        if sub_size >= n or n < k + 4:
            return {}

        rng = np.random.default_rng(seed + 1337)
        sub_runs: List[Tuple[np.ndarray, np.ndarray]] = []
        full_vs_sub_aris: List[float] = []

        for r in range(self.n_stability_subsamples):
            sub_idx = rng.choice(n, size=sub_size, replace=False)
            sub_idx.sort()
            try:
                sub_labels, sub_meta = self._execute_algorithm(algorithm_name, X[sub_idx], k, seed=seed + r + 1)
                meta_map = dict(getattr(sub_meta, "_data", sub_meta)) if not isinstance(sub_meta, dict) else sub_meta
                if str(meta_map.get("status", "")).startswith("UNAVAILABLE"):
                    continue
                sub_runs.append((sub_idx, sub_labels))
                full_vs_sub_aris.append(adjusted_rand_score(labels_full[sub_idx], sub_labels))
            except Exception:
                continue

        pair_aris: List[float] = []
        for i in range(len(sub_runs)):
            idx_i, lab_i = sub_runs[i]
            for j in range(i + 1, len(sub_runs)):
                idx_j, lab_j = sub_runs[j]
                _, pos_i, pos_j = np.intersect1d(idx_i, idx_j, assume_unique=True, return_indices=True)
                if len(pos_i) >= max(4, k):
                    pair_aris.append(adjusted_rand_score(lab_i[pos_i], lab_j[pos_j]))

        return {
            "subsample_pairwise_ari_mean": float(np.mean(pair_aris)) if pair_aris else float("nan"),
            "subsample_pairwise_ari_std": float(np.std(pair_aris)) if pair_aris else float("nan"),
            "full_vs_subsample_ari_mean": float(np.mean(full_vs_sub_aris)) if full_vs_sub_aris else float("nan"),
            "stability_n_subsamples": len(sub_runs),
        }

    def run_single(
        self,
        dataset_name: str,
        algorithm_name: str,
        seed: int,
    ) -> BenchmarkResult:
        """Execute a single combination of dataset, algorithm, and seed."""
        set_seed(seed)

        # 1. Load & zero-leakage preprocess dataset
        try:
            X, y, k, metric_geometry, _ = self._load_and_prepare_dataset(dataset_name, seed)
        except Exception as e:
            logger.error(f"Failed to load dataset '{dataset_name}': {e}")
            return BenchmarkResult(
                dataset=dataset_name,
                algorithm=algorithm_name,
                seed=seed,
                n_samples=0,
                n_features=0,
                k_clusters=0,
                runtime_seconds=0.0,
                metrics={},
                status="FAILED_DATA_LOAD",
                error_message=str(e),
            )

        n_samples, n_features = X.shape
        algo_norm = _canonical_algo_name(algorithm_name)

        # 2. Enforce O(N^2) guard
        if algo_norm in _O_N2_ALGORITHMS and n_samples > self.max_o_n2_n:
            msg = (
                f"Algorithm '{algorithm_name}' requires O(N^2) memory/compute, "
                f"exceeding max_o_n2_n={self.max_o_n2_n} (N={n_samples})."
            )
            logger.warning(msg)
            return BenchmarkResult(
                dataset=dataset_name,
                algorithm=algorithm_name,
                seed=seed,
                n_samples=n_samples,
                n_features=n_features,
                k_clusters=k,
                runtime_seconds=0.0,
                metrics={},
                status="INFEASIBLE_O_N2",
                error_message=msg,
                metadata={"null_mode": self.null_mode},
                metric_geometry=metric_geometry,
            )

        # 3. Execute algorithm (with optional timeout & OOM guard)
        try:
            with Timer() as timer:
                if self.timeout_seconds is not None and self.timeout_seconds > 0:
                    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                    fut = executor.submit(self._execute_algorithm, algorithm_name, X, k, seed)
                    try:
                        labels, model_meta = fut.result(timeout=self.timeout_seconds)
                    except concurrent.futures.TimeoutError:
                        executor.shutdown(wait=False, cancel_futures=True)
                        return BenchmarkResult(
                            dataset=dataset_name,
                            algorithm=algorithm_name,
                            seed=seed,
                            n_samples=n_samples,
                            n_features=n_features,
                            k_clusters=k,
                            runtime_seconds=float(self.timeout_seconds),
                            metrics={},
                            status="FAILED_TIMEOUT",
                            error_message=f"Run exceeded timeout_seconds={self.timeout_seconds}",
                            metric_geometry=metric_geometry,
                        )
                    finally:
                        executor.shutdown(wait=False)
                else:
                    labels, model_meta = self._execute_algorithm(algorithm_name, X, k, seed)

            runtime = float(timer["elapsed"])

            meta_map = dict(getattr(model_meta, "_data", model_meta)) if not isinstance(model_meta, dict) else model_meta
            if str(meta_map.get("status", "")).startswith("UNAVAILABLE"):
                return BenchmarkResult(
                    dataset=dataset_name,
                    algorithm=algorithm_name,
                    seed=seed,
                    n_samples=n_samples,
                    n_features=n_features,
                    k_clusters=k,
                    runtime_seconds=runtime,
                    metrics={},
                    status="UNAVAILABLE",
                    error_message=str(meta_map.get("status")),
                    metadata=_sanitize_metadata_for_json(model_meta),
                    metric_geometry=metric_geometry,
                )

            # 4. External metrics + algorithm-matched internal CVIs + non-degeneracy screen
            metrics = evaluate_all(y, labels)
            cvis_all = evaluate_internal_cvis(
                X,
                labels,
                algorithm_name,
                model_meta=model_meta,
                metric_geometry=metric_geometry,
                k_target=k,
                seed=seed,
            )
            non_deg = {key: val for key, val in cvis_all.items() if key in _NON_DEG_KEYS}
            internal_cvis = {key: val for key, val in cvis_all.items() if key not in _NON_DEG_KEYS}

            stability_metrics: Dict[str, Any] = {}
            if self.stability_mode:
                stability_metrics = self._compute_subsample_stability(X, labels, algorithm_name, k, seed)

            safe_meta = _sanitize_metadata_for_json(model_meta)
            safe_meta["null_mode"] = self.null_mode

            return BenchmarkResult(
                dataset=dataset_name,
                algorithm=algorithm_name,
                seed=seed,
                n_samples=n_samples,
                n_features=n_features,
                k_clusters=k,
                runtime_seconds=runtime,
                metrics=metrics,
                status="SUCCESS",
                metadata=safe_meta,
                internal_cvis=internal_cvis,
                non_degeneracy=non_deg,
                stability_metrics=stability_metrics,
                metric_geometry=metric_geometry,
            )
        except MemoryError as e:
            logger.error(f"Algorithm '{algorithm_name}' ran out of memory on '{dataset_name}': {e}")
            return BenchmarkResult(
                dataset=dataset_name,
                algorithm=algorithm_name,
                seed=seed,
                n_samples=n_samples,
                n_features=n_features,
                k_clusters=k,
                runtime_seconds=0.0,
                metrics={},
                status="FAILED_OOM",
                error_message=str(e),
                metric_geometry=metric_geometry,
            )
        except Exception as e:
            logger.exception(f"Algorithm '{algorithm_name}' failed on '{dataset_name}' with seed {seed}")
            return BenchmarkResult(
                dataset=dataset_name,
                algorithm=algorithm_name,
                seed=seed,
                n_samples=n_samples,
                n_features=n_features,
                k_clusters=k,
                runtime_seconds=0.0,
                metrics={},
                status="FAILED_EXECUTION",
                error_message=str(e),
                metric_geometry=metric_geometry,
            )

    def run_all(self) -> List[BenchmarkResult]:
        """Execute all configured combinations and save results."""
        results: List[BenchmarkResult] = []
        total = len(self.datasets) * len(self.algorithms) * len(self.seeds)
        logger.info(f"Starting benchmark run: {total} total configurations.")

        for d_name in self.datasets:
            for a_name in self.algorithms:
                for seed in self.seeds:
                    logger.info(f"Running dataset={d_name}, algorithm={a_name}, seed={seed}")
                    res = self.run_single(d_name, a_name, seed)
                    results.append(res)

        self.save_results(results)
        return results

    @staticmethod
    def results_to_dataframe(results: List[BenchmarkResult]) -> pd.DataFrame:
        """Flatten BenchmarkResult objects into a tidy per-cell DataFrame."""
        rows: List[Dict[str, Any]] = []
        for r in results:
            row: Dict[str, Any] = {
                "dataset": r.dataset,
                "algorithm": r.algorithm,
                "seed": r.seed,
                "n_samples": r.n_samples,
                "n_features": r.n_features,
                "k_clusters": r.k_clusters,
                "runtime_seconds": r.runtime_seconds,
                "status": r.status,
                "metric_geometry": r.metric_geometry,
                "error_message": r.error_message,
            }
            for k, v in r.metrics.items():
                row[k] = v
            for k, v in r.non_degeneracy.items():
                row[k] = v
            for k, v in r.internal_cvis.items():
                row[f"cvi_{k}"] = v
            for k, v in r.stability_metrics.items():
                row[k] = v
            rows.append(row)
        return pd.DataFrame(rows)

    def save_results(self, results: List[BenchmarkResult]) -> Path:
        """Serialize benchmark results to JSON."""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        out_file = self.output_dir / f"run_{timestamp}.json"
        data = [asdict(r) for r in results]
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved {len(results)} results to {out_file}")
        return out_file

    def save_csv(self, results: List[BenchmarkResult], out_path: Optional[Union[str, Path]] = None) -> Path:
        """Export per-cell benchmark results to CSV."""
        if out_path is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            csv_file = self.output_dir / f"results_{timestamp}.csv"
        else:
            csv_file = Path(out_path)
            csv_file.parent.mkdir(parents=True, exist_ok=True)
        df = self.results_to_dataframe(results)
        df.to_csv(csv_file, index=False)
        logger.info(f"Saved per-cell CSV ({len(df)} rows) to {csv_file}")
        return csv_file

    @staticmethod
    def compute_ranking_summary(
        results: List[BenchmarkResult],
        metric: str = "ari",
        reference_col: Optional[str] = "icc_v2",
        higher_is_better: bool = True,
    ) -> Dict[str, Any]:
        """Compute Friedman/Iman-Davenport/Nemenyi and pairwise Wilcoxon-Holm rankings."""
        df = BenchmarkRunner.results_to_dataframe(results)
        if df.empty or metric not in df.columns:
            return {}
        pivot = df.pivot_table(index="dataset", columns="algorithm", values=metric, aggfunc="mean")
        if pivot.shape[0] < 2 or pivot.shape[1] < 2:
            return {}
        friedman = friedman_iman_davenport(pivot, higher_is_better=higher_is_better)
        ref = reference_col if (reference_col and reference_col in pivot.columns) else str(friedman["summary_df"].iloc[0]["method"])
        wilcoxon_df = pairwise_wilcoxon_holm(pivot, reference_col=ref, higher_is_better=higher_is_better)
        return {
            "metric": metric,
            "reference": ref,
            "higher_is_better": higher_is_better,
            "pivot": pivot,
            "friedman": friedman,
            "wilcoxon_holm": wilcoxon_df,
        }


# Backward-compatibility aliases
ExperimentResult = BenchmarkResult
ExperimentRunner = BenchmarkRunner
