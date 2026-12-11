#!/usr/bin/env python3
"""
CLI evaluation and statistical ranking generator for ICC experiment results.

Usage:
    python scripts/evaluate.py --results results/experiments/run_*.json
    python scripts/evaluate.py --results results/experiments/run_*.json --metric ari --reference icc_v2 --output-csv summary.csv
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icc.stats.testing import friedman_iman_davenport, pairwise_wilcoxon_holm
from icc.utils import configure_logging

logger = configure_logging()


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate and summarize benchmark results.")
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Path to JSON results file.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="ari",
        help="Metric name for Friedman/Nemenyi/Wilcoxon ranking (default: ari).",
    )
    parser.add_argument(
        "--reference",
        type=str,
        default="icc_v2",
        help="Reference algorithm for pairwise Wilcoxon-Holm comparisons (default: icc_v2).",
    )
    parser.add_argument(
        "--lower-is-better",
        action="store_true",
        help="Treat selected metric as lower-is-better (e.g., davies_bouldin, knn_ncut).",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        help="Optional path to export per-(dataset, algorithm) summary CSV table.",
    )
    parser.add_argument(
        "--output-ranking-csv",
        type=str,
        help="Optional path to export Friedman/Nemenyi rank summary CSV.",
    )
    parser.add_argument(
        "--output-ranking-json",
        type=str,
        help="Optional path to export full Friedman/Nemenyi/Wilcoxon-Holm ranking JSON.",
    )
    return parser.parse_args()


def flatten_results(data: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for item in data:
        metrics = item.get("metrics", {}) or {}
        cvis = item.get("internal_cvis", {}) or {}
        non_deg = item.get("non_degeneracy", {}) or {}
        stab = item.get("stability_metrics", {}) or {}
        row: Dict[str, Any] = {
            "dataset": item.get("dataset"),
            "algorithm": item.get("algorithm"),
            "seed": item.get("seed"),
            "n_samples": item.get("n_samples", np.nan),
            "n_features": item.get("n_features", np.nan),
            "k_clusters": item.get("k_clusters", np.nan),
            "ari": metrics.get("ari", np.nan),
            "nmi": metrics.get("nmi", np.nan),
            "ami": metrics.get("ami", np.nan),
            "v_measure": metrics.get("v_measure", np.nan),
            "fm_index": metrics.get("fm_index", np.nan),
            "runtime_sec": item.get("runtime_seconds", 0.0),
            "status": item.get("status"),
            "is_degenerate": non_deg.get("is_degenerate", np.nan),
            "k_effective": non_deg.get("k_effective", np.nan),
            "min_cluster_fraction": non_deg.get("min_cluster_fraction", np.nan),
        }
        for k, v in cvis.items():
            row[k] = v
        for k, v in stab.items():
            row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    results_path = Path(args.results)
    if not results_path.exists():
        logger.error(f"Results file '{results_path}' does not exist.")
        sys.exit(1)

    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    df = flatten_results(data)
    print("\n=== Experiment Results Summary ===")
    agg_spec = {
        "ari": ["mean", "std"],
        "nmi": ["mean", "std"],
        "runtime_sec": "mean",
    }
    if "silhouette" in df.columns and df["silhouette"].notna().any():
        agg_spec["silhouette"] = "mean"
    summary = df.groupby(["dataset", "algorithm"]).agg(agg_spec).round(4)
    print(summary)

    if args.output_csv:
        out_csv = Path(args.output_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_csv)
        logger.info(f"Summary exported to {out_csv}")

    metric_col = args.metric
    if metric_col in df.columns:
        pivot = df.pivot_table(index="dataset", columns="algorithm", values=metric_col, aggfunc="mean")
        if pivot.shape[0] >= 2 and pivot.shape[1] >= 2:
            higher_is_better = not args.lower_is_better
            friedman = friedman_iman_davenport(pivot, higher_is_better=higher_is_better)
            ref = args.reference if args.reference in pivot.columns else str(friedman["summary_df"].iloc[0]["method"])
            wilc_df = pairwise_wilcoxon_holm(pivot, reference_col=ref, higher_is_better=higher_is_better)

            print(f"\n=== Friedman / Iman-Davenport & Nemenyi CD ({metric_col}) ===")
            print(
                f"Datasets={friedman['n_datasets']}, Methods={friedman['n_methods']}, "
                f"chi2={friedman['chi2']:.4f} (p={friedman['p_friedman']:.4e}), "
                f"F={friedman['f_stat']:.4f} (p={friedman['p_iman_davenport']:.4e}), "
                f"Nemenyi CD(0.05)={friedman['nemenyi_cd_05']:.4f}"
            )
            print(friedman["summary_df"].round(4).to_string(index=False))
            print(f"\n=== Pairwise Wilcoxon-Holm vs '{ref}' ===")
            print(wilc_df.round(4).to_string(index=False))

            if args.output_ranking_csv:
                r_csv = Path(args.output_ranking_csv)
                r_csv.parent.mkdir(parents=True, exist_ok=True)
                friedman["summary_df"].to_csv(r_csv, index=False)
                w_csv = r_csv.with_name(f"{r_csv.stem}_wilcoxon_holm.csv")
                wilc_df.to_csv(w_csv, index=False)
                logger.info(f"Ranking CSVs exported to {r_csv} and {w_csv}")

            if args.output_ranking_json:
                r_json = Path(args.output_ranking_json)
                r_json.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "metric": metric_col,
                    "reference": ref,
                    "higher_is_better": higher_is_better,
                    "n_datasets": friedman["n_datasets"],
                    "n_methods": friedman["n_methods"],
                    "chi2": friedman["chi2"],
                    "p_friedman": friedman["p_friedman"],
                    "f_stat": friedman["f_stat"],
                    "p_iman_davenport": friedman["p_iman_davenport"],
                    "nemenyi_cd_05": friedman["nemenyi_cd_05"],
                    "ranks": friedman["summary_df"].to_dict(orient="records"),
                    "wilcoxon_holm": wilc_df.to_dict(orient="records"),
                }
                with open(r_json, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                logger.info(f"Ranking JSON exported to {r_json}")
        else:
            logger.info("Skipping Friedman/Wilcoxon ranking summary (requires >= 2 datasets and >= 2 algorithms).")


if __name__ == "__main__":
    main()
