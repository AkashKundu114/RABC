#!/usr/bin/env python3
"""
CLI experiment runner for ICC clustering benchmarks.

Usage:
    python scripts/run.py --config configs/default.yaml
    python scripts/run.py --tier biomed6 --algorithms icc_v2 kmeans ward --seeds 42 43 44
    python scripts/run.py --tier primary --stability-mode --output-csv results/primary.csv
"""

import argparse
import json
import sys
from pathlib import Path

# Ensure src is on python path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icc.benchmarks import BenchmarkRunner
from icc.datasets.dmsc_cohorts import (
    BIOMED_SIX_COHORTS,
    LARGE_SCALE_TIER_COHORTS,
    PRIMARY_TIER_COHORTS,
)
from icc.utils import configure_logging

logger = configure_logging()

_TIER_MAP = {
    "biomed6": list(BIOMED_SIX_COHORTS),
    "primary": list(PRIMARY_TIER_COHORTS),
    "largescale": list(LARGE_SCALE_TIER_COHORTS),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run ICC clustering benchmark experiments.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/experiments",
        help="Directory to save experiment results.",
    )
    parser.add_argument(
        "--tier",
        choices=["primary", "biomed6", "largescale"],
        help="Run a canonical cohort tier (primary=45, biomed6=6, largescale=3).",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        help="Override list of algorithms to execute.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="Override list of datasets to evaluate.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="Override list of random seeds.",
    )
    parser.add_argument(
        "--stability-mode",
        action="store_true",
        help="Enable repeated subsample stability evaluation.",
    )
    parser.add_argument(
        "--null-mode",
        action="store_true",
        help="Enable column-permuted null control mode.",
    )
    parser.add_argument(
        "--subsample-n",
        type=int,
        default=None,
        help="Optional label-blind subsample cap before zero-leakage preprocessing.",
    )
    parser.add_argument(
        "--max-o-n2-n",
        type=int,
        default=None,
        help="Maximum N for O(N^2) algorithms before marking INFEASIBLE_O_N2 (default: 25000).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Optional per-run timeout in seconds.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Optional path to export per-cell CSV results.",
    )
    parser.add_argument(
        "--ranking-metric",
        type=str,
        default="ari",
        help="Metric to rank algorithms in summary export (default: ari).",
    )
    parser.add_argument(
        "--reference",
        type=str,
        default="icc_v2",
        help="Reference algorithm for pairwise Wilcoxon-Holm comparison (default: icc_v2).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.exists() and (ROOT / args.config).exists():
        config_path = ROOT / args.config

    override_config = {}
    if config_path.exists():
        runner = BenchmarkRunner(config_path, output_dir=args.output_dir)
    else:
        logger.warning(f"Config '{config_path}' not found, using default settings.")
        runner = BenchmarkRunner(override_config, output_dir=args.output_dir)

    if args.algorithms:
        runner.algorithms = args.algorithms
    if args.tier:
        runner.datasets = _TIER_MAP[args.tier]
    if args.datasets:
        runner.datasets = args.datasets
    if args.seeds:
        runner.seeds = args.seeds
    if args.stability_mode:
        runner.stability_mode = True
    if args.null_mode:
        runner.null_mode = True
    if args.subsample_n is not None:
        runner.subsample_n = int(args.subsample_n)
    if args.max_o_n2_n is not None:
        runner.max_o_n2_n = int(args.max_o_n2_n)
    if args.timeout is not None:
        runner.timeout_seconds = float(args.timeout)

    logger.info(
        f"Running algorithms={runner.algorithms} on {len(runner.datasets)} dataset(s) "
        f"with seeds={runner.seeds}, stability_mode={runner.stability_mode}, null_mode={runner.null_mode}"
    )
    results = runner.run_all()
    csv_path = runner.save_csv(results, out_path=args.output_csv)

    ranking = runner.compute_ranking_summary(
        results,
        metric=args.ranking_metric,
        reference_col=args.reference,
        higher_is_better=True,
    )
    if ranking:
        rank_csv = csv_path.with_name(f"{csv_path.stem}_ranking_summary.csv")
        wilc_csv = csv_path.with_name(f"{csv_path.stem}_wilcoxon_holm.csv")
        rank_json = csv_path.with_name(f"{csv_path.stem}_ranking.json")
        ranking["friedman"]["summary_df"].to_csv(rank_csv, index=False)
        ranking["wilcoxon_holm"].to_csv(wilc_csv, index=False)
        payload = {
            "metric": ranking["metric"],
            "reference": ranking["reference"],
            "n_datasets": ranking["friedman"]["n_datasets"],
            "n_methods": ranking["friedman"]["n_methods"],
            "chi2": ranking["friedman"]["chi2"],
            "p_friedman": ranking["friedman"]["p_friedman"],
            "f_stat": ranking["friedman"]["f_stat"],
            "p_iman_davenport": ranking["friedman"]["p_iman_davenport"],
            "nemenyi_cd_05": ranking["friedman"]["nemenyi_cd_05"],
            "ranks": ranking["friedman"]["summary_df"].to_dict(orient="records"),
            "wilcoxon_holm": ranking["wilcoxon_holm"].to_dict(orient="records"),
        }
        with open(rank_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"Exported ranking summaries to {rank_csv}, {wilc_csv}, {rank_json}")

    logger.info(f"Completed {len(results)} experiment runs successfully.")


if __name__ == "__main__":
    main()
