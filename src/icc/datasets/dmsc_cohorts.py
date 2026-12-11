"""
Standalone DMSC cohort data adapter (reads Parquet/CSV/JSON artifacts directly).

Reads `features.parquet`, `labels.csv`, and `metadata.json` from a configurable
cohorts root directory (`cohorts_dir` argument or `ICC_COHORTS_DIR` env var,
defaulting to `D:\\DMSC_gls\\data\\cohorts`).
Never imports external source code.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .preprocessing import ZeroLeakagePreprocessor

DEFAULT_COHORTS_DIR = Path(r"D:\DMSC_gls\data\cohorts")

BIOMED_SIX_COHORTS: Tuple[str, ...] = (
    "cns",
    "colon",
    "leukemia",
    "ovarian",
    "prostate",
    "srbct",
)

PRIMARY_TIER_COHORTS: Tuple[str, ...] = (
    # High-D (23)
    "cns",
    "colon",
    "leukemia",
    "ovarian",
    "prostate",
    "srbct",
    "arcene",
    "bladderbatch",
    "breast_chin",
    "breast_vantveer",
    "chemo_taxane",
    "dlbcl_shipp",
    "gcm_ramaswamy",
    "gli",
    "lung_bhattacharjee",
    "lung_gordon",
    "lymphoma9",
    "mll_armstrong",
    "smk",
    "tcga_pancan_uci401",
    "ap_breast_prostate",
    "ap_colon_lung",
    "ap_ovary_kidney",
    # Moderate-D/N (3)
    "mol_promoters",
    "zheng68k",
    "madelon",
    # Low-D/N & Mid-scale (19)
    "arrhythmia",
    "breast_cancer_wdbc",
    "dermatology",
    "digits_10c",
    "ecoli",
    "ionosphere",
    "lung_gse31210",
    "mice_protein",
    "parkinsons",
    "qsar_biodeg",
    "thyroid_ann",
    "wine",
    "yale_b",
    "sonar",
    "isolet",
    "indian_pines",
    "har",
    "dry_bean",
    "newsgroups20",
)

LARGE_SCALE_TIER_COHORTS: Tuple[str, ...] = (
    "cifar10",
    "covertype",
    "unsw_nb15",
)

COHORT_ALIASES: Dict[str, str] = {
    "cns": "cns_pomeroy",
    "colon": "colon_alon",
    "leukemia": "leukemia_golub",
    "prostate": "prostate_singh",
    "srbct": "srbct_khan",
    "lymphoma3": "lymphoma3_alizadeh",
}


def get_cohorts_dir(cohorts_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the cohorts directory from explicit argument, ICC_COHORTS_DIR, or default."""
    if cohorts_dir is not None:
        return Path(cohorts_dir)
    env_dir = os.environ.get("ICC_COHORTS_DIR")
    if env_dir:
        return Path(env_dir)
    return DEFAULT_COHORTS_DIR


def resolve_cohort_name(name: str, cohorts_dir: Optional[Union[str, Path]] = None) -> str:
    """Resolve a dataset or alias name to its folder name inside cohorts_dir."""
    root = get_cohorts_dir(cohorts_dir)
    norm = name.strip()
    if (root / norm).is_dir():
        return norm
    lower = norm.lower()
    if (root / lower).is_dir():
        return lower
    if lower in COHORT_ALIASES:
        alias = COHORT_ALIASES[lower]
        if (root / alias).is_dir():
            return alias
    return lower


def has_dmsc_cohort(name: str, cohorts_dir: Optional[Union[str, Path]] = None) -> bool:
    """Return True if a valid cohort directory (features.parquet + labels.csv) exists."""
    root = get_cohorts_dir(cohorts_dir)
    if not root.is_dir():
        return False
    resolved = resolve_cohort_name(name, cohorts_dir=root)
    cdir = root / resolved
    return (cdir / "features.parquet").is_file() and (cdir / "labels.csv").is_file()


def list_dmsc_cohorts(cohorts_dir: Optional[Union[str, Path]] = None) -> List[str]:
    """List all valid cohort directory names available in cohorts_dir."""
    root = get_cohorts_dir(cohorts_dir)
    if not root.is_dir():
        return []
    out: List[str] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and (entry / "features.parquet").is_file() and (entry / "labels.csv").is_file():
            out.append(entry.name)
    return out


def get_dmsc_cohort_info(name: str, cohorts_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Read cohort metadata.json without loading full parquet matrix."""
    root = get_cohorts_dir(cohorts_dir)
    resolved = resolve_cohort_name(name, cohorts_dir=root)
    cdir = root / resolved
    if not cdir.is_dir():
        raise KeyError(f"Cohort '{name}' (resolved '{resolved}') not found in {root}")

    meta_path = cdir / "metadata.json"
    if meta_path.is_file():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = {"dataset_id": resolved}
    return meta


def load_dmsc_cohort(
    name: str,
    cohorts_dir: Optional[Union[str, Path]] = None,
    preprocess: bool = True,
    standardize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Load a cohort from `<cohorts_dir>/<resolved_name>/{features.parquet, labels.csv, metadata.json}`.

    Parameters
    ----------
    name : str
        Cohort identifier or canonical alias (e.g. 'arcene', 'cns', 'cns_pomeroy', 'cifar10').
    cohorts_dir : str or Path, optional
        Override cohorts root directory (defaults to ICC_COHORTS_DIR or D:\\DMSC_gls\\data\\cohorts).
    preprocess : bool, default=True
        If True, applies ZeroLeakagePreprocessor (median impute -> drop zero-var -> standardize).
        Set False to obtain raw unpreprocessed features for custom train/subsample splits.
    standardize : bool, default=True
        Passed to ZeroLeakagePreprocessor when preprocess=True.

    Returns
    -------
    X : np.ndarray of shape (N, D)
    y : np.ndarray of shape (N,), contiguous integer labels in 0..K-1
    metadata : dict
    """
    root = get_cohorts_dir(cohorts_dir)
    resolved = resolve_cohort_name(name, cohorts_dir=root)
    cdir = root / resolved
    feat_path = cdir / "features.parquet"
    label_path = cdir / "labels.csv"

    if not feat_path.is_file() or not label_path.is_file():
        raise KeyError(f"Cohort '{name}' (resolved '{resolved}') not found or incomplete in {root}")

    meta_json = get_dmsc_cohort_info(resolved, cohorts_dir=root)
    df_feat = pd.read_parquet(feat_path)
    df_lab = pd.read_csv(label_path)

    if "label_int" in df_lab.columns:
        raw_y = df_lab["label_int"].to_numpy()
    elif "label" in df_lab.columns:
        raw_y = df_lab["label"].to_numpy()
    else:
        raw_y = df_lab.iloc[:, -1].to_numpy()

    y = LabelEncoder().fit_transform(raw_y).astype(np.int64)

    n_rows = len(df_feat)
    raw_dtype = np.float32 if n_rows >= 50000 else np.float64
    X_raw = df_feat.to_numpy(dtype=raw_dtype, copy=False)

    dropped_zv = 0
    if preprocess:
        prep = ZeroLeakagePreprocessor(standardize=standardize)
        X = prep.fit_transform(X_raw)
        dropped_zv = int((prep.n_features_in_ or 0) - (prep.n_features_out_ or 0))
    else:
        X = X_raw

    n_samples, n_features = X.shape
    k_true = int(len(np.unique(y)))
    metric_geometry = "cosine" if name.strip().lower() == "newsgroups20" else "euclidean"

    metadata: Dict[str, Any] = {
        "name": name,
        "cohort_dir_name": resolved,
        "N": int(n_samples),
        "D": int(n_features),
        "K": k_true,
        "n_classes": k_true,
        "d_over_n": round(float(n_features / max(1, n_samples)), 4),
        "source": meta_json.get("source", "dmsc_cohorts"),
        "description": f"DMSC cohort '{resolved}' (N={n_samples}, D={n_features}, K={k_true})",
        "metric_geometry": metric_geometry,
        "preprocessed": bool(preprocess),
        "dropped_zero_var_cols": dropped_zv,
        "dtype": str(X.dtype),
    }
    return X, y, metadata


__all__ = [
    "DEFAULT_COHORTS_DIR",
    "BIOMED_SIX_COHORTS",
    "PRIMARY_TIER_COHORTS",
    "LARGE_SCALE_TIER_COHORTS",
    "COHORT_ALIASES",
    "get_cohorts_dir",
    "resolve_cohort_name",
    "has_dmsc_cohort",
    "list_dmsc_cohorts",
    "get_dmsc_cohort_info",
    "load_dmsc_cohort",
]
