"""
Unit tests for standalone DMSC cohort adapter, ZeroLeakagePreprocessor,
and canonical Primary / Large-Scale tier dataset loading.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from icc.datasets import (
    BIOMED_SIX_COHORTS,
    LARGE_SCALE_TIER_COHORTS,
    PRIMARY_TIER_COHORTS,
    ZeroLeakagePreprocessor,
    get_dataset_info,
    has_dmsc_cohort,
    list_datasets,
    load_dataset,
    load_dmsc_cohort,
)
from icc.datasets.dmsc_cohorts import DEFAULT_COHORTS_DIR


def test_canonical_cohort_lists_deduplicated():
    assert len(BIOMED_SIX_COHORTS) == 6
    assert len(set(BIOMED_SIX_COHORTS)) == 6
    assert set(BIOMED_SIX_COHORTS).issubset(set(PRIMARY_TIER_COHORTS))

    assert len(PRIMARY_TIER_COHORTS) == 45
    assert len(set(PRIMARY_TIER_COHORTS)) == 45

    assert len(LARGE_SCALE_TIER_COHORTS) == 3
    assert set(LARGE_SCALE_TIER_COHORTS) == {"cifar10", "covertype", "unsw_nb15"}
    assert set(PRIMARY_TIER_COHORTS).isdisjoint(set(LARGE_SCALE_TIER_COHORTS))


def test_zero_leakage_preprocessor_fit_transform():
    # Col 0: normal with NaN -> median of [1, 3, 5] = 3.0
    # Col 1: zero-variance in train -> dropped even if test varies
    # Col 2: all-NaN in train -> median fallback 0.0 -> zero-variance -> dropped
    # Col 3: informative varying column
    X_train = np.array(
        [
            [1.0, 7.0, np.nan, 10.0],
            [np.nan, 7.0, np.nan, 20.0],
            [3.0, 7.0, np.nan, 30.0],
            [5.0, 7.0, np.nan, 40.0],
        ],
        dtype=np.float64,
    )
    X_test = np.array(
        [
            [np.nan, 999.0, 100.0, 50.0],
            [9.0, -999.0, 200.0, 10.0],
        ],
        dtype=np.float64,
    )

    prep = ZeroLeakagePreprocessor(standardize=True)
    X_tr = prep.fit_transform(X_train)
    assert X_tr.shape == (4, 2)
    assert not np.isnan(X_tr).any()
    np.testing.assert_allclose(X_tr.mean(axis=0), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(X_tr.std(axis=0), [1.0, 1.0], atol=1e-12)

    # Test data must NOT modify train statistics, and train dropped cols remain dropped
    X_te = prep.transform(X_test)
    assert X_te.shape == (2, 2)
    assert not np.isnan(X_te).any()
    # First entry of col 0 in test was NaN -> imputed to train median (3.0), which equals train mean (3.0) -> 0.0
    assert X_te[0, 0] == pytest.approx(0.0, abs=1e-12)
    # Second entry of col 3 in test is 10.0 -> identical to X_train[0, 3]
    assert X_te[1, 1] == pytest.approx(X_tr[0, 1], abs=1e-12)

    # Unstandardized mode (e.g. TF-IDF)
    prep_nostd = ZeroLeakagePreprocessor(standardize=False)
    X_tr_nostd = prep_nostd.fit_transform(X_train)
    assert X_tr_nostd[1, 0] == pytest.approx(3.0)  # median imputed
    assert X_tr_nostd[0, 1] == pytest.approx(10.0)


def test_zero_leakage_preprocessor_large_n_float32():
    rng = np.random.default_rng(42)
    X_big = rng.normal(loc=5.0, scale=2.0, size=(50005, 6)).astype(np.float64)
    X_big[:, 2] = 1.0  # zero-variance column
    prep = ZeroLeakagePreprocessor(standardize=True, large_n_threshold=50000)
    X_out = prep.fit_transform(X_big)
    assert X_out.dtype == np.float32
    assert X_out.shape == (50005, 5)
    np.testing.assert_allclose(X_out.mean(axis=0), 0.0, atol=1e-3)
    np.testing.assert_allclose(X_out.std(axis=0), 1.0, atol=1e-3)


def test_dmsc_cohort_adapter_env_and_explicit_dir(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    cohort_dir = tmp_path / "toy_cohort"
    cohort_dir.mkdir()
    df_feat = pd.DataFrame(
        {
            "f0": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0],
            "f1": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],  # zero variance
            "f2": [10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
        }
    )
    df_feat.to_parquet(cohort_dir / "features.parquet", index=False)
    pd.DataFrame({"sample_id": [f"s{i}" for i in range(6)], "label_int": [10, 10, 10, 20, 20, 20]}).to_csv(
        cohort_dir / "labels.csv", index=False
    )
    with open(cohort_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"dataset_id": "toy_cohort", "n_samples": 6, "n_features": 3, "k_true": 2, "source": "unit"}, f)

    monkeypatch.setenv("ICC_COHORTS_DIR", str(tmp_path))
    assert has_dmsc_cohort("toy_cohort")
    X, y, meta = load_dataset("toy_cohort")
    assert X.shape == (6, 2)  # f1 dropped
    assert not np.isnan(X).any()
    assert set(y) == {0, 1}
    assert meta["K"] == 2
    assert meta["dropped_zero_var_cols"] == 1

    # Raw unpreprocessed mode
    X_raw, _, meta_raw = load_dmsc_cohort("toy_cohort", cohorts_dir=tmp_path, preprocess=False)
    assert X_raw.shape == (6, 3)
    assert np.isnan(X_raw).any()
    assert meta_raw["preprocessed"] is False


def test_no_runtime_imports_from_external_dmsc_src():
    src_root = Path(__file__).resolve().parents[2] / "src"
    for py_file in src_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "DMSC_gls\\src" not in text and "DMSC_gls/src" not in text
        assert "DMSC_gls.src" not in text


@pytest.mark.skipif(not DEFAULT_COHORTS_DIR.is_dir(), reason="D:\\DMSC_gls\\data\\cohorts not present")
def test_real_primary_and_biomed6_cohorts_resolve_offline():
    # Confirm YAML list_datasets remains 13 for registry compatibility
    assert len(list_datasets()) == 13

    # Test Biomed-6 via load_dataset (including cns, ovarian, prostate, srbct aliases)
    for ds in BIOMED_SIX_COHORTS:
        X, y, meta = load_dataset(ds)
        assert X.ndim == 2 and len(y) == X.shape[0]
        assert not np.isnan(X).any()
        assert len(np.unique(y)) >= 2

    # Test cohorts with NaNs and zero-variance columns
    X_arr, y_arr, meta_arr = load_dataset("arrhythmia")
    assert X_arr.shape[0] == 452
    assert X_arr.shape[1] < 279  # 17 zero-var cols dropped
    assert not np.isnan(X_arr).any()

    # Test explicit alias and non-primary DMSC cohort
    X_lym, y_lym, _ = load_dataset("lymphoma3_alizadeh")
    assert X_lym.shape[0] == 66 and not np.isnan(X_lym).any()

    # Check every one of the 45 Primary Tier & 3 Large-Scale Tier datasets resolves metadata
    for ds in PRIMARY_TIER_COHORTS + LARGE_SCALE_TIER_COHORTS:
        info = get_dataset_info(ds)
        assert info.expected_N > 0 and info.expected_D > 0 and info.expected_K >= 2

    # Load sonar and madelon from offline cache
    for ds in ("sonar", "madelon", "newsgroups20"):
        X_c, y_c, _ = load_dataset(ds)
        assert X_c.ndim == 2 and len(y_c) == X_c.shape[0]
