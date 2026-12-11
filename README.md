# RABC: Regime-Adaptive Bipartite Consensus & High-Dimensional Cluster Diagnostics

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

> **Paper:** *"Regime-Adaptive Bipartite Consensus and Native-Space Validity Auditing for High-Dimensional Unsupervised Learning"*

---

## 1. Overview & Key Contributions

1. **Diagnostic Audit of High-Dimensional Cluster Stability ($D \gg N$):**
   Across six high-dimensional biomedical cohorts (`cns`, `colon`, `leukemia`, `ovarian`, `prostate`, `srbct`; $D/N \in [27.8, 123.5]$; $30 \times 80\%$ stratified subsamples across $M=14$ algorithms), real subsample stability (median `0.481`) separates from column-permuted nulls (median `0.018`) yet correlates weakly with external ARI ($\rho = 0.20, p = 0.058$), while Ambient Euclidean Silhouette correlates *negatively* with ARI ($\rho = -0.32$). Pairing stability with permuted nulls, Rule ($\text{i}'$) degeneracy screening, and **algorithm-matched native-space internal CVIs** resolves these validation blind spots.
2. **RABC (*Regime-Adaptive Bipartite Consensus*):**
   A strictly unsupervised (`fit(X)` / `predict(X_query)` using only `X` and `K`), dataset-agnostic, $O(NL)$-memory algorithm combining:
   - Zero-variance filtering and directional sparse-ray detection ($\zeta_0 \ge 0.70$)
   - Marchenko–Pastur denoised SVD and occupancy-adjusted winsorized Sarle bimodality gating
   - Multi-geometry Jaccard-SNN ($N \le 3{,}200$) and $O(NL)$ $K$-scaled Anchor Bipartite Transfer-Cut ($N > 3{,}200$) across Euclidean ($E$), Spherical ($S$), Square-Root Balanced ($B$), and Equalized ($U$) views
   - View-native internal selection with binary rank-1 PC1 confounder & strong-manifold guards, HBGF fusion, exact $O(N)$ determinacy, and inductive 1-NN/centroid out-of-sample assignment.
3. **Omnibus Benchmark & Million-Scale Results:**
   - **45 Deduplicated Primary Tier Cohorts ($M=14$, 3 seeds):** Friedman $\chi^2 = 72.71$ ($p = 2.53 \times 10^{-10}$, $\text{CD}_{0.05} = 2.958$); **RABC ranks #1** (mean rank **`4.46`**, median `3.0`, Top-1 on `16/45`), beating all 13 baselines under Holm-corrected Wilcoxon tests ($p_{\text{holm}} \le 0.013$). Excluding `FastMVC*` ($M=13$), RABC remains #1 (mean rank **`4.19`**).
   - **Large-Scale Stress Tier:** Completes `cifar10` ($N=60\text{k}$) in `4.60 s` ($\text{ARI}=0.839$), `covertype` ($N=581\text{k}$) in `23.4 s`, and `unsw_nb15` ($N=2.28\text{M}$) in `60.8 s`.

---

## 2. Installation & Quickstart

```bash
git clone https://github.com/AkashKundu114/RABC.git
cd RABC
pip install -e .
```

```python
import numpy as np
from rabc import RABC, run_rabc

X = np.random.randn(500, 2000)
model = RABC(n_clusters=3, random_state=42).fit(X)
labels = model.labels_
test_labels = model.predict(np.random.randn(50, 2000))
```

---

## 3. Dataset Sources (Data Availability)

All 45 Primary Tier and 3 Large-Scale Stress Tier cohorts are publicly accessible from their upstream repositories:
- **OpenML** (clinical microarrays & tabular benchmarks): <https://www.openml.org>
- **UCI Machine Learning Repository** (`arcene`, `arrhythmia`, `dermatology`, `dry_bean`, `ecoli`, `har`, `ionosphere`, `isolet`, `madelon`, `mice_protein`, `newsgroups20`, `parkinsons`, `qsar_biodeg`, `sonar`, `thyroid_ann`, `wine`, `covertype`): <https://archive.ics.uci.edu>
- **CuMiDa Cancer Microarray Repository** (`ap_*`, `breast_*`, `chemo_taxane`, `dlbcl_shipp`, `gcm_ramaswamy`, `gli`, `lung_*`, `lymphoma9`, `mll_armstrong`, `smk`): <https://sbcb.inf.ufrgs.br/cumida>
- **10x Genomics PBMC68k**: <https://www.10xgenomics.com/datasets>
- **CIFAR-10**: <https://www.cs.toronto.edu/~kriz/cifar.html>
- **UNSW-NB15**: <https://research.unsw.edu.au/projects/unsw-nb15-dataset>
- **Indian Pines (UPV/EHU)**: <http://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes>
- **Extended Yale B**: <http://vision.ucsd.edu/~leekc/ExtYaleDatabase/ExtYaleB.html>

---

## 4. Reproducing Tests, Results, Tables, and Figures

```bash
# Run full unit & regression test suite
pytest tests --no-cov -q

# Regenerate LaTeX tables & statistics from results/final/
python scripts/make_stats.py

# Regenerate all 300-DPI figures from results/final/
python scripts/generate_figures.py
```

---

## 5. License

Released under the [MIT License](LICENSE).
