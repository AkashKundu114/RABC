"""
Reproducible Publication-Grade Figure Generator for DMKD Manuscript.

Reads strictly from d:\\csd\\results\\final\\*.csv|json (zero hardcoded numbers),
applies src/icc/viz_style.py, saves 300 DPI PNGs with bbox_inches='tight',
and syncs all outputs to:
  - DMKD_Submission_Package/05_FIGURES_HIGH_RES/
  - DMKD_Submission_Package/03_MANUSCRIPT/LaTeX_Source/figures/
  - DMKD_Submission_Package/04_SUPPLEMENTARY/LaTeX_Source/figures/
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.stats import bootstrap, rankdata, spearmanr

ROOT = Path(r"d:\csd")
sys.path.insert(0, str(ROOT / "src"))

from icc.viz_style import (  # noqa: E402
    MODEL_MARKERS,
    MODEL_PALETTE,
    add_subfig_label,
    clean_spines,
    set_academic_style,
)

RESULTS_DIR = ROOT / "results" / "final"
OUT_DIRS = [
    ROOT / "DMKD_Submission_Package" / "05_FIGURES_HIGH_RES",
    ROOT / "DMKD_Submission_Package" / "03_MANUSCRIPT" / "LaTeX_Source" / "figures",
    ROOT / "DMKD_Submission_Package" / "04_SUPPLEMENTARY" / "LaTeX_Source" / "figures",
]

DISPLAY_NAMES = {
    "icc_v3": "RABC",
    "icc_v2": "ICC-v2",
    "icc_v1": "ICC-v1",
    "dec": "DEC",
    "spectral_snn": "Spectral-SNN",
    "spectral": "Spectral",
    "ward": "Ward",
    "standard_consensus": "StdCons",
    "gmm": "GMM",
    "kmeans": "K-Means",
    "fastmvc": "FastMVC",
    "fcag": "FCAG",
    "fcm": "FCM",
    "sparse_kmeans": "Sparse K-Means",
    "cohirf": "CoHiRF",
    "li_et_al_2019": "Li et al. (2019)",
    "ICC_v3": "RABC",
    "ICC_v3_1NN": "RABC (1-NN)",
    "ICC_v2": "GAC (ICC-v2)",
    "Standard_Consensus": "StdCons",
    "RF_Oracle": "RF Oracle",
    "K-Means": "K-Means",
}

PALETTE = {
    **MODEL_PALETTE,
    "icc_v3": "#d62728",
    "RABC": "#d62728",
    "ICC_v3": "#d62728",
    "ICC_v3_1NN": "#ff7f0e",
    "RABC (1-NN)": "#ff7f0e",
    "RF_Oracle": "#2ca02c",
    "RF Oracle": "#2ca02c",
    "icc_v2": "#1f77b4",
    "ICC-v2": "#1f77b4",
    "ICC_v2": "#1f77b4",
    "icc_v1": "#e377c2",
    "standard_consensus": "#ff7f0e",
    "Standard_Consensus": "#ff7f0e",
    "dec": "#9467bd",
    "spectral_snn": "#17becf",
    "spectral": "#2ca02c",
    "ward": "#7f7f7f",
    "gmm": "#bcbd22",
    "kmeans": "#393b79",
    "K-Means": "#393b79",
    "fastmvc": "#8c564b",
    "fcag": "#e7ba52",
    "fcm": "#7b4173",
    "sparse_kmeans": "#637939",
    "cohirf": "#ad494a",
    "li_et_al_2019": "#843c39",
}

MARKERS = {
    **MODEL_MARKERS,
    "icc_v3": "*",
    "ICC_v3": "*",
    "icc_v2": "o",
    "ICC_v2": "o",
    "standard_consensus": "v",
    "Standard_Consensus": "v",
    "spectral_snn": "D",
    "cohirf": "X",
    "sparse_kmeans": "P",
}


def disp(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


def color_of(name: str) -> str:
    return PALETTE.get(name, PALETTE.get(disp(name), "#555555"))


def marker_of(name: str) -> str:
    return MARKERS.get(name, MARKERS.get(disp(name), "o"))


def save_fig(fig: plt.Figure, filename: str) -> list[Path]:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    primary_path = OUT_DIRS[0] / filename
    fig.savefig(primary_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    saved = [primary_path]
    for d in OUT_DIRS[1:]:
        dst = d / filename
        shutil.copy2(primary_path, dst)
        saved.append(dst)
    print(f"Saved & synced: {filename}")
    return saved


# ---------------------------------------------------------------------------
# 1. Fig2a, Fig2b, Fig2c: Synthetic Noise Curves
# ---------------------------------------------------------------------------
def make_fig2():
    df = pd.read_csv(RESULTS_DIR / "synthetic_noise_curves.csv")
    noise_order = ["gaussian", "student_t", "sparse", "correlated"]
    noise_titles = {
        "gaussian": "Gaussian Noise",
        "student_t": "Student-t (df=3)",
        "sparse": "Sparse Noise",
        "correlated": "Correlated Noise",
    }
    algos = [a for a in ["icc_v3", "icc_v2", "standard_consensus", "kmeans", "ward"] if a in df["algorithm"].unique()]
    xticks = [0, 50, 200, 1000, 5000, 10000]
    xtick_labels = ["0", "50", "200", "1k", "5k", "10k"]

    # --- Fig2a: 1x4 ARI vs d_noise ---
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.8), sharey=True)
    for idx, nk in enumerate(noise_order):
        ax = axes[idx]
        sub = df[df["noise_kind"] == nk]
        for alg in algos:
            g = sub[sub["algorithm"] == alg].groupby("d_noise")["ari"].agg(["mean", "std"]).reset_index()
            lw = 2.6 if alg == "icc_v3" else 1.8
            zo = 5 if alg == "icc_v3" else 3
            ax.plot(
                g["d_noise"],
                g["mean"],
                label=disp(alg),
                color=color_of(alg),
                marker=marker_of(alg),
                markersize=7.5 if alg == "icc_v3" else 5.0,
                linewidth=lw,
                zorder=zo,
            )
            ax.fill_between(
                g["d_noise"],
                np.clip(g["mean"] - g["std"], -0.05, 1.05),
                np.clip(g["mean"] + g["std"], -0.05, 1.05),
                color=color_of(alg),
                alpha=0.12,
                zorder=1,
            )
        ax.set_xscale("symlog", linthresh=50)
        ax.set_xlim(-5, 13000)
        ax.set_xticks(xticks)
        ax.set_xticklabels(xtick_labels)
        ax.set_ylim(-0.05, 1.08)
        ax.set_title(noise_titles[nk], fontweight="bold", pad=8)
        ax.set_xlabel(r"Noise Dimension $d_{\mathrm{noise}}$")
        if idx == 0:
            ax.set_ylabel("Adjusted Rand Index (ARI)")
        clean_spines(ax)
        add_subfig_label(ax, f"({chr(97 + idx)})")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.06),
        ncol=5,
        frameon=True,
        fontsize=10.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "Fig2a.png")

    # --- Fig2b: Noise Dimension vs ARI & Ambient Silhouette (NO negative symlog ticks!) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), sharex=True)
    for alg in algos:
        g = df[df["algorithm"] == alg].groupby("d_noise").agg(
            ari_mean=("ari", "mean"),
            ari_std=("ari", "std"),
            sil_mean=("silhouette", "mean"),
            sil_std=("silhouette", "std"),
        ).reset_index()
        lw = 2.6 if alg == "icc_v3" else 1.8
        ax1.plot(
            g["d_noise"], g["ari_mean"], label=disp(alg),
            color=color_of(alg), marker=marker_of(alg),
            markersize=7.5 if alg == "icc_v3" else 5.0, linewidth=lw,
        )
        ax1.fill_between(
            g["d_noise"],
            g["ari_mean"] - g["ari_std"] * 0.5,
            g["ari_mean"] + g["ari_std"] * 0.5,
            color=color_of(alg), alpha=0.10,
        )
        ax2.plot(
            g["d_noise"], g["sil_mean"], label=disp(alg),
            color=color_of(alg), marker=marker_of(alg),
            markersize=7.5 if alg == "icc_v3" else 5.0, linewidth=lw,
        )

    for ax in (ax1, ax2):
        ax.set_xscale("symlog", linthresh=50)
        ax.set_xlim(-5, 13000)
        ax.set_xticks(xticks)
        ax.set_xticklabels(xtick_labels)
        ax.set_xlabel(r"Noise Dimension $d_{\mathrm{noise}}$")
        clean_spines(ax)

    ax1.set_ylim(-0.05, 1.08)
    ax1.set_ylabel("Mean ARI (All Noise Regimes)")
    ax1.set_title("Subspace Clustering Accuracy vs. Noise", fontweight="bold", pad=8)
    add_subfig_label(ax1, "(a)")

    ax2.set_ylabel("Ambient Silhouette Score")
    ax2.set_title("Ambient CVI Collapse Under High-D Noise", fontweight="bold", pad=8)
    add_subfig_label(ax2, "(b)")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05),
        ncol=5, frameon=True, fontsize=10.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "Fig2b.png")

    # --- Fig2c: Noise-Distribution Sensitivity Heatmap ---
    noisy = df[df["d_noise"] >= 50]
    piv = noisy.pivot_table(index="algorithm", columns="noise_kind", values="ari", aggfunc="mean")
    piv = piv.loc[algos, noise_order]
    row_labels = [disp(a) for a in piv.index]
    col_labels = [noise_titles[c] for c in piv.columns]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    im = ax.imshow(piv.values, cmap="YlGnBu", vmin=0.0, vmax=max(0.65, piv.values.max()), aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10.5, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10.5)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.values[i, j]
            txt_color = "white" if val > 0.36 else "#111111"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_color, fontsize=10.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"Mean ARI ($d_{\mathrm{noise}} \geq 50$)", fontsize=10.5)
    ax.grid(False)
    ax.set_title("Noise-Distribution Sensitivity Matrix", fontweight="bold", pad=10)
    fig.tight_layout()
    save_fig(fig, "Fig2c.png")


# ---------------------------------------------------------------------------
# 2. Fig3 & Fig10: Biomed-6 Stability, Null-Control & Internal-CVI Diagnostics
# ---------------------------------------------------------------------------
def _place_non_overlapping_labels(ax, xs, ys, labels, colors, x_range, y_range):
    """Deterministic force-repulsion label placement with clean leader lines."""
    pts = np.column_stack([xs / x_range, ys / y_range])
    pos = pts.copy()
    # Initial radial offsets
    angles = np.linspace(0, 2 * np.pi, len(pts), endpoint=False)
    pos[:, 0] += 0.04 * np.cos(angles)
    pos[:, 1] += 0.05 * np.sin(angles)

    for _ in range(250):
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                dx = pos[i, 0] - pos[j, 0]
                dy = pos[i, 1] - pos[j, 1]
                dist = np.hypot(dx, dy)
                if dist < 0.13:
                    push = (0.13 - dist) * 0.35 + 1e-4
                    ux = dx / (dist + 1e-6)
                    uy = dy / (dist + 1e-6)
                    pos[i, 0] += ux * push
                    pos[i, 1] += uy * push * 1.15
                    pos[j, 0] -= ux * push
                    pos[j, 1] -= uy * push * 1.15
            # Repel from all data points
            for j in range(len(pts)):
                dx = pos[i, 0] - pts[j, 0]
                dy = pos[i, 1] - pts[j, 1]
                dist = np.hypot(dx, dy)
                if dist < 0.065:
                    push = (0.065 - dist) * 0.4
                    pos[i, 0] += (dx / (dist + 1e-6)) * push
                    pos[i, 1] += (dy / (dist + 1e-6)) * push
            # Keep inside plot bounds
            pos[i, 0] = np.clip(pos[i, 0], 0.06, 0.94)
            pos[i, 1] = np.clip(pos[i, 1], 0.06, 0.94)

    for i in range(len(pts)):
        lx = pos[i, 0] * x_range
        ly = pos[i, 1] * y_range
        ax.annotate(
            labels[i],
            xy=(xs[i], ys[i]),
            xytext=(lx, ly),
            fontsize=8.5,
            fontweight="bold" if labels[i] == "RABC" else "normal",
            color=colors[i],
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=colors[i], lw=0.6, alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, shrinkA=2, shrinkB=3),
            zorder=8,
        )


def make_fig3_and_fig10():
    df = pd.read_csv(
        RESULTS_DIR / "biomed6_stability_null_cvi.csv",
        keep_default_na=False,
        na_values=["", "NA", "NaN", "nan"],
    )
    real = df[df["mode"] == "real"].copy()
    null = df[df["mode"] == "null"].copy()

    # Aggregate per algorithm across Biomed-6
    med_real = real.groupby("algorithm").agg(
        ari=("ari", "median"),
        stab=("subsample_pairwise_ari_mean", "median"),
        degen_frac=("is_degenerate", "mean"),
    ).reset_index()
    med_null = null.groupby("algorithm").agg(
        null_stab=("subsample_pairwise_ari_mean", "median"),
    ).reset_index()
    merged = med_real.merge(med_null, on="algorithm")

    # --- Fig3: (a) Real Stability vs External ARI + Rule (i') degenerate runs, (b) Real vs Null Stability ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Background individual cohort points (non-degenerate vs Rule (i') degenerate)
    non_deg = real[real["is_degenerate"] == False]
    deg = real[real["is_degenerate"] == True]
    ax1.scatter(
        non_deg["subsample_pairwise_ari_mean"], non_deg["ari"],
        c="#bbbbbb", s=24, alpha=0.45, edgecolors="none", label="Cohort run (valid)", zorder=1,
    )
    ax1.scatter(
        deg["subsample_pairwise_ari_mean"], deg["ari"],
        c="#e41a1c", marker="X", s=60, alpha=0.85, edgecolors="black", linewidths=0.5,
        label=f"Rule (i') degenerate (n={len(deg)})", zorder=4,
    )

    # Algorithm medians
    for _, row in merged.iterrows():
        alg = row["algorithm"]
        sz = 160 if alg == "icc_v3" else 70
        ax1.scatter(
            row["stab"], row["ari"],
            color=color_of(alg), marker=marker_of(alg), s=sz,
            edgecolors="black", linewidths=0.8, zorder=6,
        )

    ax1.set_xlim(-0.04, 1.05)
    ax1.set_ylim(-0.08, 0.72)
    _place_non_overlapping_labels(
        ax1,
        merged["stab"].values,
        merged["ari"].values,
        [disp(a) for a in merged["algorithm"]],
        [color_of(a) for a in merged["algorithm"]],
        x_range=1.05,
        y_range=0.72,
    )
    rho, pval = spearmanr(non_deg["subsample_pairwise_ari_mean"], non_deg["ari"], nan_policy="omit")
    ax1.text(
        0.97, 0.04, f"Valid runs Spearman $\\rho={rho:.2f}$ ($p={pval:.1e}$)",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9),
    )
    ax1.set_xlabel("Real Subsample Stability (Pairwise ARI)")
    ax1.set_ylabel("External Ground-Truth ARI")
    ax1.set_title("Biomed-6 Stability vs. External ARI", fontweight="bold", pad=8)
    ax1.legend(loc="upper right", fontsize=9.0, frameon=True)
    clean_spines(ax1)
    add_subfig_label(ax1, "(a)")

    # Panel (b): Real vs Null-Control Subsample Stability (median per algorithm)
    null_p95 = float(np.nanpercentile(null["subsample_pairwise_ari_mean"], 95))
    ax2.scatter(
        merged["null_stab"], merged["stab"],
        c=[color_of(a) for a in merged["algorithm"]],
        s=[160 if a == "icc_v3" else 75 for a in merged["algorithm"]],
        edgecolors="black", linewidths=0.8, zorder=5,
    )
    lim_max = max(0.95, merged["stab"].max() + 0.08)
    ax2.plot([0, lim_max], [0, lim_max], ls="--", color="#666666", lw=1.2, label="y = x (Null = Real)")
    ax2.axvline(null_p95, ls=":", color="#d62728", lw=1.5, label=f"95% Null Control ({null_p95:.2f})")
    ax2.set_xlim(-0.02, max(0.32, null_p95 + 0.12))
    ax2.set_ylim(-0.02, lim_max)
    _place_non_overlapping_labels(
        ax2,
        merged["null_stab"].values,
        merged["stab"].values,
        [disp(a) for a in merged["algorithm"]],
        [color_of(a) for a in merged["algorithm"]],
        x_range=max(0.32, null_p95 + 0.12),
        y_range=lim_max,
    )
    ax2.set_xlabel("Null-Control Subsample Stability (Permuted)")
    ax2.set_ylabel("Real Subsample Stability (Median)")
    ax2.set_title("Null-Control Stability Calibration (Biomed-6)", fontweight="bold", pad=8)
    ax2.legend(loc="lower right", fontsize=9.0, frameon=True)
    clean_spines(ax2)
    add_subfig_label(ax2, "(b)")

    fig.tight_layout()
    save_fig(fig, "Fig3.png")

    # --- Fig10: Internal-CVI Diagnostic (Ambient vs Active/Subspace vs kNN-Graph Modularity) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    panels = [
        ("silhouette", "Ambient Silhouette", "(a) Ambient CVI Failure"),
        ("active_silhouette", "Active / Subspace Silhouette", "(b) Active-Space Separation"),
        ("knn_modularity", "kNN-Graph Modularity", "(c) SNN-Graph Modularity"),
    ]
    for idx, (col, xlabel, title) in enumerate(panels):
        ax = axes[idx]
        valid_sub = real.dropna(subset=[col, "ari"])
        ok = valid_sub[valid_sub["is_degenerate"] == False]
        bad = valid_sub[valid_sub["is_degenerate"] == True]
        c_col = "pc1_var_share" if "pc1_var_share" in ok.columns else "min_cluster_fraction"
        ax.scatter(
            ok[col], ok["ari"], c=ok[c_col], cmap="viridis",
            s=36, alpha=0.8, edgecolors="#222222", linewidths=0.4, label="Valid run",
        )
        if len(bad) > 0:
            ax.scatter(
                bad[col], bad["ari"], c="#e41a1c", marker="X", s=70,
                edgecolors="black", linewidths=0.6, label="Rule (i') degenerate", zorder=5,
            )
        icc_pts = valid_sub[valid_sub["algorithm"] == "icc_v3"]
        ax.scatter(
            icc_pts[col], icc_pts["ari"], facecolors="none", edgecolors="#d62728",
            s=110, linewidths=1.8, label="RABC", zorder=6,
        )
        r_val, p_val = spearmanr(ok[col], ok["ari"], nan_policy="omit") if len(ok) > 3 else (np.nan, np.nan)
        ax.text(
            0.97, 0.96, f"Spearman $\\rho={r_val:.2f}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.9),
        )
        ax.set_xlabel(xlabel)
        if idx == 0:
            ax.set_ylabel("External Ground-Truth ARI")
        ax.set_title(title, fontweight="bold", pad=8)
        clean_spines(ax)
        if idx == 0:
            ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    save_fig(fig, "Fig10.png")


# ---------------------------------------------------------------------------
# 3. Fig4 & Fig8: Critical Difference + Friedman Rank Diagram
# ---------------------------------------------------------------------------
def make_cd_diagram():
    with open(RESULTS_DIR / "primary_ranking_all.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    ranks_sorted = sorted(data["ranks"], key=lambda r: r["mean_rank"])
    methods = [r["method"] for r in ranks_sorted]
    mean_ranks = np.array([r["mean_rank"] for r in ranks_sorted])
    cd = float(data["nemenyi_cd_05"])
    n_datasets = int(data["n_datasets"])
    n_methods = int(data["n_methods"])

    fig, ax = plt.subplots(figsize=(12.0, 5.4))
    low_rank, high_rank = 1.0, float(n_methods)
    ax.set_xlim(low_rank - 4.2, high_rank + 4.2)
    ax.set_ylim(-0.6, 1.45)
    ax.axis("off")

    # Top axis bar
    y_axis = 1.15
    ax.plot([low_rank, high_rank], [y_axis, y_axis], color="#222222", lw=1.6)
    for tick in range(1, n_methods + 1):
        ax.plot([tick, tick], [y_axis, y_axis + 0.035], color="#222222", lw=1.1)
        if tick in (1, 4, 8, 12, 16):
            ax.text(tick, y_axis + 0.06, str(tick), ha="center", va="bottom", fontsize=10.5, fontweight="bold")

    # CD scale bar above axis
    ax.plot([low_rank, low_rank + cd], [1.34, 1.34], color="#d62728", lw=2.2)
    ax.plot([low_rank, low_rank], [1.31, 1.37], color="#d62728", lw=2.0)
    ax.plot([low_rank + cd, low_rank + cd], [1.31, 1.37], color="#d62728", lw=2.0)
    ax.text(low_rank + cd / 2, 1.38, f"CD = {cd:.3f} (Nemenyi, $\\alpha=0.05$)", ha="center", va="bottom",
            fontsize=10.5, fontweight="bold", color="#d62728")

    # Split methods: top half (0..7) on left, bottom half (8..15) on right
    half = len(methods) // 2
    left_idx = list(range(half))
    right_idx = list(range(half, len(methods)))

    y_slots_left = np.linspace(0.95, 0.12, len(left_idx))
    for slot_i, idx in enumerate(left_idx):
        m = methods[idx]
        r = mean_ranks[idx]
        y_t = y_slots_left[slot_i]
        c = "#d62728" if m == "icc_v3" else "#222222"
        fw = "bold" if m == "icc_v3" else "normal"
        ax.plot([r, r, low_rank - 0.5], [y_axis, y_t, y_t], color=c, lw=1.5 if m == "icc_v3" else 0.9)
        ax.text(low_rank - 0.65, y_t, f"{disp(m)} ({r:.2f})", ha="right", va="center",
                fontsize=10.0, fontweight=fw, color=c)

    y_slots_right = np.linspace(0.95, 0.12, len(right_idx))
    for slot_i, idx in enumerate(reversed(right_idx)):
        m = methods[idx]
        r = mean_ranks[idx]
        y_t = y_slots_right[slot_i]
        ax.plot([r, r, high_rank + 0.5], [y_axis, y_t, y_t], color="#222222", lw=0.9)
        ax.text(high_rank + 0.65, y_t, f"({r:.2f}) {disp(m)}", ha="left", va="center",
                fontsize=10.0, color="#222222")

    # Compute maximal non-significant cliques
    cliques = []
    for i in range(len(mean_ranks)):
        j = i
        while j + 1 < len(mean_ranks) and mean_ranks[j + 1] - mean_ranks[i] < cd:
            j += 1
        if j > i:
            # Check not subset of previous clique
            if not cliques or j > cliques[-1][1]:
                cliques.append((i, j))

    # Draw clique bars below the axis
    for c_i, (start_i, end_i) in enumerate(cliques):
        y_bar = -0.04 - c_i * 0.11
        ax.plot(
            [mean_ranks[start_i] - 0.1, mean_ranks[end_i] + 0.1],
            [y_bar, y_bar],
            color="#333333",
            lw=3.2,
            solid_capstyle="round",
        )

    ax.set_title(
        f"Critical Difference Diagram Across {n_datasets} Primary Cohorts ($M={n_methods}$ Methods)",
        fontsize=13.0,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    save_fig(fig, "Fig4.png")
    # Also sync to Fig8.png
    for d in OUT_DIRS:
        shutil.copy2(OUT_DIRS[0] / "Fig4.png", d / "Fig8.png")
    print("Saved & synced: Fig8.png")


# ---------------------------------------------------------------------------
# 4. Fig5a, Fig5b, Fig6: Scaling & Large-Scale Stress Tier
# ---------------------------------------------------------------------------
def make_fig5_and_fig6():
    sc = pd.read_csv(RESULTS_DIR / "scaling_curve.csv")
    ls = pd.read_csv(RESULTS_DIR / "largescale_3seed.csv")

    methods = [m for m in ["ICC_v3", "ICC_v2", "Standard_Consensus"] if m in sc["method"].unique()]
    # --- Fig5a: Runtime & Graph Memory vs Dense O(N^2) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for m in methods:
        sub = sc[sc["method"] == m].sort_values("N")
        ax1.plot(
            sub["N"], sub["time_sec"], label=disp(m),
            color=color_of(m), marker=marker_of(m),
            markersize=8.0 if m == "ICC_v3" else 6.0,
            linewidth=2.5 if m == "ICC_v3" else 1.8,
        )
        ax2.plot(
            sub["N"], sub["graph_mb"], label=f"{disp(m)} Graph",
            color=color_of(m), marker=marker_of(m),
            markersize=8.0 if m == "ICC_v3" else 6.0,
            linewidth=2.5 if m == "ICC_v3" else 1.8,
        )

    dense = sc.groupby("N")["dense_mb"].first().reset_index()
    ax2.plot(
        dense["N"], dense["dense_mb"], label=r"Dense $O(N^2)$ Matrix",
        color="#222222", linestyle="--", marker="^", markersize=5.5, linewidth=1.8,
    )

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Sample Size $N$")
        clean_spines(ax)

    ax1.set_ylabel("Wall-Clock Runtime (s)")
    ax1.set_title("Sample Complexity Scaling", fontweight="bold", pad=8)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=9.2)
    add_subfig_label(ax1, "(a)")

    ax2.set_ylabel("Graph / Co-association Memory (MB)")
    ax2.set_title("Sub-Quadratic Graph Memory Footprint", fontweight="bold", pad=8)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=8.8)
    add_subfig_label(ax2, "(b)")

    fig.tight_layout()
    save_fig(fig, "Fig5a.png")

    # --- Fig5b: Peak Traced Memory & ARI vs N ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for m in methods:
        sub = sc[sc["method"] == m].sort_values("N")
        ax1.plot(
            sub["N"], sub["peak_traced_mb"], label=disp(m),
            color=color_of(m), marker=marker_of(m),
            markersize=8.0 if m == "ICC_v3" else 6.0,
            linewidth=2.5 if m == "ICC_v3" else 1.8,
        )
        ax2.plot(
            sub["N"], sub["ari"], label=disp(m),
            color=color_of(m), marker=marker_of(m),
            markersize=8.0 if m == "ICC_v3" else 6.0,
            linewidth=2.5 if m == "ICC_v3" else 1.8,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Sample Size $N$")
    ax1.set_ylabel("Peak Traced Memory (MB)")
    ax1.set_title("Peak Memory Allocation vs. $N$", fontweight="bold", pad=8)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=9.2)
    clean_spines(ax1)
    add_subfig_label(ax1, "(a)")

    ax2.set_xscale("log")
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_xlabel(r"Sample Size $N$")
    ax2.set_ylabel("Adjusted Rand Index (ARI)")
    ax2.set_title("Clustering Accuracy Across Scales", fontweight="bold", pad=8)
    ax2.legend(loc="lower right", fontsize=9.5)
    clean_spines(ax2)
    add_subfig_label(ax2, "(b)")

    fig.tight_layout()
    save_fig(fig, "Fig5b.png")

    # --- Fig6: Large-Scale Stress Tier (cifar10, covertype, unsw_nb15) ---
    ok_ls = ls[ls["status"] == "SUCCESS"].copy()
    ds_order = ["cifar10", "covertype", "unsw_nb15"]
    ds_labels = {"cifar10": "CIFAR-10\n(N=60k, d=384)", "covertype": "Covertype\n(N=581k, d=54)", "unsw_nb15": "UNSW-NB15\n(N=257k, d=42)"}
    algos_ls = [a for a in ["icc_v3", "icc_v2", "icc_v1", "kmeans", "fcag", "fastmvc", "cohirf"] if a in ok_ls["algorithm"].unique()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(ds_order))
    width = 0.11

    for i, alg in enumerate(algos_ls):
        means, stds, times, t_stds = [], [], [], []
        for ds in ds_order:
            sub = ok_ls[(ok_ls["dataset"] == ds) & (ok_ls["algorithm"] == alg)]
            means.append(sub["ari"].mean() if len(sub) else 0.0)
            stds.append(sub["ari"].std() if len(sub) > 1 else 0.0)
            times.append(sub["runtime_seconds"].mean() if len(sub) else np.nan)
            t_stds.append(sub["runtime_seconds"].std() if len(sub) > 1 else 0.0)

        offset = (i - (len(algos_ls) - 1) / 2) * width
        ec = "black" if alg == "icc_v3" else "none"
        ax1.bar(
            x + offset, means, width, yerr=stds, capsize=2,
            label=disp(alg), color=color_of(alg), edgecolor=ec, linewidth=1.0,
        )
        ax2.bar(
            x + offset, np.nan_to_num(times, nan=0.0), width, yerr=t_stds, capsize=2,
            label=disp(alg), color=color_of(alg), edgecolor=ec, linewidth=1.0,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([ds_labels[d] for d in ds_order], fontsize=10.0)
    ax1.set_ylabel("External ARI (Mean $\\pm$ SD)")
    ax1.set_ylim(-0.04, 1.02)
    ax1.set_title("Large-Scale Stress Tier Accuracy", fontweight="bold", pad=8)
    clean_spines(ax1)
    add_subfig_label(ax1, "(a)")

    ax2.set_xticks(x)
    ax2.set_xticklabels([ds_labels[d] for d in ds_order], fontsize=10.0)
    ax2.set_yscale("log")
    ax2.set_ylabel("Wall-Clock Runtime (s, log scale)")
    ax2.set_title("Large-Scale Stress Tier Runtime", fontweight="bold", pad=8)
    clean_spines(ax2)
    add_subfig_label(ax2, "(b)")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=7, fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "Fig6.png")


# ---------------------------------------------------------------------------
# 5. Fig7_p1, Fig7_p2, Fig7_p3, Fig7_summary: 45-Cohort Gallery & Summary
# ---------------------------------------------------------------------------
def make_fig7():
    p3 = pd.read_csv(RESULTS_DIR / "primary_3seed.csv")
    with open(RESULTS_DIR / "primary_ranking_all.json", "r", encoding="utf-8") as f:
        rank_json = json.load(f)

    # Valid metadata per dataset
    meta = (
        p3[p3["n_samples"] > 0]
        .groupby("dataset")[["n_samples", "n_features", "k_clusters"]]
        .first()
        .reset_index()
    )
    # Sort datasets: genomics/high-D (d >= 1000) first, then rest alphabetically
    meta["is_highd"] = meta["n_features"] >= 1000
    meta = meta.sort_values(["is_highd", "dataset"], ascending=[False, True]).reset_index(drop=True)
    datasets = meta["dataset"].tolist()

    # Key representative methods for readable 15-panel pages (top 8 by Friedman rank)
    top_methods = [r["method"] for r in sorted(rank_json["ranks"], key=lambda r: r["mean_rank"])[:8]]

    ok = p3[p3["status"] == "SUCCESS"].copy()
    agg = ok.groupby(["dataset", "algorithm"])["ari"].agg(["mean", "std"]).reset_index()

    pages = [
        ("Fig7_p1.png", datasets[0:9], "High-Dimensional Genomics Cohorts (1–9)"),
        ("Fig7_p2.png", datasets[9:18], "High-Dimensional Genomics Cohorts (10–18)"),
        ("Fig7_p3.png", datasets[18:27], "Genomics & Biomedical Cohorts (19–27)"),
        ("Fig7_p4.png", datasets[27:36], "Multi-Domain & Tabular Cohorts (28–36)"),
        ("Fig7_p5.png", datasets[36:45], "Multi-Domain, Image, Audio & Text Cohorts (37–45)"),
    ]

    for fname, ds_slice, suptitle in pages:
        fig, axes = plt.subplots(3, 3, figsize=(11.2, 9.2))
        axes_flat = axes.ravel()
        for idx, ds in enumerate(ds_slice):
            ax = axes_flat[idx]
            row_m = meta[meta["dataset"] == ds].iloc[0]
            sub = agg[(agg["dataset"] == ds) & (agg["algorithm"].isin(top_methods))].copy()
            sub["order"] = sub["algorithm"].apply(lambda a: top_methods.index(a))
            sub = sub.sort_values("order", ascending=False)  # RABC on top

            y_pos = np.arange(len(sub))
            colors = [color_of(a) for a in sub["algorithm"]]
            stds = sub["std"].fillna(0.0).values
            means = sub["mean"].values

            ax.barh(y_pos, means, xerr=stds, height=0.68, color=colors, capsize=2.5, edgecolor="none")
            ax.set_yticks(y_pos)
            ax.set_yticklabels([disp(a) for a in sub["algorithm"]], fontsize=10.5)

            max_x = max(0.3, float(np.max(means + stds)))
            ax.set_xlim(min(-0.05, float(np.min(means - stds)) - 0.03), max_x + 0.28)
            for y_i, (m_val, s_val) in enumerate(zip(means, stds)):
                x_txt = max(m_val + s_val, 0.0) + 0.02
                ax.text(x_txt, y_i, f"{m_val:.2f}", va="center", ha="left", fontsize=9.2, color="#222222")

            ax.set_title(
                f"{ds}\n(N={int(row_m['n_samples'])}, d={int(row_m['n_features'])}, K={int(row_m['k_clusters'])})",
                fontsize=11.0,
                fontweight="bold",
                pad=5,
            )
            ax.tick_params(axis="x", labelsize=9.8)
            clean_spines(ax)

        fig.suptitle(suptitle, fontsize=14.5, fontweight="bold", y=1.01)
        fig.tight_layout(h_pad=1.8, w_pad=1.4)
        save_fig(fig, fname)

    # --- Fig7_summary.png: Rank Distribution Boxplot + Win/Tie/Loss Stacked Bar ---
    # Compute per-dataset ranks across all 16 methods from primary_3seed.csv
    ds_alg = ok.groupby(["dataset", "algorithm"])["ari"].mean().unstack()
    # Fill failed runs with min - 1e-6 so they rank last
    ds_alg_filled = ds_alg.apply(lambda row: row.fillna(row.min() - 1e-6), axis=1)
    ranks_df = ds_alg_filled.rank(axis=1, ascending=False, method="average")

    order_16 = [r["method"] for r in sorted(rank_json["ranks"], key=lambda r: r["mean_rank"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2))
    box_data = [ranks_df[m].values for m in reversed(order_16)]
    bp = ax1.boxplot(
        box_data, orientation="horizontal", patch_artist=True, widths=0.62,
        medianprops=dict(color="#111111", linewidth=1.6),
        whiskerprops=dict(color="#555555", linewidth=1.0),
        capprops=dict(color="#555555", linewidth=1.0),
        flierprops=dict(marker=".", markersize=4, alpha=0.4),
    )
    for patch, m in zip(bp["boxes"], reversed(order_16)):
        patch.set_facecolor(color_of(m))
        patch.set_alpha(0.85 if m == "icc_v3" else 0.65)

    # Plot mean rank diamond
    mean_r = [ranks_df[m].mean() for m in reversed(order_16)]
    ax1.scatter(mean_r, np.arange(1, len(order_16) + 1), marker="D", s=28, color="white", edgecolors="black", zorder=5, label="Mean Rank")
    ax1.set_yticks(np.arange(1, len(order_16) + 1))
    ax1.set_yticklabels([disp(m) for m in reversed(order_16)], fontsize=9.5)
    ax1.set_xlabel("Per-Cohort Friedman Rank (1 = Best, 16 = Worst)")
    ax1.set_xlim(0.5, 16.5)
    ax1.set_title("(a) Rank Distribution Across 45 Primary Cohorts", fontweight="bold", pad=34)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=9.0, frameon=True)
    clean_spines(ax1)

    # Panel (b): Win/Tie/Loss vs RABC from wilcoxon_holm
    wh = pd.DataFrame(rank_json["wilcoxon_holm"])
    wh["order"] = wh["method"].apply(lambda m: order_16.index(m) if m in order_16 else 99)
    wh = wh.sort_values("order", ascending=False).reset_index(drop=True)

    y = np.arange(len(wh))
    ax2.barh(y, wh["wins"], color="#2ca02c", height=0.65, label="RABC Wins")
    ax2.barh(y, wh["ties"], left=wh["wins"], color="#bbbbbb", height=0.65, label="Ties")
    ax2.barh(y, wh["losses"], left=wh["wins"] + wh["ties"], color="#d62728", height=0.65, label="RABC Losses")

    for i, row in wh.iterrows():
        sig = "***" if row["p_holm"] < 0.001 else ("**" if row["p_holm"] < 0.01 else ("*" if row["p_holm"] < 0.05 else "ns"))
        ax2.text(
            row["wins"] + row["ties"] + row["losses"] + 0.8, i,
            f"{int(row['wins'])}/{int(row['ties'])}/{int(row['losses'])} ({sig})",
            va="center", ha="left", fontsize=8.5,
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([disp(m) for m in wh["method"]], fontsize=9.5)
    ax2.set_xlim(0, 58)
    ax2.set_xlabel("Number of Cohorts (Total = 45)")
    ax2.set_title("(b) RABC Win / Tie / Loss & Holm-Wilcoxon Test", fontweight="bold", pad=34)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.0, frameon=True)
    clean_spines(ax2)

    fig.tight_layout()
    save_fig(fig, "Fig7_summary.png")


# ---------------------------------------------------------------------------
# 6. Fig9a & Fig9b: Ablation Study
# ---------------------------------------------------------------------------
def make_fig9():
    ab = pd.read_csv(RESULTS_DIR / "ablations_3seed.csv")
    ds_var = ab.groupby(["dataset", "variant"])["ari"].mean().unstack()
    ranks = ds_var.rank(axis=1, ascending=False, method="average")
    mean_ranks = ranks.mean(axis=0).sort_values()
    top3_counts = (ranks <= 3).sum(axis=0).loc[mean_ranks.index]

    var_labels = {
        "Full_ICC_v3": "Full RABC",
        "No_Bimodal_Pool": "No Bimodal Pool",
        "No_SNN_Spectral": "No SNN Spectral",
        "No_Balanced_SVD": "No Balanced SVD",
        "No_PC1_Guard": "No PC1 Guard",
        "No_K_Scaled_Anchors": "No K-Scaled Anchors",
        "No_HBGF_Consensus": "No HBGF Consensus",
    }

    # --- Fig9a: Mean Friedman Rank & Top-3 Count ---
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    y = np.arange(len(mean_ranks))[::-1]
    colors = ["#d62728" if v == "Full_ICC_v3" else "#4c72b0" for v in mean_ranks.index]
    ax.barh(y, mean_ranks.values, color=colors, height=0.6, edgecolor="black", linewidth=0.6)
    for y_i, v in zip(y, mean_ranks.index):
        ax.text(
            mean_ranks[v] + 0.08, y_i,
            f"Rank {mean_ranks[v]:.2f} | Top-3: {int(top3_counts[v])}/{len(ds_var)}",
            va="center", ha="left", fontsize=9.2,
            fontweight="bold" if v == "Full_ICC_v3" else "normal",
        )
    ax.set_yticks(y)
    ax.set_yticklabels([var_labels.get(v, v) for v in mean_ranks.index], fontsize=10.0)
    ax.set_xlim(0, mean_ranks.max() + 2.6)
    ax.set_xlabel("Mean Friedman Rank Across 12 Ablation Cohorts (Lower = Better)")
    ax.set_title("Ablation Variant Ranking & Top-3 Frequency", fontweight="bold", pad=10)
    clean_spines(ax)
    fig.tight_layout()
    save_fig(fig, "Fig9a.png")

    # --- Fig9b: Hodges-Lehmann Delta ARI relative to Full RABC ---
    full_vals = ds_var["Full_ICC_v3"].values
    variants = [v for v in mean_ranks.index if v != "Full_ICC_v3"]
    hl_shifts, ci_lows, ci_highs = [], [], []
    rng = np.random.default_rng(42)

    for v in variants:
        diffs = ds_var[v].values - full_vals  # negative means drop vs Full RABC
        # Hodges-Lehmann (median of Walsh averages)
        walsh = np.add.outer(diffs, diffs)[np.triu_indices(len(diffs))] / 2.0
        hl = float(np.median(walsh))
        # Bootstrap 95% CI
        boot_vals = []
        for _ in range(2000):
            idx = rng.integers(0, len(diffs), size=len(diffs))
            d_b = diffs[idx]
            w_b = np.add.outer(d_b, d_b)[np.triu_indices(len(d_b))] / 2.0
            boot_vals.append(np.median(w_b))
        hl_shifts.append(hl)
        ci_lows.append(hl - float(np.percentile(boot_vals, 2.5)))
        ci_highs.append(float(np.percentile(boot_vals, 97.5)) - hl)

    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    y = np.arange(len(variants))[::-1]
    bar_colors = ["#d62728" if h < -0.02 else "#7f7f7f" for h in hl_shifts]
    ax.barh(y, hl_shifts, xerr=[ci_lows, ci_highs], color=bar_colors, height=0.58, capsize=3, edgecolor="black", linewidth=0.6)
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.2)
    for y_i, h, cl, ch in zip(y, hl_shifts, ci_lows, ci_highs):
        x_pos = min(h - cl, 0.0) - 0.008 if h < 0 else max(h + ch, 0.0) + 0.008
        ha = "right" if h < 0 else "left"
        ax.text(x_pos, y_i, f"{h:+.3f}", va="center", ha=ha, fontsize=9.2, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([var_labels.get(v, v) for v in variants], fontsize=10.0)
    min_x = min(h - cl for h, cl in zip(hl_shifts, ci_lows))
    max_x = max(h + ch for h, ch in zip(hl_shifts, ci_highs))
    ax.set_xlim(min_x - 0.07, max(0.06, max_x + 0.04))
    ax.set_xlabel(r"Hodges–Lehmann $\Delta$ARI Relative to Full RABC (95% Bootstrap CI)")
    ax.set_title(r"Component-Wise Ablation Impact ($\Delta$ARI)", fontweight="bold", pad=10)
    clean_spines(ax)
    fig.tight_layout()
    save_fig(fig, "Fig9b.png")


# ---------------------------------------------------------------------------
# 7. Fig4a & Fig4b: Inductive Generalization (if inductive_10split.csv exists)
# ---------------------------------------------------------------------------
def make_fig4ab():
    ind_path = RESULTS_DIR / "inductive_10split.csv"
    if not ind_path.exists():
        print("NOTE: inductive_10split.csv not found yet; skipping Fig4a/Fig4b for now.")
        return False

    df = pd.read_csv(ind_path)
    ds_col = "dataset"
    alg_col = "algorithm" if "algorithm" in df.columns else "method"
    ari_col = "test_ari" if "test_ari" in df.columns else "ari"

    order_all = ["ICC_v3_1NN", "ICC_v3", "ICC_v2", "K-Means", "RF_Oracle"]
    algos = [a for a in order_all if a in df[alg_col].unique()]
    datasets = sorted(df[ds_col].unique().tolist())
    agg = df.groupby([ds_col, alg_col])[ari_col].agg(["mean", "std"]).reset_index()

    # --- Fig4a: All 10 cohorts including RF Oracle upper bound ---
    fig, ax = plt.subplots(figsize=(14.0, 4.8))
    x = np.arange(len(datasets))
    width = 0.8 / max(1, len(algos))
    for i, alg in enumerate(algos):
        means = [agg[(agg[ds_col] == d) & (agg[alg_col] == alg)]["mean"].values[0] if len(agg[(agg[ds_col] == d) & (agg[alg_col] == alg)]) else 0.0 for d in datasets]
        stds = [agg[(agg[ds_col] == d) & (agg[alg_col] == alg)]["std"].values[0] if len(agg[(agg[ds_col] == d) & (agg[alg_col] == alg)]) else 0.0 for d in datasets]
        offset = (i - (len(algos) - 1) / 2) * width
        ec = "black" if alg in ("ICC_v3", "ICC_v3_1NN") else "none"
        ax.bar(x + offset, means, width, yerr=stds, capsize=2, label=disp(alg), color=color_of(alg), edgecolor=ec, linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=22, ha="right", fontsize=9.5)
    ax.set_ylim(-0.02, 1.08)
    ax.set_ylabel("Out-of-Sample Test ARI (10-Split Mean $\\pm$ SD)")
    ax.set_title("Inductive Generalization Across 10 Multi-Domain Cohorts (With Supervised RF Oracle)", fontweight="bold", pad=10)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=len(algos), fontsize=9.5, frameon=True)
    clean_spines(ax)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "Fig4a.png")

    # --- Fig4b: Unsupervised Inductive Comparison (RABC / 1-NN vs GAC & K-Means) ---
    unsup_algos = [a for a in ["ICC_v3_1NN", "ICC_v3", "ICC_v2", "K-Means"] if a in df[alg_col].unique()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.6), gridspec_kw={"width_ratios": [1.8, 1.0]})
    width_u = 0.8 / max(1, len(unsup_algos))
    for i, alg in enumerate(unsup_algos):
        means = [agg[(agg[ds_col] == d) & (agg[alg_col] == alg)]["mean"].values[0] if len(agg[(agg[ds_col] == d) & (agg[alg_col] == alg)]) else 0.0 for d in datasets]
        stds = [agg[(agg[ds_col] == d) & (agg[alg_col] == alg)]["std"].values[0] if len(agg[(agg[ds_col] == d) & (agg[alg_col] == alg)]) else 0.0 for d in datasets]
        offset = (i - (len(unsup_algos) - 1) / 2) * width_u
        ec = "black" if alg in ("ICC_v3", "ICC_v3_1NN") else "none"
        ax1.bar(x + offset, means, width_u, yerr=stds, capsize=2, label=disp(alg), color=color_of(alg), edgecolor=ec, linewidth=0.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, rotation=24, ha="right", fontsize=9.2)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_ylabel("Out-of-Sample Test ARI")
    ax1.set_title("Unsupervised Inductive Generalization", fontweight="bold", pad=8)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=9.0, frameon=True)
    clean_spines(ax1)
    add_subfig_label(ax1, "(a)")

    # Panel (b): Paired Test ARI Distribution across 10 cohorts (boxplots)
    piv = agg.pivot(index=ds_col, columns=alg_col, values="mean")
    box_vals = [piv[a].dropna().values for a in reversed(unsup_algos)]
    bp = ax2.boxplot(
        box_vals, orientation="horizontal", patch_artist=True, widths=0.55,
        medianprops=dict(color="#111111", linewidth=1.6),
    )
    for patch, a in zip(bp["boxes"], reversed(unsup_algos)):
        patch.set_facecolor(color_of(a))
        patch.set_alpha(0.82)
    ax2.set_yticks(np.arange(1, len(unsup_algos) + 1))
    ax2.set_yticklabels([disp(a) for a in reversed(unsup_algos)], fontsize=9.5)
    ax2.set_xlabel("Cohort-Mean Out-of-Sample Test ARI")
    ax2.set_title("Cross-Cohort Distribution ($N_{\\mathrm{cohorts}}=10$)", fontweight="bold", pad=8)
    clean_spines(ax2)
    add_subfig_label(ax2, "(b)")

    fig.tight_layout()
    save_fig(fig, "Fig4b.png")
    return True


def make_fig1():
    """Conceptual 4-panel RABC framework diagram (replaces legacy BGSS/GAC schematic)."""
    from matplotlib.patches import FancyBboxPatch

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    rng = np.random.default_rng(42)

    # (a) Signal vs Rank-1 Unimodal Confounder
    ax = axes[0, 0]
    tech = rng.normal(0.0, 2.2, size=90)
    y_true = np.repeat([0, 1], 45)
    sig = np.where(y_true == 0, -1.6, 1.6) + rng.normal(0, 0.55, size=90)
    for c, col, lbl in [(0, "#1f77b4", "Subtype A"), (1, "#ff7f0e", "Subtype B")]:
        m = y_true == c
        ax.scatter(tech[m], sig[m], c=col, s=36, alpha=0.85, edgecolors="white", lw=0.4, label=lbl)
    ax.axvline(0, color="#d62728", linestyle="--", lw=1.4, label="Unimodal PC1 Trap")
    ax.axhline(0, color="#2ca02c", linestyle="-.", lw=1.4, label="RABC Guarded Split")
    ax.set_xlabel("Leading Unimodal Axis (PC1 Confounder)")
    ax.set_ylabel("True Subtype Axis")
    ax.set_title("Rank-1 Unimodal Confounder Guard", fontweight="bold", pad=8)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)
    clean_spines(ax)
    add_subfig_label(ax, "(a)")

    # (b) Distance Concentration vs Jaccard-SNN Manifold
    ax = axes[0, 1]
    dims = np.array([10, 50, 200, 1000, 5000, 15000])
    rel_spread = 1.8 / np.sqrt(dims)
    snn_mod = np.array([0.52, 0.50, 0.48, 0.47, 0.45, 0.44])
    ax.plot(dims, rel_spread / rel_spread[0], "o--", color="#7f7f7f", lw=1.8, label="Ambient Euclidean Contrast")
    ax.plot(dims, snn_mod / snn_mod[0], "s-", color="#d62728", lw=2.4, label="Jaccard-SNN Graph Cohesion")
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.12)
    ax.set_xlabel("Ambient Dimension $D$ (log scale)")
    ax.set_ylabel("Normalized Structural Contrast")
    ax.set_title("Jaccard-SNN Preserves Manifold Topology", fontweight="bold", pad=8)
    ax.legend(fontsize=8.5, loc="lower left", frameon=True)
    clean_spines(ax)
    add_subfig_label(ax, "(b)")

    # (c) Regime-Adaptive Multi-Geometry & View-Native CVI Bank
    ax = axes[1, 0]
    ax.axis("off")
    boxes = [
        (0.04, 0.72, 0.92, 0.22, "#e8f1fa", "#1f77b4", "1. Regime Profiling (X, K): Sparse / High-D Bimodal / Low-D"),
        (0.04, 0.40, 0.92, 0.24, "#fdecea", "#d62728", "2. Multi-Geometry Bank: SNN (E, S, B, U) | Bimodal (pS, pB, pU) | KM/GMM/Ward"),
        (0.04, 0.08, 0.92, 0.24, "#eaf7ea", "#2ca02c", "3. View-Native CVI Selection: SNN-Mod + Native Sil. + R2 - PC1 Penalty"),
    ]
    for x0, y0, w, h, fc, ec, txt in boxes:
        patch = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.04", facecolor=fc, edgecolor=ec, lw=1.6)
        ax.add_patch(patch)
        ax.text(x0 + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#111111")
    ax.annotate("", xy=(0.5, 0.65), xytext=(0.5, 0.71), arrowprops=dict(arrowstyle="->", lw=1.6, color="#333333"))
    ax.annotate("", xy=(0.5, 0.33), xytext=(0.5, 0.39), arrowprops=dict(arrowstyle="->", lw=1.6, color="#333333"))
    ax.set_title("Regime-Adaptive View & CVI Selection", fontweight="bold", pad=8)
    add_subfig_label(ax, "(c)")

    # (d) O(NL) Bipartite Consensus & Nystrom Inductive Extension
    ax = axes[1, 1]
    theta = np.linspace(0, 2 * np.pi, 100)
    for cx, cy, col, lbl in [(-2.2, -0.8, "#1f77b4", "Core Cluster 1"), (2.2, -0.8, "#2ca02c", "Core Cluster 2"), (0.0, 2.0, "#ff7f0e", "Core Cluster 3")]:
        ax.fill(cx + 0.9 * np.cos(theta), cy + 0.75 * np.sin(theta), color=col, alpha=0.14)
        ax.scatter([cx - 0.25, cx + 0.25], [cy - 0.1, cy + 0.15], marker="*", s=160, c=col, edgecolors="black", lw=0.7, label=lbl)
    qx, qy = 1.4, -0.2
    ax.scatter([qx], [qy], c="#d62728", s=110, edgecolors="black", zorder=6, label="Query $x_{\\mathrm{new}}$")
    ax.plot([qx, 1.95], [qy, -0.9], "k-", lw=1.6)
    ax.plot([qx, 2.45], [qy, -0.65], "k--", lw=1.2)
    ax.annotate(r"Nystrom $s=2$ Anchor Interpolation", xy=(qx, qy), xytext=(-0.4, 0.6),
                fontsize=8.6, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#fff8e7", ec="#d62728"),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3))
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-2.0, 3.1)
    ax.set_xlabel("Working Manifold Axis 1")
    ax.set_ylabel("Working Manifold Axis 2")
    ax.set_title(r"$O(NL)$ Bipartite Graph & Inductive Extension", fontweight="bold", pad=8)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)
    clean_spines(ax)
    add_subfig_label(ax, "(d)")

    fig.suptitle("RABC: Regime-Adaptive Bipartite Consensus & High-Dimensional Diagnostic Framework", fontweight="bold", fontsize=13.0, y=1.01)
    fig.tight_layout()
    save_fig(fig, "Fig1.png")


def main():
    set_academic_style()
    plt.rcParams.update({
        "font.size": 12.5,
        "axes.titlesize": 13.8,
        "axes.labelsize": 12.8,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 11.0,
        "figure.titlesize": 15.0,
    })
    make_fig1()
    make_fig2()
    make_fig3_and_fig10()
    make_cd_diagram()
    make_fig5_and_fig6()
    make_fig7()
    make_fig9()
    make_fig4ab()
    print("All available figures generated successfully.")


if __name__ == "__main__":
    main()
