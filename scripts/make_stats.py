#!/usr/bin/env python3
r"""
Deterministic statistical aggregator & LaTeX table/macro generator.
Reads ONLY verified experiment outputs in d:\csd\results\final\ and generates:
  - DMKD_Submission_Package/03_MANUSCRIPT/LaTeX_Source/numbers.tex & gen/Table*.tex
  - DMKD_Submission_Package/04_SUPPLEMENTARY/LaTeX_Source/numbers.tex & gen/Table*.tex

Strictly enforces non-parametric ranking summaries (Friedman/Iman-Davenport,
Nemenyi CD, Wilcoxon signed-rank + Holm, Win/Tie/Loss, Median/IQR) with ZERO
cross-dataset raw Mean ARI or Mean Gap summaries.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import rankdata, shapiro

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icc.datasets.dmsc_cohorts import BIOMED_SIX_COHORTS, LARGE_SCALE_TIER_COHORTS, PRIMARY_TIER_COHORTS
from icc.stats.testing import friedman_iman_davenport, pairwise_wilcoxon_holm

FINAL_DIR = ROOT / "results" / "final"
MAIN_TEX_DIR = ROOT / "DMKD_Submission_Package" / "03_MANUSCRIPT" / "LaTeX_Source"
SUPP_TEX_DIR = ROOT / "DMKD_Submission_Package" / "04_SUPPLEMENTARY" / "LaTeX_Source"
(MAIN_TEX_DIR / "gen").mkdir(parents=True, exist_ok=True)
(SUPP_TEX_DIR / "gen").mkdir(parents=True, exist_ok=True)

PRETTY_ALGO = {
    "icc_v3": r"\textbf{RABC}",
    "icc_v2": "GAC (ICC-v2)",
    "icc_v1": "ICC-v1",
    "dec": "DEC",
    "spectral_snn": "Spectral-SNN",
    "spectral": "Spectral",
    "ward": "Ward",
    "standard_consensus": "StdCons",
    "gmm": "GMM",
    "kmeans": "K-Means",
    "fastmvc": "FastMVC*",
    "fcag": "FCAG",
    "fcm": "FCM",
    "sparse_kmeans": "Sparse KM",
    "cohirf": "CoHiRF",
    "li_et_al_2019": "CoreHalo",
}


def _tex_escape(s: str) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def _fmt(val: float, dec: int = 3) -> str:
    if val is None or not np.isfinite(val):
        return "---"
    return f"${val:.{dec}f}$"


def _fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "---"
    if p < 1e-4:
        return f"${p:.2e}$"
    return f"${p:.4f}$"


def _write_both(rel_path: str, content: str) -> None:
    (MAIN_TEX_DIR / rel_path).write_text(content, encoding="utf-8")
    (SUPP_TEX_DIR / rel_path).write_text(content, encoding="utf-8")


def generate_numbers_and_tables() -> None:
    # Load verified raw outputs
    df_prim = pd.read_csv(FINAL_DIR / "primary_3seed.csv")
    with open(FINAL_DIR / "primary_ranking_all.json", "r", encoding="utf-8") as f:
        rank_all = json.load(f)
    with open(FINAL_DIR / "primary_ranking_no_stub.json", "r", encoding="utf-8") as f:
        rank_nostub = json.load(f)
    df_wilc_all = pd.read_csv(FINAL_DIR / "primary_wilcoxon_all.csv")
    df_wilc_nostub = pd.read_csv(FINAL_DIR / "primary_wilcoxon_no_stub.csv")
    df_bio = pd.read_csv(FINAL_DIR / "biomed6_stability_null_cvi.csv")
    df_bio["mode"] = df_bio["mode"].fillna("null")
    df_ls = pd.read_csv(FINAL_DIR / "largescale_3seed.csv")
    df_sc = pd.read_csv(FINAL_DIR / "scaling_curve.csv")
    df_ind = pd.read_csv(FINAL_DIR / "inductive_10split.csv")
    df_abl = pd.read_csv(FINAL_DIR / "ablations_3seed.csv")
    df_syn = pd.read_csv(FINAL_DIR / "synthetic_noise_curves.csv")
    df_10 = pd.read_csv(FINAL_DIR / "icc_v3_10seed.csv")

    # 1. numbers.tex
    r_v3_all = next(r for r in rank_all["ranks"] if r["method"] == "icc_v3")
    r_v2_all = next(r for r in rank_all["ranks"] if r["method"] == "icc_v2")
    r_2nd_all = rank_all["ranks"][1]
    r_v3_ns = next(r for r in rank_nostub["ranks"] if r["method"] == "icc_v3")
    r_2nd_ns = rank_nostub["ranks"][1]

    # CIFAR-10 / Covertype / UNSW-NB15 stats
    ls_g = df_ls.groupby(["dataset", "algorithm"]).agg(
        status=("status", "first"),
        dt=("runtime_seconds", "mean"),
        ari=("ari", "mean"),
        nmi=("nmi", "mean"),
    )
    cif_v3_ari = float(ls_g.loc[("cifar10", "icc_v3"), "ari"])
    cif_v3_dt = float(ls_g.loc[("cifar10", "icc_v3"), "dt"])
    cov_v3_dt = float(ls_g.loc[("covertype", "icc_v3"), "dt"])
    unsw_v3_dt = float(ls_g.loc[("unsw_nb15", "icc_v3"), "dt"])

    # Inductive mean ranks
    ipiv = df_ind.pivot_table(index="dataset", columns="method", values="test_ari", aggfunc="mean")
    ipiv_no = ipiv.drop(columns=["RF_Oracle"], errors="ignore")
    ir = ipiv_no.apply(lambda r: pd.Series(rankdata(-r.values, method="average"), index=ipiv_no.columns), axis=1)
    ind_v3_rk = float(ir["ICC_v3"].mean())
    ind_1nn_rk = float(ir["ICC_v3_1NN"].mean())
    ind_v2_rk = float(ir["ICC_v2"].mean())
    ind_km_rk = float(ir["K-Means"].mean())

    # Biomed6 degeneracy counts
    bio_real = df_bio[df_bio["mode"] == "real"]
    v3_deg_count = int(bio_real[bio_real["algorithm"] == "icc_v3"]["is_degenerate"].sum())
    tot_deg_count = int(bio_real["is_degenerate"].sum())

    # Scaling 500k
    sc500_v3 = df_sc[(df_sc["N"] == 500000) & (df_sc["method"] == "ICC_v3")].iloc[0]
    sc500_v2 = df_sc[(df_sc["N"] == 500000) & (df_sc["method"] == "ICC_v2")].iloc[0]

    numbers_tex = "\n".join([
        "% Auto-generated from d:\\csd\\results\\final\\ by scripts/make_stats.py — DO NOT EDIT BY HAND",
        f"\\newcommand{{\\PrimaryCohortCount}}{{{rank_all['n_datasets']}}}",
        f"\\newcommand{{\\PrimaryMethodCount}}{{{rank_all['n_methods']}}}",
        f"\\newcommand{{\\PrimaryNoStubMethodCount}}{{{rank_nostub['n_methods']}}}",
        f"\\newcommand{{\\FriedmanChiSqAll}}{{{rank_all['chi2']:.2f}}}",
        f"\\newcommand{{\\FriedmanPAll}}{{{rank_all['p_friedman']:.2e}}}",
        f"\\newcommand{{\\NemenyiCDAll}}{{{rank_all['nemenyi_cd_05']:.3f}}}",
        f"\\newcommand{{\\ICCvThreeMeanRankAll}}{{{r_v3_all['mean_rank']:.2f}}}",
        f"\\newcommand{{\\ICCvThreeMedianRankAll}}{{{r_v3_all['median_rank']:.1f}}}",
        f"\\newcommand{{\\ICCvThreeIQRRankAll}}{{{r_v3_all['iqr_rank']:.1f}}}",
        f"\\newcommand{{\\ICCvThreeTopOneCount}}{{{int(r_v3_all['top1_count'])}}}",
        f"\\newcommand{{\\ICCvThreeTopThreeCount}}{{{int(r_v3_all['top3_count'])}}}",
        f"\\newcommand{{\\RunnerUpNameAll}}{{{PRETTY_ALGO.get(r_2nd_all['method'], r_2nd_all['method'])}}}",
        f"\\newcommand{{\\RunnerUpMeanRankAll}}{{{r_2nd_all['mean_rank']:.2f}}}",
        f"\\newcommand{{\\ICCvTwoMeanRankAll}}{{{r_v2_all['mean_rank']:.2f}}}",
        f"\\newcommand{{\\FriedmanChiSqNoStub}}{{{rank_nostub['chi2']:.2f}}}",
        f"\\newcommand{{\\FriedmanPNoStub}}{{{rank_nostub['p_friedman']:.2e}}}",
        f"\\newcommand{{\\NemenyiCDNoStub}}{{{rank_nostub['nemenyi_cd_05']:.3f}}}",
        f"\\newcommand{{\\ICCvThreeMeanRankNoStub}}{{{r_v3_ns['mean_rank']:.2f}}}",
        f"\\newcommand{{\\RunnerUpMeanRankNoStub}}{{{r_2nd_ns['mean_rank']:.2f}}}",
        f"\\newcommand{{\\BiomedSixTotalDegenerate}}{{{tot_deg_count}}}",
        f"\\newcommand{{\\BiomedSixVThreeDegenerate}}{{{v3_deg_count}}}",
        f"\\newcommand{{\\CifarVThreeARI}}{{{cif_v3_ari:.3f}}}",
        f"\\newcommand{{\\CifarVThreeTime}}{{{cif_v3_dt:.2f}}}",
        f"\\newcommand{{\\CovertypeVThreeTime}}{{{cov_v3_dt:.1f}}}",
        f"\\newcommand{{\\UnswVThreeTime}}{{{unsw_v3_dt:.1f}}}",
        f"\\newcommand{{\\ScaleFiveHundredKVThreeTime}}{{{sc500_v3['time_sec']:.2f}}}",
        f"\\newcommand{{\\ScaleFiveHundredKVTwoTime}}{{{sc500_v2['time_sec']:.2f}}}",
        f"\\newcommand{{\\ScaleFiveHundredKVThreeGraphMB}}{{{sc500_v3['graph_mb']:.1f}}}",
        f"\\newcommand{{\\InductiveVThreeMeanRank}}{{{ind_v3_rk:.2f}}}",
        f"\\newcommand{{\\InductiveVTwoMeanRank}}{{{ind_v2_rk:.2f}}}",
        f"\\newcommand{{\\InductiveKMMeanRank}}{{{ind_km_rk:.2f}}}",
    ]) + "\n"
    _write_both("numbers.tex", numbers_tex)

    # 2. Table 4: Omnibus Friedman + Wilcoxon-Holm across 45 Primary Cohorts
    wh_map = df_wilc_all.set_index("method").to_dict(orient="index")
    t4_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Omnibus non-parametric ranking across all $45$ deduplicated Primary Tier cohorts ($3$ seeds per cell; $M=16$ methods). Friedman $\chi^2 = \FriedmanChiSqAll$ ($p = \FriedmanPAll$), Nemenyi $\text{CD}_{0.05} = \NemenyiCDAll$. Pairwise two-sided Wilcoxon signed-rank tests with Holm correction and Win/Tie/Loss counts are evaluated relative to \textbf{RABC}.}",
        r"\label{tab:primary_ranking}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Algorithm} & \textbf{Mean Rank} & \textbf{Median (IQR)} & \textbf{Top-1 / Top-3} & \textbf{W / T / L (vs RABC)} & \textbf{HL Shift} & \textbf{Rank-Biserial $r$} & \textbf{Holm $p$-value} \\",
        r"\midrule",
    ]
    for r in rank_all["ranks"]:
        m = r["method"]
        disp = PRETTY_ALGO.get(m, _tex_escape(m))
        med_iqr = f"${r['median_rank']:.1f}$ (${r['iqr_rank']:.1f}$)"
        t13 = f"{int(r['top1_count'])} / {int(r['top3_count'])}"
        if m == "icc_v3":
            wtl, hl, rb, ph = "Reference", "---", "---", "---"
            mr_str = f"$\\mathbf{{{r['mean_rank']:.3f}}}$"
        else:
            w = wh_map.get(m, {})
            wtl = f"{int(w.get('wins',0))} / {int(w.get('ties',0))} / {int(w.get('losses',0))}"
            hl = f"$+{w.get('hl_shift',0.0):.3f}$" if w.get("hl_shift", 0.0) >= 0 else f"${w.get('hl_shift',0.0):.3f}$"
            rb = _fmt(w.get("rank_biserial", np.nan), 3)
            ph = _fmt_p(w.get("p_holm", np.nan))
            mr_str = f"${r['mean_rank']:.3f}$"
        t4_lines.append(f"{disp} & {mr_str} & {med_iqr} & {t13} & {wtl} & {hl} & {rb} & {ph} \\\\")
    t4_lines.extend([
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\footnotesize \textsuperscript{*}FastMVC is a random-subspace anchor-graph surrogate in this codebase. Excluding it ($M=15$, Supplementary Table~S3): \textbf{RABC} remains Rank \#1 ($\text{Mean Rank} = \ICCvThreeMeanRankNoStub$, $\chi^2 = \FriedmanChiSqNoStub$, $p = \FriedmanPNoStub$).} \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    (MAIN_TEX_DIR / "gen/Table4.tex").write_text("\n".join(t4_lines) + "\n", encoding="utf-8")

    # Table 8 (Supp): M=15 No-Stub Sensitivity Ranking
    wh_ns = df_wilc_nostub.set_index("method").to_dict(orient="index")
    t8_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Sensitivity ranking across all $45$ Primary Tier cohorts excluding FastMVC-Surrogate ($M=15$ real methods; Friedman $\chi^2 = \FriedmanChiSqNoStub$, $p = \FriedmanPNoStub$, $\text{CD}_{0.05} = \NemenyiCDNoStub$).}",
        r"\label{tab:supp_nostub_ranking}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Algorithm} & \textbf{Mean Rank} & \textbf{Median (IQR)} & \textbf{Top-1 / Top-3} & \textbf{W / T / L (vs RABC)} & \textbf{HL Shift} & \textbf{Holm $p$-value} \\",
        r"\midrule",
    ]
    for r in rank_nostub["ranks"]:
        m = r["method"]
        disp = PRETTY_ALGO.get(m, _tex_escape(m))
        med_iqr = f"${r['median_rank']:.1f}$ (${r['iqr_rank']:.1f}$)"
        t13 = f"{int(r['top1_count'])} / {int(r['top3_count'])}"
        if m == "icc_v3":
            wtl, hl, ph = "Reference", "---", "---"
            mr_str = f"$\\mathbf{{{r['mean_rank']:.3f}}}$"
        else:
            w = wh_ns.get(m, {})
            wtl = f"{int(w.get('wins',0))} / {int(w.get('ties',0))} / {int(w.get('losses',0))}"
            hl = f"$+{w.get('hl_shift',0.0):.3f}$" if w.get("hl_shift", 0.0) >= 0 else f"${w.get('hl_shift',0.0):.3f}$"
            ph = _fmt_p(w.get("p_holm", np.nan))
            mr_str = f"${r['mean_rank']:.3f}$"
        t8_lines.append(f"{disp} & {mr_str} & {med_iqr} & {t13} & {wtl} & {hl} & {ph} \\\\")
    t8_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (SUPP_TEX_DIR / "gen/Table8.tex").write_text("\n".join(t8_lines) + "\n", encoding="utf-8")

    # 3. Table 3 (Main): Biomed-6 Stability, Permuted-Null, Degeneracy & Algorithm-Matched CVIs (NO Mean ARI/Gap!)
    bio_n = df_bio[df_bio["mode"] == "null"].set_index(["dataset", "algorithm"])
    bio_r = df_bio[df_bio["mode"] == "real"].set_index(["dataset", "algorithm"])
    show_algos = ["icc_v3", "icc_v2", "spectral_snn", "dec", "standard_consensus", "kmeans", "ward", "cohirf"]
    t3_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Six-cohort biomedical reproducibility ($30 \times 80\%$ label-blind subsamples), column-permuted null controls, Rule ($\text{i}'$) degeneracy screening, and algorithm-matched internal validation (no cross-dataset averages).}",
        r"\label{tab:biomed6_cvi}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccccc@{}}",
        r"\toprule",
        r"\textbf{Cohort} & \textbf{Method} & \textbf{ARI} & \textbf{Real Stab.} & \textbf{Null Stab.} & \textbf{Matched CVI (Value)} & \textbf{Ambient Sil.} & \textbf{$K_{\text{eff}}$} & \textbf{Degenerate?} \\",
        r"\midrule",
    ]
    for ds in BIOMED_SIX_COHORTS:
        for idx_a, algo in enumerate(show_algos):
            row_r = bio_r.loc[(ds, algo)]
            row_n = bio_n.loc[(ds, algo)]
            ds_col = f"\\textbf{{{_tex_escape(ds)}}}" if idx_a == 0 else ""
            # Select algorithm-matched CVI
            if algo in ("icc_v3", "icc_v2", "icc_v1", "spectral_snn", "spectral", "fcag", "fastmvc", "standard_consensus", "cohirf"):
                km_val = row_r["knn_modularity"]
                cvi_s = f"SNN-Mod ({km_val:.3f})" if np.isfinite(km_val) else "SNN-Mod (---)"
            elif algo == "dec":
                as_val = row_r["active_silhouette"]
                cvi_s = f"Latent-Sil ({as_val:.3f})" if np.isfinite(as_val) else "Latent-Sil (---)"
            elif algo == "ward":
                ir_val = row_r["inertia_ratio"]
                cvi_s = f"Inertia-Ratio ({ir_val:.3f})" if np.isfinite(ir_val) else "Inertia-Ratio (---)"
            else:
                ch_val = row_r["calinski_harabasz"]
                cvi_s = f"CH ({ch_val:.1f})" if np.isfinite(ch_val) else "CH (---)"
            deg_str = r"\textbf{Yes}" if bool(row_r["is_degenerate"]) else "No"
            t3_lines.append(
                f"{ds_col} & {PRETTY_ALGO.get(algo, algo)} & {_fmt(row_r['ari'])} & "
                f"{_fmt(row_r['subsample_pairwise_ari_mean'])} & {_fmt(row_n['subsample_pairwise_ari_mean'])} & "
                f"{cvi_s} & {_fmt(row_r['silhouette'])} & ${int(row_r['k_effective'])}$ & {deg_str} \\\\"
            )
        if ds != BIOMED_SIX_COHORTS[-1]:
            t3_lines.append(r"\midrule")
    t3_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (MAIN_TEX_DIR / "gen/Table3.tex").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")

    # 4. Table 5 (Main): 10x 80/20 Inductive Generalization
    t5_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Inductive out-of-sample test ARI across $10$ stratified $80/20$ splits on $10$ multi-domain cohorts (mean $\pm$ SD across splits), summarized via Friedman mean rank across unsupervised inductive predictors (no cross-dataset raw mean).}",
        r"\label{tab:inductive_gen}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccc|c@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{RABC} & \textbf{RABC (1-NN)} & \textbf{GAC (ICC-v2)} & \textbf{K-Means} & \textbf{RF Oracle (Sup.)} \\",
        r"\midrule",
    ]
    ind_g = df_ind.groupby(["dataset", "method"])["test_ari"].agg(["mean", "std"])
    for ds in sorted(ipiv.index.tolist()):
        cells = []
        best_unsup = max(ind_g.loc[(ds, m), "mean"] for m in ["ICC_v3", "ICC_v3_1NN", "ICC_v2", "K-Means"])
        for m in ["ICC_v3", "ICC_v3_1NN", "ICC_v2", "K-Means", "RF_Oracle"]:
            mu, sd = float(ind_g.loc[(ds, m), "mean"]), float(ind_g.loc[(ds, m), "std"])
            s = f"{mu:.3f} \\pm {sd:.3f}"
            if m != "RF_Oracle" and abs(mu - best_unsup) <= 1e-6:
                s = f"\\mathbf{{{s}}}"
            cells.append(f"${s}$")
        t5_lines.append(f"{_tex_escape(ds)} & " + " & ".join(cells) + r" \\")
    t5_lines.extend([
        r"\midrule",
        f"\\textbf{{Mean Rank (Unsup.)}} & ${ind_v3_rk:.2f}$ & $\\mathbf{{{ind_1nn_rk:.2f}}}$ & ${ind_v2_rk:.2f}$ & ${ind_km_rk:.2f}$ & --- \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    (MAIN_TEX_DIR / "gen/Table5.tex").write_text("\n".join(t5_lines) + "\n", encoding="utf-8")

    # 5. Table 18 (Main): Controlled RABC Module Ablations (Rank-based!)
    apiv = df_abl.pivot_table(index="dataset", columns="variant", values="ari", aggfunc="mean")
    fr_abl = friedman_iman_davenport(apiv, higher_is_better=True)
    wh_abl = pairwise_wilcoxon_holm(apiv, reference_col="Full_ICC_v3", higher_is_better=True).set_index("method").to_dict(orient="index")
    v_labels = {
        "Full_ICC_v3": r"\textbf{Full RABC}",
        "No_HBGF_Consensus": "w/o HBGF Consensus Fusion",
        "No_K_Scaled_Anchors": "w/o $K$-Scaled Anchors ($L=40$)",
        "No_SNN_Spectral": "w/o Jaccard-SNN Spectral",
        "No_Bimodal_Pool": "w/o Bimodal Pool",
        "No_PC1_Guard": "w/o Binary PC1 Confounder Guard",
        "No_Balanced_SVD": "w/o Balanced SVD Views ($B, U$)",
    }
    t18_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Controlled module ablation ranking across $12$ multi-domain cohorts ($3$ seeds each; Friedman $\chi^2 = " + f"{fr_abl['chi2']:.2f}$" + r", $p = " + f"{fr_abl['p_friedman']:.4f}$" + r").}",
        r"\label{tab:ablations}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"\textbf{Variant} & \textbf{Mean Rank} & \textbf{Median (IQR)} & \textbf{Top-3 Count} & \textbf{W / T / L (vs Full)} & \textbf{HL Shift ($\Delta$ARI)} \\",
        r"\midrule",
    ]
    for r in fr_abl["summary_df"].to_dict(orient="records"):
        v = r["method"]
        disp = v_labels.get(v, _tex_escape(v))
        if v == "Full_ICC_v3":
            wtl, hl = "Reference", "---"
        else:
            w = wh_abl.get(v, {})
            wtl = f"{int(w.get('wins',0))} / {int(w.get('ties',0))} / {int(w.get('losses',0))}"
            hl = f"$+{w.get('hl_shift',0.0):.3f}$" if w.get("hl_shift", 0.0) >= 0 else f"${w.get('hl_shift',0.0):.3f}$"
        t18_lines.append(f"{disp} & ${r['mean_rank']:.2f}$ & ${r['median_rank']:.1f}$ (${r['iqr_rank']:.1f}$) & {int(r['top3_count'])} / 12 & {wtl} & {hl} \\\\")
    t18_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (MAIN_TEX_DIR / "gen/Table18.tex").write_text("\n".join(t18_lines) + "\n", encoding="utf-8")

    # 6. Table 19 (Main): Large-Scale Stress Tier (cifar10, covertype, unsw_nb15)
    t19_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Large-Scale Stress Tier evaluation ($N \in [60{,}000;\, 2{,}280{,}090]$). Quadratic $O(N^2)$ algorithms are explicitly blocked above $N=25{,}000$ (\texttt{INFEASIBLE\_O\_N2}).}",
        r"\label{tab:largescale}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"\textbf{Dataset ($N, D, K$)} & \textbf{Algorithm} & \textbf{Status} & \textbf{Time (s)} & \textbf{ARI} & \textbf{NMI} & \textbf{Ambient Sil.} \\",
        r"\midrule",
    ]
    ls_agg = df_ls.groupby(["dataset", "algorithm"]).agg(
        status=("status", "first"),
        n=("n_samples", "first"),
        d=("n_features", "first"),
        k=("k_clusters", "first"),
        dt=("runtime_seconds", "mean"),
        ari=("ari", "mean"),
        nmi=("nmi", "mean"),
        sil=("cvi_silhouette", "mean"),
    )
    ls_algos = ["icc_v3", "icc_v2", "kmeans", "fcag", "fastmvc", "fcm", "cohirf", "ward"]
    ds_titles = {
        "cifar10": "CIFAR-10 ($60{,}000, 384, 10$)",
        "covertype": "Covertype ($581{,}012, 54, 7$)",
        "unsw_nb15": "UNSW-NB15 ($2{,}280{,}090, 43, 2$)",
    }
    for ds in LARGE_SCALE_TIER_COHORTS:
        for idx_a, algo in enumerate(ls_algos):
            if (ds, algo) not in ls_agg.index:
                continue
            row = ls_agg.loc[(ds, algo)]
            ds_col = f"\\textbf{{{ds_titles[ds]}}}" if idx_a == 0 else ""
            st = str(row["status"])
            if st == "SUCCESS":
                t19_lines.append(
                    f"{ds_col} & {PRETTY_ALGO.get(algo, algo)} & \\texttt{{SUCCESS}} & "
                    f"${row['dt']:.2f}$ & {_fmt(row['ari'])} & {_fmt(row['nmi'])} & {_fmt(row['sil'])} \\\\"
                )
            else:
                t19_lines.append(f"{ds_col} & {PRETTY_ALGO.get(algo, algo)} & \\texttt{{{_tex_escape(st)}}} & --- & --- & --- & --- \\\\")
        if ds != LARGE_SCALE_TIER_COHORTS[-1]:
            t19_lines.append(r"\midrule")
    t19_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (MAIN_TEX_DIR / "gen/Table19.tex").write_text("\n".join(t19_lines) + "\n", encoding="utf-8")

    # 7. Table 1 (Main): Complete Cohort Catalog (Primary 45 + Large-Scale 3)
    ds_meta = df_prim[df_prim["status"] == "SUCCESS"].groupby("dataset").agg(N=("n_samples", "max"), D=("n_features", "max"), K=("k_clusters", "max"))
    t1_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Complete deduplicated multi-domain benchmark catalog: $45$ Primary Tier cohorts ($N \le 18{,}846$) and $3$ Large-Scale Stress Tier cohorts ($N \ge 60{,}000$).}",
        r"\label{tab:dataset_catalog}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrr|lrrrr@{}}",
        r"\toprule",
        r"\textbf{Cohort} & \textbf{$N$} & \textbf{$D$} & \textbf{$K$} & \textbf{$D/N$} & \textbf{Cohort} & \textbf{$N$} & \textbf{$D$} & \textbf{$K$} & \textbf{$D/N$} \\",
        r"\midrule",
    ]
    all_48 = list(PRIMARY_TIER_COHORTS) + list(LARGE_SCALE_TIER_COHORTS)
    half = (len(all_48) + 1) // 2
    ls_meta = df_ls[df_ls["status"] == "SUCCESS"].groupby("dataset").agg(N=("n_samples", "max"), D=("n_features", "max"), K=("k_clusters", "max"))
    for i in range(half):
        d1 = all_48[i]
        m1 = ds_meta.loc[d1] if d1 in ds_meta.index else ls_meta.loc[d1]
        c1 = f"{_tex_escape(d1)} & ${int(m1['N']):,}$ & ${int(m1['D']):,}$ & ${int(m1['K'])}$ & ${m1['D']/m1['N']:.2f}$"
        if i + half < len(all_48):
            d2 = all_48[i + half]
            m2 = ds_meta.loc[d2] if d2 in ds_meta.index else ls_meta.loc[d2]
            c2 = f"{_tex_escape(d2)} & ${int(m2['N']):,}$ & ${int(m2['D']):,}$ & ${int(m2['K'])}$ & ${m2['D']/m2['N']:.2f}$"
        else:
            c2 = " & & & & "
        t1_lines.append(f"{c1} & {c2} \\\\")
    t1_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (MAIN_TEX_DIR / "gen/Table1.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    # 8. Supplementary Tables (Table6, Table7, Table9-15, Table17)
    # Table 6: 10-seed RABC Stability & Shapiro-Wilk Normality
    t6_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Ten-seed consistency and Shapiro--Wilk normality diagnostics for \textbf{RABC} across $12$ core multi-domain cohorts (seeds $42\text{--}51$).}",
        r"\label{tab:seed_stability}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Cohort} & \textbf{Mean ARI} & \textbf{SD} & \textbf{Median ARI} & \textbf{IQR} & \textbf{Shapiro--Wilk $W$} & \textbf{$p$-value} \\",
        r"\midrule",
    ]
    for ds in list(BIOMED_SIX_COHORTS) + ["mll_armstrong", "lung_gordon", "digits_10c", "mice_protein", "isolet", "yale_b"]:
        vals = df_10[df_10["dataset"] == ds]["ari"].dropna().to_numpy()
        mu, sd = float(np.mean(vals)), float(np.std(vals))
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        if np.std(vals) < 1e-12:
            w_st, p_sw = 1.0, 1.0
        else:
            w_st, p_sw = shapiro(vals)
        t6_lines.append(f"{_tex_escape(ds)} & ${mu:.3f}$ & ${sd:.3f}$ & ${med:.3f}$ & ${q75-q25:.3f}$ & ${w_st:.3f}$ & {_fmt_p(p_sw)} \\\\")
    t6_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (SUPP_TEX_DIR / "gen/Table6.tex").write_text("\n".join(t6_lines) + "\n", encoding="utf-8")

    # Table 7: Scaling Curve
    t7_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Empirical runtime, graph memory ($B_{\text{norm}}$ vs dense $O(N^2)$), and peak traced RAM across sample sizes $N \in [500;\, 500{,}000]$.}",
        r"\label{tab:exp4_timing}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}rccccccc@{}}",
        r"\toprule",
        r"\textbf{$N$} & \textbf{Dense Graph (MB)} & \textbf{RABC Graph (MB)} & \textbf{StdCons Time (s)} & \textbf{ICC-v2 Time (s)} & \textbf{RABC Time (s)} & \textbf{RABC Peak (MB)} & \textbf{RABC ARI} \\",
        r"\midrule",
    ]
    for n_val in sorted(df_sc["N"].unique()):
        sub = df_sc[df_sc["N"] == n_val].set_index("method")
        d_mb = float(sub.loc["ICC_v3", "dense_mb"])
        g_mb = float(sub.loc["ICC_v3", "graph_mb"])
        t_sc = _fmt(sub.loc["Standard_Consensus", "time_sec"], 2) if "Standard_Consensus" in sub.index else "OOM ($>10$k)"
        t_v2 = _fmt(sub.loc["ICC_v2", "time_sec"], 2)
        t_v3 = _fmt(sub.loc["ICC_v3", "time_sec"], 2)
        p_v3 = _fmt(sub.loc["ICC_v3", "peak_traced_mb"], 1)
        a_v3 = _fmt(sub.loc["ICC_v3", "ari"], 3)
        t7_lines.append(f"${int(n_val):,}$ & ${d_mb:,.1f}$ & ${g_mb:.2f}$ & {t_sc} & {t_v2} & {t_v3} & {p_v3} & {a_v3} \\\\")
    t7_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (SUPP_TEX_DIR / "gen/Table7.tex").write_text("\n".join(t7_lines) + "\n", encoding="utf-8")

    # Table 9 & 10 (Supp): Full 45-dataset Per-Dataset ARI Matrix (Top 8 Methods + RABC Rank)
    piv = df_prim.pivot_table(index="dataset", columns="algorithm", values="ari", aggfunc="mean")
    top8 = ["icc_v3", "dec", "spectral_snn", "spectral", "ward", "standard_consensus", "gmm", "kmeans", "icc_v2"]
    ds_list = list(PRIMARY_TIER_COHORTS)
    for part_idx, (fname, cap, lbl, sl) in enumerate([
        ("gen/Table9.tex", "Primary Tier external ARI across Cohorts 1--23 ($3$-seed mean; bold = row winner across all $16$ methods).", "tab:supp_ari_part1", ds_list[:23]),
        ("gen/Table10.tex", "Primary Tier external ARI across Cohorts 24--45 ($3$-seed mean; bold = row winner across all $16$ methods).", "tab:supp_ari_part2", ds_list[23:]),
    ]):
        tl = [
            r"\begin{table*}[!t]", f"\\caption{{{cap}}}", f"\\label{{{lbl}}}",
            r"\centering", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}l" + "c" * len(top8) + r"c@{}}",
            r"\toprule",
            r"\textbf{Cohort} & " + " & ".join(f"\\textbf{{{PRETTY_ALGO.get(a, a)}}}" for a in top8) + r" & \textbf{RABC Rank} \\",
            r"\midrule",
        ]
        for ds in sl:
            row = piv.loc[ds]
            rks = rankdata(-row.fillna(-1e9).values, method="average")
            v3_rk = rks[list(row.index).index("icc_v3")]
            best_val = float(row.max())
            vals_str = []
            for a in top8:
                v = float(row[a]) if pd.notna(row[a]) else float("nan")
                if not np.isfinite(v):
                    vals_str.append("T/O")
                elif abs(v - best_val) <= 1e-4:
                    vals_str.append(f"$\\mathbf{{{v:.3f}}}$")
                else:
                    vals_str.append(f"${v:.3f}$")
            tl.append(f"{_tex_escape(ds)} & " + " & ".join(vals_str) + f" & ${v3_rk:.1f}/16$ \\\\")
        tl.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
        (SUPP_TEX_DIR / fname).write_text("\n".join(tl) + "\n", encoding="utf-8")

    # Table 12 (Supp): Biomed-6 Internal CVI Details (Ambient vs Active/Native Space)
    t12_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Algorithm-matched internal clustering validation indices across Biomed-6 cohorts (ambient vs active/embedded/graph spaces).}",
        r"\label{tab:supp_cvi_full}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"\textbf{Cohort} & \textbf{Method} & \textbf{ARI} & \textbf{Amb. Sil.} & \textbf{Active Sil.} & \textbf{SNN Mod.} & \textbf{SNN NCut} & \textbf{DBCV / FPC / BIC} \\",
        r"\midrule",
    ]
    for ds in BIOMED_SIX_COHORTS:
        for idx_a, algo in enumerate(["icc_v3", "icc_v2", "spectral_snn", "dec", "fcm", "gmm", "ward"]):
            rr = bio_r.loc[(ds, algo)]
            ds_col = f"\\textbf{{{_tex_escape(ds)}}}" if idx_a == 0 else ""
            if algo == "fcm":
                extra = f"FPC={rr['fpc']:.3f}"
            elif algo == "gmm":
                extra = f"BIC={rr['bic']:.0f}"
            else:
                extra = f"DBCV={rr['dbcv']:.3f}" if np.isfinite(rr["dbcv"]) else "---"
            t12_lines.append(
                f"{ds_col} & {PRETTY_ALGO.get(algo, algo)} & {_fmt(rr['ari'])} & {_fmt(rr['silhouette'])} & "
                f"{_fmt(rr['active_silhouette'])} & {_fmt(rr['knn_modularity'])} & {_fmt(rr['knn_ncut'])} & {extra} \\\\"
            )
        if ds != BIOMED_SIX_COHORTS[-1]:
            t12_lines.append(r"\midrule")
    t12_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (SUPP_TEX_DIR / "gen/Table12.tex").write_text("\n".join(t12_lines) + "\n", encoding="utf-8")

    # Table 17 (Supp): Synthetic Noise Degradation Summary
    syn_piv = df_syn.pivot_table(index=["noise_kind", "d_noise"], columns="algorithm", values="ari", aggfunc="mean")
    t17_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Synthetic high-dimensional noise degradation (ARI, $3$-seed mean across $d_{\text{noise}} \in [0, 10{,}000]$ and $4$ noise distributions).}",
        r"\label{tab:supp_synthetic_noise}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrccccc@{}}",
        r"\toprule",
        r"\textbf{Noise Kind} & \textbf{$d_{\text{noise}}$} & \textbf{RABC} & \textbf{GAC (ICC-v2)} & \textbf{StdCons} & \textbf{K-Means} & \textbf{Ward} \\",
        r"\midrule",
    ]
    for nk in ["gaussian", "student_t", "sparse", "correlated"]:
        for dn in [0, 200, 1000, 5000, 10000]:
            row = syn_piv.loc[(nk, dn)]
            mx = float(row.max())
            cells = [f"$\\mathbf{{{row[a]:.3f}}}$" if abs(row[a] - mx) <= 1e-4 else f"${row[a]:.3f}$" for a in ["icc_v3", "icc_v2", "standard_consensus", "kmeans", "ward"]]
            t17_lines.append(f"{_tex_escape(nk)} & ${dn:,}$ & " + " & ".join(cells) + r" \\")
        if nk != "correlated":
            t17_lines.append(r"\midrule")
    t17_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (SUPP_TEX_DIR / "gen/Table17.tex").write_text("\n".join(t17_lines) + "\n", encoding="utf-8")

    # Table 2 (Main): Algorithm Taxonomy, Complexity & Algorithm-Matched Internal CVIs
    t2_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Evaluated clustering algorithms ($M=16$), asymptotic space/time complexity, and algorithm-matched internal validation indices computed in both ambient and active/native spaces.}",
        r"\label{tab:algorithm_taxonomy}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llllll@{}}",
        r"\toprule",
        r"\textbf{Algorithm} & \textbf{Family} & \textbf{Time / Space} & \textbf{Inductive?} & \textbf{Native Geometry} & \textbf{Matched Internal CVIs} \\",
        r"\midrule",
        r"\textbf{RABC (Proposed)} & Adaptive Multi-View Bipartite & $O(NL + ND r)$ / $O(NL)$ & Yes (Nystr\"om) & SNN / Spherical / Eucl. & SNN-Mod, NCut, Conductance, Active Sil., DBCV \\",
        r"GAC (ICC-v2) & Bimodal Anchor Consensus & $O(M N L + N L^2)$ / $O(NL)$ & Yes (Centroids) & Bimodal Euclidean & Active/Subspace Sil., SNN-Mod, Inertia Ratio \\",
        r"ICC-v1 & Bimodal Dense Consensus & $O(N^2)$ / $O(N^2)$ & No & Bimodal Euclidean & Subspace Sil., SNN-Mod, CH, DB \\",
        r"StdCons & Dense Co-Association & $O(N^2)$ / $O(N^2)$ & No & Dense Co-Assoc. & SNN-Mod, NCut, Conductance, Ambient Sil. \\",
        r"CoreHalo (Li 2019) & Core-Halo Dense Consensus & $O(N^2)$ / $O(N^2)$ & No & Co-Assoc. Core-Halo & SNN-Mod, NCut, Conductance, DBCV \\",
        r"CoHiRF & Hierarchical Random Features & $O(M N D_{\text{sub}})$ / $O(N)$ & No & Random Subspaces & SNN-Mod, Conductance, Ambient Sil. \\",
        r"FCAG & Anchor Graph Transfer-Cut & $O(N L^2)$ / $O(NL)$ & No & Anchor Bipartite & Native Bipartite NCut/Mod, Active Sil. \\",
        r"FastMVC* & Random-Subspace Anchor Proxy & $O(N L^2)$ / $O(NL)$ & No & Anchor Bipartite & Native Bipartite NCut/Mod, Active Sil. \\",
        r"Spectral-SNN & Sparse Jaccard-SNN Spectral & $O(N k_{\text{nn}} + N^2)$ / $O(N k_{\text{nn}})$ & No & Jaccard $k$-NN Graph & SNN-Mod, NCut, Conductance, DBCV, Active Sil. \\",
        r"Spectral & RBF Affinity Laplacian & $O(N^2)$ / $O(N^2)$ & No & RBF Affinity Graph & Native/SNN NCut, Modularity, Active Sil. \\",
        r"DEC & Deep Embedded Clustering & $O(E_{\text{ep}} N D)$ / $O(N d)$ & Yes (Encoder) & Latent AE Space & Latent Sil., Latent CH, Latent DB, Ambient Sil. \\",
        r"K-Means / Sparse KM & Centroid Partitioning & $O(N D K)$ / $O(N)$ & Yes (Centroids) & Euclidean / L1-Weighted & Silhouette, CH, DB, Inertia Ratio \\",
        r"Ward & Agglomerative Hierarchical & $O(N^2 \log N)$ / $O(N^2)$ & No & Euclidean Linkage & Cophenetic Corr., Inertia Ratio, Silhouette \\",
        r"GMM & Probabilistic Mixture & $O(N K d^2)$ / $O(N K)$ & Yes (Posterior) & Elliptical Gaussian & BIC, ICL, Silhouette \\",
        r"FCM & Fuzzy Membership Partition & $O(N D K)$ / $O(N K)$ & Yes (Membership) & Euclidean Fuzzy & FPC, Partition Entropy, Xie--Beni, Crisp Sil. \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (MAIN_TEX_DIR / "gen/Table2.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    # Table 11 (Supp): Primary Tier NMI Summary across Top 8 Methods (representative subset)
    piv_nmi = df_prim.pivot_table(index="dataset", columns="algorithm", values="nmi", aggfunc="mean")
    t11_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Primary Tier external NMI across $15$ representative multi-domain cohorts ($3$-seed mean; bold = row winner across all $16$ methods).}",
        r"\label{tab:supp_nmi_summary}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l" + "c" * len(top8) + r"@{}}",
        r"\toprule",
        r"\textbf{Cohort} & " + " & ".join(f"\\textbf{{{PRETTY_ALGO.get(a, a)}}}" for a in top8) + r" \\",
        r"\midrule",
    ]
    rep15 = ["cns", "colon", "leukemia", "ovarian", "prostate", "srbct", "lung_gordon", "lung_bhattacharjee", "tcga_pancan_uci401", "mice_protein", "digits_10c", "isolet", "yale_b", "har", "newsgroups20"]
    for ds in rep15:
        row = piv_nmi.loc[ds]
        mx = float(row.max())
        cells = []
        for a in top8:
            v = float(row[a]) if pd.notna(row[a]) else float("nan")
            cells.append("T/O" if not np.isfinite(v) else (f"$\\mathbf{{{v:.3f}}}$" if abs(v - mx) <= 1e-4 else f"${v:.3f}$"))
        t11_lines.append(f"{_tex_escape(ds)} & " + " & ".join(cells) + r" \\")
    t11_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (SUPP_TEX_DIR / "gen/Table11.tex").write_text("\n".join(t11_lines) + "\n", encoding="utf-8")

    # Table 13 (Supp): Biomed-6 Permuted-Null Stability & Degeneracy Counts
    t13_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Biomed-6 permuted-null stability controls and Rule ($\text{i}'$) non-degeneracy audit across all $16$ evaluated methods.}",
        r"\label{tab:supp_null_degen}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccc|ccc@{}}",
        r"\toprule",
        r"\textbf{Algorithm} & \textbf{Real Deg. (/6)} & \textbf{Null Deg. (/6)} & \textbf{Median Real Stab.} & \textbf{Median Null Stab.} & \textbf{Median Real $K_{\text{eff}}$} & \textbf{Median Ambient Sil.} \\",
        r"\midrule",
    ]
    for algo in [r["method"] for r in rank_all["ranks"]]:
        sub_r = bio_r.xs(algo, level="algorithm")
        sub_n = bio_n.xs(algo, level="algorithm")
        t13_lines.append(
            f"{PRETTY_ALGO.get(algo, algo)} & {int(sub_r['is_degenerate'].sum())} & {int(sub_n['is_degenerate'].sum())} & "
            f"{_fmt(float(sub_r['subsample_pairwise_ari_mean'].median()))} & {_fmt(float(sub_n['subsample_pairwise_ari_mean'].median()))} & "
            f"${float(sub_r['k_effective'].median()):.1f}$ & {_fmt(float(sub_r['silhouette'].median()))} \\\\"
        )
    t13_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (SUPP_TEX_DIR / "gen/Table13.tex").write_text("\n".join(t13_lines) + "\n", encoding="utf-8")

    # Table 14 (Supp): Pairwise Wilcoxon-Holm Detailed Report (M=16)
    t14_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Detailed pairwise Wilcoxon signed-rank tests with Holm--Bonferroni correction comparing \textbf{RABC} against each baseline across $45$ Primary Tier cohorts.}",
        r"\label{tab:supp_wilcoxon_full}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Comparator} & \textbf{Paired $N$} & \textbf{W / T / L} & \textbf{Wilcoxon $W$} & \textbf{HL Shift ($95\%$ CI)} & \textbf{Rank-Biserial $r$} & \textbf{Raw $p$} & \textbf{Holm $p$} \\",
        r"\midrule",
    ]
    for _, w in df_wilc_all.iterrows():
        m = str(w["method"])
        ci_s = f"$+{w['hl_shift']:.3f}$ ($[{w['hl_ci_low']:.3f}, {w['hl_ci_high']:.3f}]$)"
        wtl = f"{int(w['wins'])} / {int(w['ties'])} / {int(w['losses'])}"
        t14_lines.append(
            f"{PRETTY_ALGO.get(m, m)} & ${int(w['n_paired'])}$ & {wtl} & ${w['wilcoxon_stat']:.1f}$ & "
            f"{ci_s} & ${w['rank_biserial']:.3f}$ & {_fmt_p(w['p_raw'])} & {_fmt_p(w['p_holm'])} \\\\"
        )
    t14_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (SUPP_TEX_DIR / "gen/Table14.tex").write_text("\n".join(t14_lines) + "\n", encoding="utf-8")

    # Table 15 (Supp): Per-Dataset Ablation ARI across 12 Cohorts
    v_order = ["Full_ICC_v3", "No_HBGF_Consensus", "No_K_Scaled_Anchors", "No_SNN_Spectral", "No_Bimodal_Pool", "No_PC1_Guard", "No_Balanced_SVD"]
    t15_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Per-dataset ablation ARI ($3$-seed mean) across $12$ representative multi-domain cohorts.}",
        r"\label{tab:supp_ablation_per_dataset}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Cohort} & \textbf{Full} & \textbf{w/o HBGF} & \textbf{w/o $K$-Anc} & \textbf{w/o SNN} & \textbf{w/o Bimodal} & \textbf{w/o PC1 Guard} & \textbf{w/o Bal-SVD} \\",
        r"\midrule",
    ]
    for ds in apiv.index:
        row = apiv.loc[ds]
        mx = float(row.max())
        cells = [f"$\\mathbf{{{row[v]:.3f}}}$" if abs(row[v] - mx) <= 1e-4 else f"${row[v]:.3f}$" for v in v_order]
        t15_lines.append(f"{_tex_escape(ds)} & " + " & ".join(cells) + r" \\")
    t15_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (SUPP_TEX_DIR / "gen/Table15.tex").write_text("\n".join(t15_lines) + "\n", encoding="utf-8")

    # Table 16 (Supp): Ablation Architectural Specification
    t16_lines = [
        r"\begin{table*}[!t]",
        r"\caption{Architectural specification of \textbf{RABC} controlled ablation variants.}",
        r"\label{tab:ablation_spec}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Variant} & \textbf{Bimodal Pool} & \textbf{Jaccard-SNN} & \textbf{Balanced SVD} & \textbf{PC1 Guard} & \textbf{$K$-Scaled Anchors} & \textbf{HBGF Consensus} \\",
        r"\midrule",
        r"\textbf{Full RABC} & Yes & Yes & Yes & Yes & Yes & Yes \\",
        r"w/o HBGF Consensus & Yes & Yes & Yes & Yes & Yes & No \\",
        r"w/o $K$-Scaled Anchors & Yes & Yes & Yes & Yes & No ($L=40$) & Yes \\",
        r"w/o Jaccard-SNN & Yes & No & Yes & Yes & Yes & Yes \\",
        r"w/o Bimodal Pool & No & Yes & Yes & Yes & Yes & Yes \\",
        r"w/o PC1 Guard & Yes & Yes & Yes & No & Yes & Yes \\",
        r"w/o Balanced SVD & Yes & Yes & No & Yes & Yes & Yes \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (SUPP_TEX_DIR / "gen/Table16.tex").write_text("\n".join(t16_lines) + "\n", encoding="utf-8")

    print("Successfully generated numbers.tex and all data-driven gen/Table*.tex files.")


if __name__ == "__main__":
    generate_numbers_and_tables()
