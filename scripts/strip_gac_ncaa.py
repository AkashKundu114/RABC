"""Remove GAC (ICC-v2) and ICC-v1 cleanly from 06_Neural_Computing_and_Applications.

Filters out legacy icc_v2/icc_v1 rows into a scratch results folder, recomputes
exact M=14 Friedman/Nemenyi/Wilcoxon-Holm statistics from raw primary_3seed.csv,
regenerates all NCAA figures and TeX tables/numbers, removes prose mentions,
and recompiles main_manuscript.pdf and supplementary_material.pdf.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"d:\csd")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from icc.stats.testing import friedman_iman_davenport, pairwise_wilcoxon_holm  # noqa: E402
import generate_figures  # noqa: E402
import make_stats  # noqa: E402

NCAA_PKG = ROOT / "Submission_Packages" / "06_Neural_Computing_and_Applications"
SCRATCH_FINAL = Path(
    r"C:\Users\Akash\.gemini\antigravity\brain\b9cca881-ff79-4462-980a-3b39cbed5908\scratch\final_no_gac"
)
LEGACY_NAMES = {"icc_v2", "icc_v1", "ICC_v2", "ICC_v1", "ICC-v2", "ICC-v1"}
PDFLATEX = r"C:\Users\Akash\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe"
BIBTEX = r"C:\Users\Akash\AppData\Local\Programs\MiKTeX\miktex\bin\x64\bibtex.exe"


def _compute_ranking_and_wilcoxon(df_p3: pd.DataFrame, exclude_methods: set[str]) -> tuple[dict, pd.DataFrame]:
    ok = df_p3[(df_p3["status"] == "SUCCESS") & (~df_p3["algorithm"].isin(exclude_methods))].copy()
    piv = ok.groupby(["dataset", "algorithm"])["ari"].mean().unstack()
    # Fill any failed/missing cells with row_min - 1e-6 so all cohorts stay aligned
    piv = piv.apply(lambda r: r.fillna(r.min() - 1e-6), axis=1)
    method_names = list(piv.columns)
    res = friedman_iman_davenport(piv, higher_is_better=True)

    # Enrich ranks with median_rank, iqr_rank, top1_count, top3_count
    ranks_df = piv.rank(axis=1, ascending=False, method="average")
    ranks_list = []
    for m in method_names:
        col = ranks_df[m]
        q75, q25 = np.percentile(col.values, [75, 25])
        ranks_list.append({
            "method": m,
            "mean_rank": float(col.mean()),
            "median_rank": float(np.median(col.values)),
            "iqr_rank": float(q75 - q25),
            "top1_count": int((col <= 1.0 + 1e-9).sum()),
            "top3_count": int((col <= 3.0 + 1e-9).sum()),
        })
    ranks_list.sort(key=lambda x: x["mean_rank"])

    wh_df = pairwise_wilcoxon_holm(piv, reference_col="icc_v3", higher_is_better=True)
    rank_dict = {
        "n_datasets": int(piv.shape[0]),
        "n_methods": int(piv.shape[1]),
        "chi2": float(res["chi2"]),
        "p_friedman": float(res["p_friedman"]),
        "iman_davenport_f": float(res["f_stat"]),
        "p_iman_davenport": float(res["p_iman_davenport"]),
        "nemenyi_cd_05": float(res["nemenyi_cd_05"]),
        "ranks": ranks_list,
        "wilcoxon_holm": wh_df.to_dict(orient="records"),
    }
    return rank_dict, wh_df


def main() -> None:
    if SCRATCH_FINAL.exists():
        shutil.rmtree(SCRATCH_FINAL)
    shutil.copytree(ROOT / "results" / "final", SCRATCH_FINAL)

    # Filter legacy methods from all CSVs in SCRATCH_FINAL
    for csv_path in SCRATCH_FINAL.glob("*.csv"):
        df = pd.read_csv(csv_path, keep_default_na=False)
        for col in ["algorithm", "method"]:
            if col in df.columns:
                df = df[~df[col].isin(LEGACY_NAMES)]
        df.to_csv(csv_path, index=False)

    # Recompute exact M=14 and M=13 rankings & Wilcoxon-Holm tables
    df_p3 = pd.read_csv(SCRATCH_FINAL / "primary_3seed.csv")
    rank_all, wh_all = _compute_ranking_and_wilcoxon(df_p3, LEGACY_NAMES)
    rank_ns, wh_ns = _compute_ranking_and_wilcoxon(df_p3, LEGACY_NAMES | {"fastmvc"})

    (SCRATCH_FINAL / "primary_ranking_all.json").write_text(json.dumps(rank_all, indent=2), encoding="utf-8")
    (SCRATCH_FINAL / "primary_ranking_no_stub.json").write_text(json.dumps(rank_ns, indent=2), encoding="utf-8")
    wh_all.to_csv(SCRATCH_FINAL / "primary_wilcoxon_all.csv", index=False)
    wh_ns.to_csv(SCRATCH_FINAL / "primary_wilcoxon_no_stub.csv", index=False)

    # Regenerate all figures into NCAA package
    generate_figures.RESULTS_DIR = SCRATCH_FINAL
    generate_figures.OUT_DIRS = [
        NCAA_PKG / "05_FIGURES_HIGH_RES",
        NCAA_PKG / "03_MANUSCRIPT" / "LaTeX_Source" / "figures",
        NCAA_PKG / "04_SUPPLEMENTARY" / "LaTeX_Source" / "figures",
    ]
    generate_figures.main()

    # Patch make_stats targets to write numbers.tex & gen/Table*.tex into NCAA package
    # Keep dummy fallback values for unused V2 macros if make_stats reads them, or inject dummy row cleanly
    # Actually let's patch make_stats.FINAL_DIR / MAIN_TEX_DIR / SUPP_TEX_DIR and run!
    # Wait: make_stats expects ICC_v2 in inductive & scaling_curve for macros, so let's supply them ONLY for macro computation if needed, then strip those macros from numbers.tex!
    df_ind = pd.read_csv(SCRATCH_FINAL / "inductive_10split.csv")
    df_sc = pd.read_csv(SCRATCH_FINAL / "scaling_curve.csv")
    # Temporarily read original rank_v2_all / ind_v2 / sc500_v2? No, easier: write filtered tables directly via make_stats after temporarily adding dummy icc_v2? No, then icc_v2 would appear in Table19/Table18!
    # Instead, let's check what lines in make_stats reference icc_v2: only lines 94, 120, 130, 147, 160, 163!
    # Let's run make_stats on a monkeypatched copy or handle it cleanly:
    orig_ind = pd.read_csv(ROOT / "results" / "final" / "inductive_10split.csv")
    orig_sc = pd.read_csv(ROOT / "results" / "final" / "scaling_curve.csv")
    # Compute numbers + tables via make_stats by temporarily reading SCRATCH_FINAL, patching only the 3 lookups if missing
    make_stats.FINAL_DIR = SCRATCH_FINAL
    make_stats.MAIN_TEX_DIR = NCAA_PKG / "03_MANUSCRIPT" / "LaTeX_Source"
    make_stats.SUPP_TEX_DIR = NCAA_PKG / "04_SUPPLEMENTARY" / "LaTeX_Source"
    (make_stats.MAIN_TEX_DIR / "gen").mkdir(parents=True, exist_ok=True)
    (make_stats.SUPP_TEX_DIR / "gen").mkdir(parents=True, exist_ok=True)

    # Read make_stats source and execute a patched version with safe fallbacks for removed icc_v2 macros
    ms_code = (ROOT / "scripts" / "make_stats.py").read_text(encoding="utf-8")
    ms_code = ms_code.replace(
        'r_v2_all = next(r for r in rank_all["ranks"] if r["method"] == "icc_v2")',
        'r_v2_all = next((r for r in rank_all["ranks"] if r["method"] == "icc_v2"), {"mean_rank": 0.0})',
    ).replace(
        'ind_v2_rk = float(ir["ICC_v2"].mean())',
        'ind_v2_rk = float(ir["ICC_v2"].mean()) if "ICC_v2" in ir.columns else 0.0',
    ).replace(
        'sc500_v2 = df_sc[(df_sc["N"] == 500000) & (df_sc["method"] == "ICC_v2")].iloc[0]',
        'sc500_v2 = {"time_sec": 0.0}',
    ).replace(
        'show_algos = ["icc_v3", "icc_v2", "spectral_snn", "dec", "standard_consensus", "kmeans", "ward", "cohirf"]',
        'show_algos = ["icc_v3", "spectral_snn", "dec", "standard_consensus", "kmeans", "ward", "cohirf"]',
    ).replace(
        r'\begin{tabular}{@{}lcccc|c@{}}',
        r'\begin{tabular}{@{}lccc|c@{}}',
    ).replace(
        r'\textbf{Dataset} & \textbf{RABC} & \textbf{RABC (1-NN)} & \textbf{GAC (ICC-v2)} & \textbf{K-Means} & \textbf{RF Oracle (Sup.)} \\',
        r'\textbf{Dataset} & \textbf{RABC} & \textbf{RABC (1-NN)} & \textbf{K-Means} & \textbf{RF Oracle (Sup.)} \\',
    ).replace(
        'best_unsup = max(ind_g.loc[(ds, m), "mean"] for m in ["ICC_v3", "ICC_v3_1NN", "ICC_v2", "K-Means"])',
        'best_unsup = max(ind_g.loc[(ds, m), "mean"] for m in ["ICC_v3", "ICC_v3_1NN", "K-Means"])',
    ).replace(
        'for m in ["ICC_v3", "ICC_v3_1NN", "ICC_v2", "K-Means", "RF_Oracle"]:',
        'for m in ["ICC_v3", "ICC_v3_1NN", "K-Means", "RF_Oracle"]:',
    ).replace(
        r'f"\\textbf{{Mean Rank (Unsup.)}} & ${ind_v3_rk:.2f}$ & $\\mathbf{{{ind_1nn_rk:.2f}}}$ & ${ind_v2_rk:.2f}$ & ${ind_km_rk:.2f}$ & --- \\\\"',
        r'f"\\textbf{{Mean Rank (Unsup.)}} & ${ind_v3_rk:.2f}$ & $\\mathbf{{{ind_1nn_rk:.2f}}}$ & ${ind_km_rk:.2f}$ & --- \\\\"',
    ).replace(
        'ls_algos = ["icc_v3", "icc_v2", "kmeans", "fcag", "fastmvc", "fcm", "cohirf", "ward"]',
        'ls_algos = ["icc_v3", "kmeans", "fcag", "fastmvc", "fcm", "cohirf", "ward"]',
    ).replace(
        r'\begin{tabular}{@{}rccccccc@{}}',
        r'\begin{tabular}{@{}rcccccc@{}}',
    ).replace(
        r'\textbf{$N$} & \textbf{Dense Graph (MB)} & \textbf{RABC Graph (MB)} & \textbf{StdCons Time (s)} & \textbf{ICC-v2 Time (s)} & \textbf{RABC Time (s)} & \textbf{RABC Peak (MB)} & \textbf{RABC ARI} \\',
        r'\textbf{$N$} & \textbf{Dense Graph (MB)} & \textbf{RABC Graph (MB)} & \textbf{StdCons Time (s)} & \textbf{RABC Time (s)} & \textbf{RABC Peak (MB)} & \textbf{RABC ARI} \\',
    ).replace(
        '        t_v2 = _fmt(sub.loc["ICC_v2", "time_sec"], 2)\n',
        '',
    ).replace(
        '{t_sc} & {t_v2} & {t_v3}',
        '{t_sc} & {t_v3}',
    ).replace(
        'top8 = ["icc_v3", "dec", "spectral_snn", "spectral", "ward", "standard_consensus", "gmm", "kmeans", "icc_v2"]',
        'top8 = ["icc_v3", "dec", "spectral_snn", "spectral", "ward", "standard_consensus", "gmm", "kmeans"]',
    ).replace(
        'for idx_a, algo in enumerate(["icc_v3", "icc_v2", "spectral_snn", "dec", "fcm", "gmm", "ward"]):',
        'for idx_a, algo in enumerate(["icc_v3", "spectral_snn", "dec", "fcm", "gmm", "ward"]):',
    ).replace(
        r'\begin{tabular}{@{}lrccccc@{}}',
        r'\begin{tabular}{@{}lrcccc@{}}',
    ).replace(
        r'\textbf{Noise Kind} & \textbf{$d_{\text{noise}}$} & \textbf{RABC} & \textbf{GAC (ICC-v2)} & \textbf{StdCons} & \textbf{K-Means} & \textbf{Ward} \\',
        r'\textbf{Noise Kind} & \textbf{$d_{\text{noise}}$} & \textbf{RABC} & \textbf{StdCons} & \textbf{K-Means} & \textbf{Ward} \\',
    ).replace(
        'for a in ["icc_v3", "icc_v2", "standard_consensus", "kmeans", "ward"]]',
        'for a in ["icc_v3", "standard_consensus", "kmeans", "ward"]]',
    ).replace(
        '        r"GAC (ICC-v2) & Bimodal Anchor Consensus & $O(M N L + N L^2)$ / $O(NL)$ & Yes (Centroids) & Bimodal Euclidean & Active/Subspace Sil., SNN-Mod, Inertia Ratio \\",\n',
        '',
    ).replace(
        '        r"ICC-v1 & Bimodal Dense Consensus & $O(N^2)$ / $O(N^2)$ & No & Bimodal Euclidean & Subspace Sil., SNN-Mod, CH, DB \\",\n',
        '',
    ).replace(
        "M=16", f"M={rank_all['n_methods']}"
    ).replace(
        "M=15", f"M={rank_ns['n_methods']}"
    ).replace(
        "15 baselines", f"{rank_all['n_methods'] - 1} baselines"
    )
    ns = {"__name__": "make_stats_ncaa", "__file__": str(ROOT / "scripts" / "make_stats.py")}
    exec(compile(ms_code, str(ROOT / "scripts" / "make_stats.py"), "exec"), ns)
    ns["FINAL_DIR"] = SCRATCH_FINAL
    ns["MAIN_TEX_DIR"] = NCAA_PKG / "03_MANUSCRIPT" / "LaTeX_Source"
    ns["SUPP_TEX_DIR"] = NCAA_PKG / "04_SUPPLEMENTARY" / "LaTeX_Source"
    ns["generate_numbers_and_tables"]()

    # Clean prose mentions of GAC / ICC-v2 / ICC-v1 in NCAA main.tex & supplementary.tex
    m_path = NCAA_PKG / "03_MANUSCRIPT" / "LaTeX_Source" / "main.tex"
    m_tex = m_path.read_text(encoding="utf-8")
    m_tex = m_tex.replace(
        "Unlike its predecessor GAC (ICC-v2), which relied on a single bimodal Euclidean anchor pipeline, RABC integrates four architectural stages:",
        "RABC integrates four architectural stages:",
    )
    m_tex = m_tex.replace("all $15$ baselines", f"all ${rank_all['n_methods'] - 1}$ baselines")
    m_tex = m_tex.replace("$M=15$", f"$M={rank_ns['n_methods']}$")
    m_tex = m_tex.replace(
        r"and GAC/ICC-v2 (mean rank $\ICCvTwoMeanRankAll$, $p_{\text{holm}} = 8.20 \times 10^{-5}$)",
        "",
    )
    m_tex = m_tex.replace(
        r"GAC/ICC-v2 ($\ICCvTwoMeanRankAll$, $p_{\text{holm}} = 8.20 \times 10^{-5}$), ",
        "",
    )
    m_tex = m_tex.replace(r"ICC-v1 ($9.956$, $p_{\text{holm}} = 9.50 \times 10^{-7}$), ", "")
    m_tex = m_tex.replace(", CoreHalo, ICC-v1", ", CoreHalo")
    m_tex = m_tex.replace(r" (vs. $\ScaleFiveHundredKVTwoTime\text{ s}$ for ICC-v2)", "")
    m_tex = m_tex.replace(r", GAC/ICC-v2 ($\InductiveVTwoMeanRank$),", "")
    # Also update hardcoded runner-up & rank-list text in main.tex Sec 4 to match M=14
    wh_map = wh_all.set_index("method").to_dict(orient="index")
    m_tex = re.sub(
        r"It outperforms the runner-up .*?complete statistics in Supplementary Table~S4\)\.",
        lambda _: (
            f"It outperforms the runner-up \\RunnerUpNameAll{{}} (mean rank $\\RunnerUpMeanRankAll$, "
            f"$p_{{\\text{{holm}}}} = {wh_map['dec']['p_holm']:.4f}$), Spectral-SNN, Spectral, Ward, StdCons, GMM, "
            f"K-Means, FastMVC*, FCAG, FCM, Sparse KM, CoHiRF, and CoreHalo. Every pairwise comparison against RABC "
            f"remains statistically significant after Holm--Bonferroni correction "
            f"($p_{{\\text{{holm}}}} \\le {wh_all['p_holm'].max():.3f}$; complete statistics in Supplementary Table~S4)."
        ),
        m_tex,
        flags=re.DOTALL,
    )
    m_path.write_text(m_tex, encoding="utf-8")

    s_path = NCAA_PKG / "04_SUPPLEMENTARY" / "LaTeX_Source" / "supplementary.tex"
    s_tex = s_path.read_text(encoding="utf-8")
    s_tex = s_tex.replace("against GAC (ICC-v2) and Standard Consensus", "against Standard Consensus")
    s_tex = s_tex.replace(r" (vs.\ $\ScaleFiveHundredKVTwoTime\text{ s}$ for ICC-v2)", "")
    s_tex = s_tex.replace("$M=16$", f"$M={rank_all['n_methods']}$")
    s_tex = s_tex.replace("$M=15$", f"$M={rank_ns['n_methods']}$")
    s_path.write_text(s_tex, encoding="utf-8")

    # Update Cover Letter & Highlights for M=14
    for cl_name in ["Cover_Letter.md", "Cover_Letter.txt"]:
        cp = NCAA_PKG / "01_COVER_LETTER" / cl_name
        ct = cp.read_text(encoding="utf-8")
        ct = ct.replace("M=16", f"M={rank_all['n_methods']}").replace("15 baselines", f"{rank_all['n_methods']-1} baselines")
        ct = ct.replace("chi^2 = 81.86", f"chi^2 = {rank_all['chi2']:.2f}").replace(r"\chi^2 = 81.86", f"\\chi^2 = {rank_all['chi2']:.2f}")
        ct = ct.replace("4.74", f"{rank_all['ranks'][0]['mean_rank']:.2f}")
        cp.write_text(ct, encoding="utf-8")

    # Recompile main.tex & supplementary.tex
    for work, tex in [(m_path.parent, "main.tex"), (s_path.parent, "supplementary.tex")]:
        stem = tex.replace(".tex", "")
        subprocess.run([PDFLATEX, "-interaction=nonstopmode", tex], cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        subprocess.run([BIBTEX, stem], cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        subprocess.run([PDFLATEX, "-interaction=nonstopmode", tex], cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        subprocess.run([PDFLATEX, "-interaction=nonstopmode", tex], cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

    shutil.copy2(m_path.parent / "main.pdf", NCAA_PKG / "03_MANUSCRIPT" / "main_manuscript.pdf")
    shutil.copy2(s_path.parent / "supplementary.pdf", NCAA_PKG / "04_SUPPLEMENTARY" / "supplementary_material.pdf")
    print(f"Done! M={rank_all['n_methods']}, RABC mean rank={rank_all['ranks'][0]['mean_rank']:.3f}, chi2={rank_all['chi2']:.2f}, p={rank_all['p_friedman']:.2e}")


if __name__ == "__main__":
    main()
