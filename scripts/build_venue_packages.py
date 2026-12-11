"""Build sequential, venue-tailored submission packages from verified RABC assets.

Note: These packages are prepared as sequential submission options (submit to ONE
journal at a time; never submit simultaneously to multiple venues).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(r"d:\csd")
SRC_PKG = ROOT / "DMKD_Submission_Package"
OUT_ROOT = ROOT / "Submission_Packages"
PDFLATEX = r"C:\Users\Akash\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe"
BIBTEX = r"C:\Users\Akash\AppData\Local\Programs\MiKTeX\miktex\bin\x64\bibtex.exe"

VENUES = [
    {
        "dir": "01_SN_Computer_Science",
        "journal": "SN Computer Science",
        "publisher": "Springer Nature",
        "editor": "Editors-in-Chief, SN Computer Science",
        "short_title": "RABC and Diagnostic Validation",
        "title": "Regime-Adaptive Bipartite Consensus and Diagnostic Validation for High-Dimensional Clustering",
        "keywords": "High-dimensional clustering, Consensus clustering, Bipartite anchor graphs, Shared nearest neighbors, Internal validation indices, Large-scale clustering",
        "abstract": (
            r"Subsample stability is widely used to assess clustering reliability, yet in high-dimensional "
            r"settings ($D \gg N$) reproducibility alone does not guarantee recovery of meaningful structure. "
            r"First, we present a reproducible diagnostic audit across six high-dimensional biomedical cohorts "
            r"($D/N > 20$; $96$ method--cohort cells over $M=16$ algorithms and $30 \times 80\%$ stratified subsamples) "
            r"combining subsample stability, column-permuted null controls, Rule~($\text{i}'$) degeneracy screening, "
            r"and algorithm-matched internal validation indices (ambient Silhouette alongside native SNN-Modularity, "
            r"Normalized Cut, Conductance, Latent Silhouette, and Inertia Ratio). Real stability (median $0.481$) "
            r"separates from permuted-null stability (median $0.018$) yet correlates weakly with external ARI "
            r"($\rho = 0.20$, $p = 0.058$), while ambient Silhouette correlates negatively with ARI ($\rho = -0.32$) "
            r"and $\BiomedSixTotalDegenerate/96$ baseline cells collapse into near-singleton partitions. "
            r"Second, we introduce \textbf{RABC} (\emph{Regime-Adaptive Bipartite Consensus}), a strictly unsupervised, "
            r"scalable ($O(NL)$ auxiliary memory) framework integrating Marchenko--Pastur denoising, occupancy-adjusted "
            r"winsorized bimodality gating, multi-geometry SNN and bipartite Transfer-Cut views, rank-1 confounder "
            r"regularization, and inductive out-of-sample projection. Across $\PrimaryCohortCount$ deduplicated Primary Tier "
            r"cohorts ($3$ seeds/cell; $M=16$ methods), Friedman testing rejects parity ($\chi^2 = \FriedmanChiSqAll$, "
            r"$p = \FriedmanPAll$; Nemenyi $\text{CD}_{0.05} = \NemenyiCDAll$), and \textbf{RABC} achieves Rank~\#1 "
            r"(mean rank $\ICCvThreeMeanRankAll$, median $\ICCvThreeMedianRankAll$), outperforming all $15$ baselines "
            r"($p_{\text{holm}} \le 0.021$). On Large-Scale Stress Tier cohorts up to $2{,}280{,}090$ observations, "
            r"RABC finishes in $\CifarVThreeTime\text{ s}$ on CIFAR-10 ($\text{ARI}=\CifarVThreeARI$), "
            r"$\CovertypeVThreeTime\text{ s}$ on Covertype, and $\UnswVThreeTime\text{ s}$ on UNSW-NB15."
        ),
        "pitch": (
            "This manuscript fits SN Computer Science's scope in scalable machine learning, data science engineering, "
            "and reproducible algorithmic benchmarking, pairing a rigorous diagnostic study of cluster validation with "
            "an O(NL)-memory, Rank-#1 clustering algorithm verified up to 2.28M samples."
        ),
    },
    {
        "dir": "02_Pattern_Analysis_and_Applications",
        "journal": "Pattern Analysis and Applications",
        "publisher": "Springer Nature",
        "editor": "Editors-in-Chief, Pattern Analysis and Applications",
        "short_title": "Multi-Geometry Bipartite Consensus",
        "title": "Multi-Geometry Bipartite Consensus and Internal Validity Auditing in High-Dimensional Pattern Spaces",
        "keywords": "Pattern analysis, Subspace clustering, Bipartite consensus, Shared nearest neighbors, Internal cluster validity, High-dimensional manifolds",
        "abstract": (
            r"Discovering genuine cluster structure in high-dimensional pattern spaces is complicated by distance "
            r"concentration, rank-1 technical confounders, and degenerate partition collapse. Through a systematic "
            r"audit of $M=16$ clustering algorithms across six high-dimensional biomedical cohorts ($D/N > 20$; "
            r"$30 \times 80\%$ stratified subsamples), we show that ambient Euclidean Silhouette penalizes successful "
            r"subspace partitions ($\rho = -0.32$ with ground-truth ARI) and that resampling stability alone "
            r"(median $0.481$ vs.\ permuted-null $0.018$) correlates weakly with external validity ($\rho = 0.20$), "
            r"necessitating native-space internal cluster validity indices (SNN-Modularity, Normalized Cut, "
            r"Conductance, Active-Subspace Silhouette, and Latent Silhouette) alongside Rule~($\text{i}'$) degeneracy "
            r"screening ($\BiomedSixTotalDegenerate/96$ baseline collapses). To address these failure modes without "
            r"supervision, we propose \textbf{RABC} (\emph{Regime-Adaptive Bipartite Consensus}), which pairs "
            r"Marchenko--Pastur SVD denoising and winsorized Sarle bimodality gating with a multi-geometry "
            r"Shared-Nearest-Neighbor and $O(NL)$ bipartite Transfer-Cut bank across Euclidean, Spherical, "
            r"Square-Root Balanced, and Equalized views, governed by view-native selection and a rank-1 unimodal "
            r"confounder guard. Evaluated across $\PrimaryCohortCount$ deduplicated multi-domain cohorts (genomics, "
            r"image, audio, text, and tabular; $3$ seeds/cell), Friedman testing rejects parity "
            r"($\chi^2 = \FriedmanChiSqAll$, $p = \FriedmanPAll$), with \textbf{RABC} ranking \#1 overall "
            r"(mean rank $\ICCvThreeMeanRankAll$, Top-1 on $\ICCvThreeTopOneCount/\PrimaryCohortCount$ cohorts) "
            r"and beating all $15$ competing baselines under Holm--Bonferroni Wilcoxon tests ($p_{\text{holm}} \le 0.021$), "
            r"while extending inductively to unseen queries and scaling to $2.28\text{M}$ samples."
        ),
        "pitch": (
            "This manuscript aligns directly with Pattern Analysis and Applications' focus on statistical and "
            "structural pattern recognition, subspace/manifold clustering, and rigorous multi-domain experimental validation."
        ),
    },
    {
        "dir": "03_Intelligent_Data_Analysis",
        "journal": "Intelligent Data Analysis",
        "publisher": "IOS Press / Sage",
        "editor": "Editor-in-Chief, Intelligent Data Analysis",
        "short_title": "Joint Stability and Native-Space Validation",
        "title": "Joint Stability and Native-Space Internal Validation for High-Dimensional Clustering with Regime-Adaptive Bipartite Consensus",
        "keywords": "Intelligent data analysis, Cluster validation, Stability analysis, Consensus clustering, High-dimensional data mining, Non-parametric ranking",
        "abstract": (
            r"In high-dimensional data mining ($D \gg N$), practitioners frequently rely on subsample stability "
            r"or ambient Euclidean Silhouette to validate unsupervised partitions. Across $96$ method--cohort cells "
            r"($6$ biomedical cohorts, $M=16$ algorithms, $30 \times 80\%$ subsamples), we demonstrate that both "
            r"practices are unreliable in isolation: real stability ($0.481$) exceeds permuted-null controls ($0.018$) "
            r"yet correlates weakly with external ARI ($\rho = 0.20$), $\BiomedSixTotalDegenerate/96$ baseline cells "
            r"suffer near-singleton collapse, and ambient Silhouette correlates negatively with ARI ($\rho = -0.32$). "
            r"We establish an integrated diagnostic protocol coupling column-permuted nulls, Rule~($\text{i}'$) balance "
            r"audits, and algorithm-matched native-space internal indices. Building on these diagnostics, we present "
            r"\textbf{RABC} (\emph{Regime-Adaptive Bipartite Consensus}), a strictly unsupervised, label-free consensus "
            r"method combining Marchenko--Pastur denoising, winsorized bimodality gating, multi-geometry SNN and "
            r"$O(NL)$ bipartite Transfer-Cut representations, rank-1 confounder regularization, and inductive projection. "
            r"Across $\PrimaryCohortCount$ deduplicated benchmark cohorts evaluated via non-parametric Friedman and "
            r"Holm--Wilcoxon ranking ($\chi^2 = \FriedmanChiSqAll$, $p = \FriedmanPAll$), \textbf{RABC} achieves "
            r"Rank~\#1 (mean rank $\ICCvThreeMeanRankAll$, median $\ICCvThreeMedianRankAll$, Top-3 on "
            r"$\ICCvThreeTopThreeCount/\PrimaryCohortCount$ cohorts), outperforming all $15$ baselines "
            r"($p_{\text{holm}} \le 0.021$) and scaling to $2.28\text{M}$ records in $\UnswVThreeTime\text{ s}$."
        ),
        "pitch": (
            "This manuscript fits Intelligent Data Analysis' core emphasis on data pre-processing, unsupervised "
            "knowledge discovery, cluster validity diagnostics, and non-parametric multi-domain data mining evaluation."
        ),
    },
    {
        "dir": "04_Elsevier_Data_Knowledge_Engineering",
        "journal": "Data & Knowledge Engineering",
        "publisher": "Elsevier",
        "editor": "Editor-in-Chief, Data & Knowledge Engineering",
        "short_title": "Subspace Stability and RABC",
        "title": "Subspace Stability Auditing and Regime-Adaptive Bipartite Consensus for High-Dimensional Data Mining",
        "keywords": "Data mining, High-dimensional clustering, Consensus clustering, Internal cluster validity, Bipartite graphs, Non-parametric ranking",
        "abstract": (
            r"High-dimensional data mining ($D \gg N$) poses severe challenges for unsupervised cluster validation, "
            r"where resampling stability and ambient Euclidean Silhouette frequently disagree with true structural "
            r"organization. Through a systematic audit of $M=16$ clustering algorithms across six high-dimensional "
            r"biomedical cohorts ($D/N > 20$; $30 \times 80\%$ stratified subsamples), we show that real stability "
            r"(median $0.481$) exceeds column-permuted nulls (median $0.018$) yet correlates weakly with external ARI "
            r"($\rho = 0.20$, $p = 0.058$), while ambient Silhouette correlates negatively with ARI ($\rho = -0.32$) "
            r"and $\BiomedSixTotalDegenerate/96$ baseline cells suffer near-singleton collapse. Pairing permuted-null "
            r"controls and Rule~($\text{i}'$) balance screens with native-space internal indices (SNN-Modularity, "
            r"Normalized Cut, Conductance, Active-Subspace Silhouette, and Latent Silhouette) resolves this validation "
            r"blind spot. We further propose \textbf{RABC} (\emph{Regime-Adaptive Bipartite Consensus}), a strictly "
            r"unsupervised ($X, K$ only) consensus algorithm integrating Marchenko--Pastur SVD denoising, winsorized "
            r"bimodality gating, multi-geometry SNN and $O(NL)$ bipartite Transfer-Cut views, rank-1 confounder "
            r"regularization, and inductive out-of-sample projection. Across $\PrimaryCohortCount$ deduplicated multi-domain "
            r"cohorts evaluated by Friedman and Holm--Wilcoxon tests ($\chi^2 = \FriedmanChiSqAll$, $p = \FriedmanPAll$), "
            r"\textbf{RABC} achieves Rank~\#1 (mean rank $\ICCvThreeMeanRankAll$, median $\ICCvThreeMedianRankAll$, "
            r"Top-1 on $\ICCvThreeTopOneCount/\PrimaryCohortCount$ cohorts), outperforming all $15$ baselines "
            r"($p_{\text{holm}} \le 0.021$) and scaling to $2{,}280{,}090$ records in $\UnswVThreeTime\text{ s}$."
        ),
        "pitch": (
            "This manuscript aligns with Data & Knowledge Engineering's focus on scalable data mining algorithms, "
            "unsupervised knowledge extraction, rigorous validation methodology, and reproducible multi-domain benchmarking."
        ),
    },
    {
        "dir": "05_IEEE_Access",
        "journal": "IEEE Access",
        "publisher": "IEEE",
        "editor": "Editor-in-Chief, IEEE Access",
        "short_title": "Scalable RABC and Native-Space Validation",
        "title": "Scalable Regime-Adaptive Bipartite Consensus and Native-Space Validation for High-Dimensional Clustering",
        "keywords": "High-dimensional clustering, Consensus clustering, Bipartite anchor graphs, Shared nearest neighbors, Internal cluster validation, Scalable machine learning",
        "abstract": (
            r"Clustering high-dimensional and large-scale datasets requires both scalable algorithms and reliable "
            r"label-free validation metrics. First, across six high-dimensional biomedical cohorts ($D/N > 20$; "
            r"$96$ method--cohort cells over $M=16$ algorithms and $30 \times 80\%$ stratified subsamples), we "
            r"demonstrate that subsample stability (median $0.481$ vs.\ permuted-null $0.018$) correlates only weakly "
            r"with ground-truth ARI ($\rho = 0.20$), while ambient Euclidean Silhouette correlates negatively with ARI "
            r"($\rho = -0.32$) and $\BiomedSixTotalDegenerate/96$ baseline cells collapse into near-singleton partitions. "
            r"We establish an integrated diagnostic suite pairing permuted-null controls, Rule~($\text{i}'$) balance "
            r"screening, and algorithm-matched native-space internal indices. Second, we present \textbf{RABC} "
            r"(\emph{Regime-Adaptive Bipartite Consensus}), a strictly unsupervised, $O(NL)$-memory algorithm combining "
            r"Marchenko--Pastur denoising, occupancy-adjusted winsorized bimodality gating, multi-geometry SNN and "
            r"bipartite Transfer-Cut views, rank-1 confounder regularization, and inductive 1-NN projection. Across "
            r"$\PrimaryCohortCount$ deduplicated Primary Tier cohorts ($3$ seeds/cell; $M=16$ methods), Friedman testing "
            r"rejects parity ($\chi^2 = \FriedmanChiSqAll$, $p = \FriedmanPAll$; Nemenyi $\text{CD}_{0.05} = \NemenyiCDAll$), "
            r"and \textbf{RABC} ranks \#1 overall (mean rank $\ICCvThreeMeanRankAll$, median $\ICCvThreeMedianRankAll$), "
            r"beating all $15$ baselines ($p_{\text{holm}} \le 0.021$). On Large-Scale Stress Tier benchmarks, RABC "
            r"completes CIFAR-10 ($60\text{k}$) in $\CifarVThreeTime\text{ s}$ ($\text{ARI}=\CifarVThreeARI$), "
            r"Covertype ($581\text{k}$) in $\CovertypeVThreeTime\text{ s}$, and UNSW-NB15 ($2.28\text{M}$) in "
            r"$\UnswVThreeTime\text{ s}$."
        ),
        "pitch": (
            "This manuscript fits IEEE Access' emphasis on technically sound, reproducible, and empirically thorough "
            "engineering contributions across large-scale machine learning, data mining, and benchmark validation."
        ),
    },
    {
        "dir": "06_Neural_Computing_and_Applications",
        "journal": "Neural Computing and Applications",
        "publisher": "Springer Nature",
        "editor": "Editor-in-Chief, Neural Computing and Applications",
        "short_title": "RABC for High-Dimensional Clustering",
        "title": "Regime-Adaptive Bipartite Consensus and Native-Space Validity Auditing for High-Dimensional Unsupervised Learning",
        "keywords": "Neural computing, Unsupervised learning, High-dimensional clustering, Bipartite consensus, Internal cluster validity, Deep embedded clustering",
        "abstract": (
            r"Unsupervised representation and clustering methods face severe reliability challenges in high-dimensional "
            r"regimes ($D \gg N$), where distance concentration, rank-1 confounders, and degenerate collapse obscure "
            r"cluster structure. First, across six high-dimensional biomedical cohorts ($D/N > 20$; $96$ method--cohort "
            r"cells over $M=16$ algorithms including Deep Embedded Clustering and $30 \times 80\%$ stratified subsamples), "
            r"we audit resampling stability alongside column-permuted null controls, Rule~($\text{i}'$) balance screens, "
            r"and algorithm-matched native-space internal indices (SNN-Modularity, Normalized Cut, Conductance, "
            r"Active-Subspace Silhouette, Latent Autoencoder Silhouette, and Inertia Ratio). Real stability (median "
            r"$0.481$) exceeds permuted nulls (median $0.018$) yet correlates weakly with external ARI ($\rho = 0.20$, "
            r"$p = 0.058$), while ambient Euclidean Silhouette correlates negatively with ARI ($\rho = -0.32$) and "
            r"$\BiomedSixTotalDegenerate/96$ baseline cells suffer near-singleton collapse. Second, we propose "
            r"\textbf{RABC} (\emph{Regime-Adaptive Bipartite Consensus}), a strictly unsupervised ($X, K$ only), "
            r"$O(NL)$-memory framework integrating Marchenko--Pastur SVD denoising, occupancy-adjusted winsorized "
            r"bimodality gating, multi-geometry Shared-Nearest-Neighbor and bipartite Transfer-Cut views, rank-1 "
            r"confounder regularization, and inductive out-of-sample projection. Across $\PrimaryCohortCount$ deduplicated "
            r"multi-domain cohorts ($3$ seeds/cell; $M=16$ methods), Friedman testing rejects parity "
            r"($\chi^2 = \FriedmanChiSqAll$, $p = \FriedmanPAll$; Nemenyi $\text{CD}_{0.05} = \NemenyiCDAll$), and "
            r"\textbf{RABC} ranks \#1 overall (mean rank $\ICCvThreeMeanRankAll$, median $\ICCvThreeMedianRankAll$, "
            r"Top-1 on $\ICCvThreeTopOneCount/\PrimaryCohortCount$ cohorts), outperforming all $15$ baselines including "
            r"DEC ($6.98$, $p_{\text{holm}} = 0.0015$), while scaling to CIFAR-10 ($\CifarVThreeTime\text{ s}$, "
            r"$\text{ARI}=\CifarVThreeARI$) and UNSW-NB15 ($2.28\text{M}$ records in $\UnswVThreeTime\text{ s}$)."
        ),
        "pitch": (
            "This manuscript fits Neural Computing and Applications' scope in computational intelligence, "
            "unsupervised representation learning, benchmarking against deep clustering (DEC), and scalable "
            "real-world pattern analysis across biomedical, image, acoustic, and tabular domains."
        ),
    },
]


def compile_tex(work_dir: Path, tex_name: str, use_bibtex: bool = True, texinputs: str | None = None) -> None:
    import os
    env = os.environ.copy()
    if texinputs:
        env["TEXINPUTS"] = texinputs
    stem = tex_name.replace(".tex", "")
    subprocess.run([PDFLATEX, "-interaction=nonstopmode", tex_name], cwd=work_dir, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if use_bibtex:
        subprocess.run([BIBTEX, stem], cwd=work_dir, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        subprocess.run([PDFLATEX, "-interaction=nonstopmode", tex_name], cwd=work_dir, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    subprocess.run([PDFLATEX, "-interaction=nonstopmode", tex_name], cwd=work_dir, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default=None, help="Build only matching venue dir")
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    main_tex_base = (SRC_PKG / "03_MANUSCRIPT" / "LaTeX_Source" / "main.tex").read_text(encoding="utf-8")
    supp_tex_base = (SRC_PKG / "04_SUPPLEMENTARY" / "LaTeX_Source" / "supplementary.tex").read_text(encoding="utf-8")
    title_tex_base = (SRC_PKG / "02_TITLE_PAGE" / "title_page.tex").read_text(encoding="utf-8")

    old_title = "Regime-Adaptive Bipartite Consensus and Diagnostic Validation for High-Dimensional Clustering"
    old_short = "RABC and Diagnostic Validation"

    for v in VENUES:
        if args.only and v["dir"] != args.only:
            continue
        vdir = OUT_ROOT / v["dir"]
        if vdir.exists():
            shutil.rmtree(vdir)
        vdir.mkdir(parents=True, exist_ok=True)

        # Copy shared asset directories cleanly
        for sub in ["03_MANUSCRIPT", "04_SUPPLEMENTARY", "05_FIGURES_HIGH_RES", "06_DECLARATIONS", "07_HIGHLIGHTS", "09_REPRODUCTION_CODE"]:
            shutil.copytree(SRC_PKG / sub, vdir / sub)
        (vdir / "01_COVER_LETTER").mkdir(parents=True, exist_ok=True)
        (vdir / "02_TITLE_PAGE").mkdir(parents=True, exist_ok=True)

        # 1. Cover Letter (fresh submission, no DMKD/Zimek references)
        cl_md = f"""# Cover Letter — {v['journal']} ({v['publisher']})

**Date:** December 11, 2026  
**To:**  
{v['editor']}  
*{v['journal']}*, {v['publisher']}  

**Subject:** New Manuscript Submission: *"{v['title']}"*

Dear Editors-in-Chief,

We are pleased to submit our original research manuscript entitled **"{v['title']}"** for consideration for publication in *{v['journal']}*.

{v['pitch']}

### Key Contributions
1. **Joint Diagnostic Audit of High-Dimensional Cluster Stability:** Across six high-dimensional biomedical cohorts ($D/N > 20$; $96$ method--cohort cells over $M=16$ algorithms and $30 \\times 80\\%$ stratified subsamples), we pair subsample stability with column-permuted null controls, Rule~($\\text{{i}}'$) partition-degeneracy screening, and algorithm-matched native-space internal validation indices (SNN-Modularity, Normalized Cut, Conductance, Active-Subspace Silhouette, Latent Silhouette, and Inertia Ratio). We show that ambient Silhouette correlates negatively with external ARI ($\\rho = -0.32$), while resampling stability ($0.481$ vs. null $0.018$) correlates only weakly with ground-truth ARI ($\\rho = 0.20$).
2. **RABC (*Regime-Adaptive Bipartite Consensus*):** A strictly unsupervised ($X, K$ only), $O(NL)$-memory algorithm integrating Marchenko--Pastur SVD denoising, occupancy-adjusted winsorized Sarle bimodality gating, a multi-geometry Shared-Nearest-Neighbor and bipartite Transfer-Cut bank, view-native internal selection with an unsupervised rank-1 confounder guard, and inductive out-of-sample projection.
3. **Rank-#1 Multi-Domain Performance & Million-Scale Efficiency:** Across $45$ deduplicated Primary Tier cohorts ($3$ seeds/cell; $M=16$ methods), Friedman testing rejects parity ($\\chi^2 = 81.86$, $p = 3.18 \\times 10^{{-11}}$), and **RABC** ranks **#1** (mean rank $4.74$, median $3.0$, Top-1 on $14/45$ cohorts), beating all $15$ baselines under Holm-corrected Wilcoxon tests ($p_{{\\text{{holm}}}} \\le 0.021$), while scaling to $2.28\\text{{M}}$ samples (`UNSW-NB15` in $60.75\\text{{ s}}$).

We confirm that this manuscript is original, has not been published previously, and is not under consideration for publication elsewhere. All code and reproduction pipelines are openly available under the MIT License.

Sincerely,

**Akash Kundu** (Corresponding Author) — `akashkundu1152@gmail.com`  
**Kalyan Kumar Das** — `kalyan.biltu@gmail.com`  
**Prof. Anirban Mukhopadhyay** — `anirban@klyuniv.ac.in`
"""
        (vdir / "01_COVER_LETTER" / "Cover_Letter.md").write_text(cl_md, encoding="utf-8")
        (vdir / "01_COVER_LETTER" / "Cover_Letter.txt").write_text(cl_md.replace("**", "").replace("*", ""), encoding="utf-8")

        # 2. Update main.tex, supplementary.tex, title_page.tex
        m_tex = main_tex_base.replace(old_title, v["title"]).replace(old_short, v["short_title"])
        # Replace abstract block in main.tex
        abs_start = m_tex.index(r"\abstract{")
        abs_end = m_tex.index(r"\keywords{", abs_start)
        m_tex = m_tex[:abs_start] + "\\abstract{" + v["abstract"] + "}\n\n\\keywords{" + v["keywords"] + "}\n\n" + m_tex[abs_end + len(m_tex[abs_end:].splitlines()[0]) + 2:]
        m_path = vdir / "03_MANUSCRIPT" / "LaTeX_Source" / "main.tex"
        m_path.write_text(m_tex, encoding="utf-8")

        s_tex = supp_tex_base.replace(old_title, v["title"]).replace(old_short, v["short_title"])
        s_path = vdir / "04_SUPPLEMENTARY" / "LaTeX_Source" / "supplementary.tex"
        s_path.write_text(s_tex, encoding="utf-8")

        t_tex = title_tex_base.replace(old_title, v["title"]).replace(old_short, v["short_title"])
        t_abs_start = t_tex.index(r"\abstract{")
        t_abs_end = t_tex.index(r"\keywords{", t_abs_start)
        t_tex = t_tex[:t_abs_start] + "\\abstract{" + v["abstract"] + "}\n\n\\keywords{" + v["keywords"] + "}\n\n" + t_tex[t_abs_end + len(t_tex[t_abs_end:].splitlines()[0]) + 2:]
        # title_page.tex uses numeric abstract values directly so it compiles standalone
        for k, val in [
            (r"\PrimaryCohortCount", "45"), (r"\FriedmanChiSqAll", "81.86"),
            (r"\FriedmanPAll", r"3.18 \times 10^{-11}"), (r"\NemenyiCDAll", "3.439"),
            (r"\ICCvThreeMeanRankAll", "4.74"), (r"\ICCvThreeMedianRankAll", "3.0"),
            (r"\ICCvThreeTopOneCount", "14"), (r"\BiomedSixTotalDegenerate", "9"),
            (r"\CifarVThreeTime", "4.60"), (r"\CifarVThreeARI", "0.839"),
            (r"\CovertypeVThreeTime", "23.40"), (r"\UnswVThreeTime", "60.75"),
        ]:
            t_tex = t_tex.replace(k, val)
        t_path = vdir / "02_TITLE_PAGE" / "title_page.tex"
        t_path.write_text(t_tex, encoding="utf-8")

        # 3. Package README.md
        (vdir / "README.md").write_text(
            f"# {v['journal']} Submission Package\n\n"
            f"**Manuscript Title:** *{v['title']}*\n"
            f"**Target Journal:** {v['journal']} ({v['publisher']})\n"
            f"**Authors:** Akash Kundu, Kalyan Kumar Das, Anirban Mukhopadhyay\n\n"
            f"> **Important:** Prepared as a sequential submission package. Submit to **only one** journal at a time.\n",
            encoding="utf-8",
        )

        # 4. Compile PDFs
        compile_tex(m_path.parent, "main.tex", use_bibtex=True)
        shutil.copy2(m_path.parent / "main.pdf", vdir / "03_MANUSCRIPT" / "main_manuscript.pdf")

        compile_tex(s_path.parent, "supplementary.tex", use_bibtex=True)
        shutil.copy2(s_path.parent / "supplementary.pdf", vdir / "04_SUPPLEMENTARY" / "supplementary_material.pdf")

        compile_tex(t_path.parent, "title_page.tex", use_bibtex=False, texinputs=f"{m_path.parent};;")

        print(f"Built & compiled: {v['dir']}")


if __name__ == "__main__":
    main()
