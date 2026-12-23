#!/usr/bin/env python3
"""Build carbapenemase_manuscript.{docx,pdf} and supplementary_material.{docx,pdf}.

Run from the folder holding carbapenemase_manuscript.md, figures/ and tables/.
Requires pandoc and LibreOffice (soffice).
"""
import re, subprocess, zipfile, shutil
from pathlib import Path
import pandas as pd

W = Path(__file__).resolve().parent
FIG, TAB = W / "figures", W / "tables"

CAPS = {
 "fig1_label_agreement.png":
   "Agreement between the family-membership rule and curated function over the 2,204 "
   "sequences carrying BLDB's functional annotation. The rule agrees for 1,581 (71.7%), "
   "misses 604 curated carbapenemases and calls 19 sequences positive that BLDB annotates "
   "as ESBL, sixteen of them KPC variants.",
 "fig2_representations_by_regime.png":
   "Average precision on the 2,204 curated sequences by representation, under three ways of assigning sequences to folds. Random forest, five-fold cross-validation. Left: stratified random folds, pooled out-of-fold, with sequence-level (thick) and cluster-level (thin) 95% bootstrap intervals over 2,000 resamples. Centre: whole families held out. Right: whole 70%-identity clusters held out, a direct homology control. Centre and right show the mean plus or minus one standard deviation across the five folds. The three baselines using no pretrained model are drawn in grey and blue with distinct markers. The ordering of the representations differs between all three panels, and §3.4 reports that after adjusting for the twenty-eight pairwise comparisons, none of that ordering is statistically resolved under either cluster-held-out partition. Below the dashed rule, in italics, is the alignment-search comparator of §2.4 — BLASTP and DIAMOND run on the identical folds and labels — which shows the fold mean plus or minus one standard deviation in every panel, including the left one, since no bootstrap interval was computed for it. It matches or exceeds every representation under both grouped regimes, with fold standard deviations four to ten times smaller.",
 "fig3_within_family.png":
   "ROC-AUC within each of the four mixed families, all six representations, from "
   "cross-validation in which held-out members were removed from training. Random forest. "
   "Error bars are 95% sequence-level bootstrap intervals; the dashed line marks chance.",
 "fig4_oxa_cluster_check.png":
   "OXA under random folds versus whole 90%-identity clusters held out. Random forest. "
   "Holding out clusters removes near-duplicates from training: ROC-AUC falls by at most "
   "0.021 and rises slightly for ESM-2 650M, while accuracy (right) clears the "
   "majority-class baseline by at most 2.2 percentage points and falls below it for "
   "CARP-640M.",
}

FIGPAT = re.compile(r"\*\*\[Figure (\d) near here\]\*\*\s*[—-]\s*`figures/([a-z0-9_]+\.png)`")


def md_table(df, cols=None, fmt=None):
    d = df if cols is None else df[cols]
    head = list(d.columns)
    # headers need the same pipe escaping as cells: "Mean |SHAP|" was splitting
    # the header row into six fields against four separator columns, which
    # dropped the last column's heading entirely.
    out = ["| " + " | ".join(str(h).replace("|", r"\|") for h in head) + " |",
           "| " + " | ".join("---" for _ in head) + " |"]
    for _, r in d.iterrows():
        cells = []
        for h in head:
            v = r[h]
            if fmt and h in fmt:
                v = fmt[h](v)
            s = "" if pd.isna(v) else str(v)
            cells.append(s.replace("|", r"\|"))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def build_supplement():
    s3 = pd.read_csv(TAB / "tableS3_canonical_benchmark.csv")
    s4 = pd.read_csv(TAB / "tableS4_per_family_detail.csv")
    s1 = pd.read_csv(TAB / "tableS1_family_list.csv")
    s5 = pd.read_csv(TAB / "tableS5_disputed_labels.csv")
    s6 = pd.read_csv(TAB / "tableS6_shap_top50.csv")
    s2n = len(pd.read_csv(TAB / "tableS2_label_provenance.csv"))

    RG = {"random_cv": "Random", "family_heldout": "Family held out",
          "curated_cluster_heldout": "Cluster held out",
          "mmseqs_cluster_heldout": "MMseqs2 clust.",
          "within_mixed": "Mixed", "oxa_cluster_heldout": "OXA clust."}
    # Some result tables carry the raw representation keys and others the
    # display names, so both spellings map to the same label here.
    RP = {"none_3mer": "3-mer TF-IDF", "3-mer TF-IDF": "3-mer TF-IDF",
          "freq_3mer": "3-mer freq.", "3-mer frequency": "3-mer freq.",
          "aa20": "20-D comp.", "20-D amino-acid composition": "20-D comp.",
          "carp": "CARP", "CARP-640M": "CARP",
          "esm1b": "ESM-1b", "ESM-1b": "ESM-1b",
          "esm2_3b": "ESM-2 3B", "ESM-2 3B": "ESM-2 3B",
          "t5xlu50": "ProtT5", "ProtT5-XL": "ProtT5", "ProtT5-XL-U50": "ProtT5",
          "esm2_650m": "ESM-2 650M", "ESM-2 650M": "ESM-2 650M"}
    MD = {"randomforest": "RF", "random forest": "RF",
          "logreg": "LR", "logistic regression": "LR"}

    def relabel(s, mapping, what):
        """Map values to display labels, failing loudly instead of writing
        blank cells. An unmapped value previously became NaN and rendered as
        an empty cell, which silently stripped the row labels from Table S3."""
        out = s.map(mapping)
        missing = sorted(set(s[out.isna()].astype(str)))
        assert not missing, f"unmapped {what} in supplement table: {missing}"
        return out

    a = s3.copy()
    a["Regime"] = relabel(a.regime, RG, "regime")
    a["Repr."] = relabel(a.representation, RP, "representation")
    a["Mdl"] = relabel(a.model, MD, "model")
    a["AP"] = a.ap.map("{:.3f}".format)
    a["AP CI, seq"] = [f"{lo:.3f}–{hi:.3f}" for lo, hi in zip(a.ap_lo, a.ap_hi)]
    a["AP CI, cluster"] = [("—" if pd.isna(lo) else f"{lo:.3f}–{hi:.3f}")
                           for lo, hi in zip(a.ap_lo_cluster, a.ap_hi_cluster)]
    a["Bal. acc."] = a.bacc_fold_mean.map(lambda v: "—" if pd.isna(v) else f"{v:.3f}")
    t3 = md_table(a, ["Regime", "Repr.", "Mdl", "AP", "AP CI, seq", "AP CI, cluster", "Bal. acc."])

    b = s4[s4.model.isin(["randomforest", "random forest"])].copy()
    b["Regime"] = relabel(b.regime, RG, "regime")
    b["Repr."] = relabel(b.representation, RP, "representation")
    b = b.rename(columns={"family": "Fam.", "prevalence": "Prev.",
                          "majority_acc": "Maj.", "accuracy": "Acc."})
    b["Prev."] = b["Prev."].map("{:.3f}".format)
    b["Maj."] = b["Maj."].map("{:.3f}".format)
    b["Acc."] = b["Acc."].map("{:.3f}".format)
    b["ROC"] = b.roc.map("{:.3f}".format)
    b["ROC 95% CI"] = [f"{lo:.3f}–{hi:.3f}" for lo, hi in zip(b.roc_lo, b.roc_hi)]
    t4 = md_table(b, ["Regime", "Repr.", "Fam.", "n", "Prev.", "Maj.", "Acc.", "ROC", "ROC 95% CI"])

    c = s6.rename(columns={"rank": "Rank", "dimension": "Dim.",
                           "mean_abs_shap": "Mean |SHAP|",
                           "mean_signed_shap": "Mean signed SHAP"})
    c["Mean |SHAP|"] = c["Mean |SHAP|"].map("{:.6f}".format)
    c["Mean signed SHAP"] = c["Mean signed SHAP"].map("{:+.6f}".format)
    t6 = md_table(c)

    s2_cur = pd.read_csv(TAB / "tableS2_label_provenance.csv")
    cur_p = int((s2_cur["Curated label"] == 1).sum()); cur_n = int((s2_cur["Curated label"] == 0).sum())
    fr_p = int((s2_cur["Family-rule label"] == 1).sum()); fr_n = int((s2_cur["Family-rule label"] == 0).sum())
    bj_p = int((s2_cur["Bush-Jacoby label"] == 1).sum()); bj_n = int((s2_cur["Bush-Jacoby label"] == 0).sum())
    bj_na = int(s2_cur["Bush-Jacoby label"].isna().sum())

    md = f"""# Supplementary Material

## Family membership, not function: what carbapenemase prediction from protein language model embeddings measures

Chukwukaidibia Onyekwere · Independent Researcher, Lagos, Nigeria · ORCID 0009-0004-4364-9405

Figures are 300 dpi PNG and vector PDF in `figures/`; tables are UTF-8 CSV in `tables/`. Both are in the code repository, archived at doi:10.5281/zenodo.25110160. Tables S3 and S4 are shown here with the columns needed to read the result; the CSV files carry the rest, including ROC-AUC, fold-level statistics and cluster-level intervals for Table S4. Table S2 has {s2n:,} rows and is supplied as a data file rather than typeset here.

Abbreviations: RF, random forest; LR, logistic regression; AP, average precision; CI, 95% bootstrap interval; Prev., prevalence; Maj., majority-class accuracy; Acc., accuracy; Cluster held out, whole 70%-identity clusters held out; Mixed, within mixed families; OXA clust., OXA 90%-identity clusters held out.

## Supplementary figures

![](figures/figS1_length_distribution.png)

**Figure S1.** Sequence length distribution by curated class, over the 2,204 sequences carrying BLDB's functional annotation. Length does not separate the classes and is not used as a feature.

![](figures/figS2_cluster_sizes.png)

**Figure S2.** Cluster size distribution. Left: all 29,445 sequences clustered at 70% identity into 3,045 clusters, of which 1,528 are singletons and the largest holds 2,282 sequences. Right: within-family clusters at 90% identity for the four mixed families. KPC, SHV and GES each form a single cluster; OXA divides into 39.

![](figures/figS3_shap_concentration.png)

**Figure S3.** Cumulative share of total mean absolute SHAP importance across the 1,280 ESM-2 650M dimensions, ranked. The top five dimensions account for 10.3% of summed importance, the top twenty for 30.6% and the top hundred for 60.7%; 55 dimensions are needed to reach half and 516 to reach 90%. There is no compact functional subspace.

![](figures/figS4_partition_sensitivity.png)

**Figure S4.** Pooled out-of-fold ROC-AUC (a) and balanced accuracy (b) for the OXA cluster-held-out regime across 20 random assignments of whole 90%-identity clusters to five folds. The model, the sequences and the clustering are held fixed; only the partition varies. Each point is one partition; the bold tick is the median. ROC-AUC spans 0.955–0.987 for 3-mer composition and 0.975–0.990 for ESM-2 650M, while balanced accuracy spans 0.536–0.743 and 0.498–0.627. The dashed line in (b) marks chance.

## Supplementary tables

**Table S1.** Carbapenemase families and variants used for the family-membership rule, with the basis for each inclusion. File: `tables/tableS1_family_list.csv`.

{md_table(s1)}

**Table S2.** Per-sequence label provenance for all {s2n:,} curated sequences: protein name, family, Ambler class, the BLDB functional annotation exactly as the source dataset gives it, that annotation after the trailing link text is stripped, and the three labels derived from it. {s2n:,} rows; not reproduced here. Supplied with this preprint as `tableS2_label_provenance.xlsx` and `tableS2_label_provenance.csv`, and in the code repository as `tables/tableS2_label_provenance.csv`. The two annotation columns differ for 21 sequences, which are the entries recovered as described in §2.2; they include IMP-1, KPC-2, NDM-1, OXA-48 and VIM-2. Curated label: {cur_p:,} positive, {cur_n:,} negative. Family-rule label: {fr_p} positive, {fr_n:,} negative. Bush-Jacoby label: {bj_p} positive, {bj_n} negative, {bj_na:,} with no group assigned.

**Table S3.** Canonical benchmark: eight representations, two classifiers, five regimes. Random forest 500 trees, logistic regression `max_iter=5000`, five-fold cross-validation, 2,000 bootstrap resamples, seed 42. Values are given to three decimals here; four-decimal values, ROC-AUC, accuracy and fold-level statistics are in `tables/tableS3_canonical_benchmark.csv`.

{t3}

**Table S4.** Per-family detail for the within-family and OXA cluster-held-out regimes, random forest. Four-decimal values, cluster-level intervals and balanced accuracy are in `tables/tableS4_per_family_detail.csv`.

{t4}

**Table S5.** The {len(s5)} sequences on which BLDB's functional annotation and Bush-Jacoby group disagree. File: `tables/tableS5_disputed_labels.csv`.

{md_table(s5)}

**Table S6.** SHAP ranking, top 50 of 1,280 ESM-2 650M dimensions. Random forest, 200 trees, stratified 80/20 split, explained on 441 held-out sequences. File: `tables/tableS6_shap_top50.csv`.

{t6}

**Table S7.** OXA operating characteristics across probability thresholds 0.1 to 0.9, for all eight representations under the cluster-held-out regime (§3.6). Random forest; 664 carbapenemases and 35 non-carbapenemases. Columns: sensitivity, specificity, positive and negative predictive value, and the count of the 35 non-carbapenemases correctly classified. The 0.5 row for each representation is the prespecified threshold used throughout the paper (§2.5); the others are given to show where the separating signal sits, not as recommended operating points, since they were read off the evaluation data. File: `tables/tableS7_oxa_threshold_sweep.csv`.

**Table S8.** Calibration of the curated-set random forests under family-held-out and cluster-held-out evaluation: Brier score, expected calibration error over ten equal-width bins, and mean predicted probability against the curated prevalence of 0.522. File: `tables/tableS8_calibration.csv`.

**Table S9.** Cluster counts and redundancy at five sequence-identity thresholds. MMseqs2 `easy-cluster` at 50%, 60%, 70%, 80% and 90% identity with 80% bidirectional coverage, with the TF-IDF proxy at 70% given for comparison. "Pct test sharing cluster" is the share of the stratified random test partition having at least one training sequence in the same cluster. File: `tables/tableS9_clustering_thresholds.csv`.

**Table S10.** Paired cluster-level bootstrap on differences between representations. For each of the 28 representation pairs, in each regime and for each of average precision and ROC-AUC: the observed difference (`diff`) and its 95% interval (`ci_lo`, `ci_hi`), computed by resampling whole identity clusters and scoring every representation on the same resample, so each comparison is paired on identical held-out sequences. 2,000 resamples, seed 42. `p_raw` is the two-sided bootstrap p-value; `p_holm` and `p_bh` are that value after Holm and Benjamini-Hochberg adjustment across the 28 comparisons within each regime and metric, and `sig_raw`, `sig_holm` and `sig_bh` mark which fall below 0.05. 168 rows: 28 pairs by three regimes by two metrics. File: `tables/tableS10_paired_bootstrap.csv`.

**Table S11.** The curated-set cluster-held-out benchmark repeated on MMseqs2 clusters (§3.3, §3.4). Eight representations, two classifiers, five-fold `StratifiedGroupKFold` grouped on MMseqs2 70%-identity cluster, 500-tree random forest, 2,000-resample bootstrap, seed 42 — identical in every respect to the proxy-clustered run of Table S3 except for the cluster assignment, so the two isolate the effect of the clustering method. Produced by `scripts/mmseqs_cluster_cv.py`, which differs from `scripts/curated_cluster_cv.py` only in which cluster vector it reads. File: `tables/tableS11_mmseqs_benchmark.csv`.

**Table S12.** Ambler class B membership evaluated directly as a predictor of the family-derived carbapenemase labels over all 29,445 sequences (§3.8): confusion matrix, precision, recall, specificity, balanced accuracy, average precision and ROC-AUC. `tableS12b` cross-tabulates label against Ambler class; `tableS12c` lists the 393 non-class-B positives by family. Files: `tables/tableS12_classB_baseline.csv`, `tables/tableS12b_class_label_crosstab.csv`, `tables/tableS12c_nonB_positives_by_family.csv`.

**Table S13.** Alignment-search comparator (§2.4): BLASTP 2.17.0+ and DIAMOND 2.2.9 run on the identical folds, with pooled and fold-level average precision, ROC-AUC, sensitivity, specificity, balanced accuracy and the count of queries returning no hit. `tableS13b` gives the same comparator within the mixed families and under the OXA cluster-held-out partition. Files: `tables/tableS13_alignment_baseline.csv`, `tables/tableS13b_alignment_within_family.csv`.

**Table S14.** Pooled out-of-fold average precision and ROC-AUC for every representation in every regime, reported alongside the fold means of Table 3 so the two summaries can be compared directly. File: `tables/tableS14_pooled_oof.csv`.

**Table S15.** Selection of the 2,204-sequence curated set from the 29,445-sequence release, with counts at each exclusion step, and the coverage of the curated set by Ambler class against the release (§2.2). Files: `tables/tableS15_selection_flow.csv`, `tables/tableS15b_curated_vs_excluded.csv`.

**Table S16.** The OXA 90%-identity clustering of §3.6 compared between the TF-IDF proxy and MMseqs2 (`--min-seq-id 0.9 -c 0.8 --cov-mode 0 --cluster-mode 0`): cluster counts, largest cluster, singletons, label-mixed clusters, clusters containing a non-carbapenemase, and how many of the 35 non-carbapenemases fall in the three largest such clusters, one row per partition. The adjusted Rand index between the two partitions is 0.995; it describes the pair rather than either partition, so it is given here rather than as a table row. File: `tables/tableS16_oxa_clustering_validation.csv`.

**Table S17.** Recovery of the non-class-B positives by the four full-dataset configurations of Table 8, for each of the three splitting regimes: the number of held-out positives inside and outside Ambler class B and how many of each the classifier calls positive, with recall for both. Refitted with the configuration of Table 8 and reproducing its average precision exactly for all twelve rows, so the per-sequence predictions behind these counts are those of the reported models. Of the 393 non-class-B positives, 43 are held out under random splitting, five under family hold-out and none under cluster hold-out, which is what limits the precision of this estimate (§3.8). A per-family breakdown of the same predictions is in `tables/tableS17b_nonB_recovery_by_family.csv`. Files: `tables/tableS17_nonB_recovery.csv`, `tables/tableS17b_nonB_recovery_by_family.csv`.
"""
    (W / "supplementary_material.md").write_text(md)
    return W / "supplementary_material.md"


def build_manuscript_md():
    t = (W / "carbapenemase_manuscript.md").read_text()
    md, k = FIGPAT.subn(
        lambda m: f"![](figures/{m.group(2)})\n\n**Figure {m.group(1)}.** {CAPS[m.group(2)]}", t)
    assert k == 4, f"expected 4 figure placeholders, replaced {k}"
    p = W / "_manuscript_build.md"; p.write_text(md)
    return p


def to_docx_pdf(src_md, stem):
    docx = W / f"{stem}.docx"
    subprocess.run(["pandoc", str(src_md), "-o", str(docx),
                    "--resource-path", str(W)], check=True, cwd=W)
    # Word has refused docx files carrying ZIP folder entries
    subprocess.run(["zip", "-d", str(docx), "*/"], cwd=W,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf",
                    "--outdir", str(W), str(docx)], check=True, cwd=W,
                   stdout=subprocess.DEVNULL)
    print(f"  {stem}.docx / .pdf")



ABSTRACT_ASCII = {
    "\u03b2": "beta", "\u2014": " - ", "\u2013": "-", "\u00b1": "+/-",
    "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
    "\u00d7": "x", "\u2264": "<=", "\u2265": ">=", "\u03c1": "rho",
}


def build_abstract_files():
    """Write the bioRxiv submission abstract straight from the manuscript,
    so the two can never drift apart. Also writes an ASCII-only variant,
    because the bioRxiv abstract field rejects en dashes and plus-minus."""
    t = (W / "carbapenemase_manuscript.md").read_text()
    body = t.partition("## Abstract")[2].partition("## 1. Introduction")[0]
    paras = []
    for para in body.strip().split("\n\n"):
        s = para.strip()
        if not s:
            continue
        s = re.sub(r"\\\[[\d,\s\u2013-]+\\\]", "", s)   # drop citation markers
        s = s.replace("**", "")
        s = re.sub(r"\s+([.,;:])", r"\1", s)
        s = re.sub(r"\s{2,}", " ", s)
        paras.append(s.strip())
    text = "\n\n".join(paras) + "\n"
    (W / "abstract_for_biorxiv.txt").write_text(text, encoding="utf-8")
    ascii_text = text
    for a, b in ABSTRACT_ASCII.items():
        ascii_text = ascii_text.replace(a, b)
    ascii_text = re.sub(r"\s{2,}", " ", ascii_text.replace("\n\n", "\x00")).replace("\x00", "\n\n")
    (W / "abstract_for_biorxiv_ascii.txt").write_text(ascii_text, encoding="ascii")
    bad = sorted({c for c in ascii_text if ord(c) > 127})
    print(f"  abstract_for_biorxiv.txt ({len(text.split())} words) / _ascii.txt"
          f"{'  NON-ASCII LEFT: ' + repr(bad) if bad else ''}")

if __name__ == "__main__":
    print("building supplement")
    s = build_supplement()
    to_docx_pdf(s, "supplementary_material")
    print("building manuscript")
    m = build_manuscript_md()
    to_docx_pdf(m, "carbapenemase_manuscript")
    m.unlink()
    print("building bioRxiv abstract")
    build_abstract_files()
    print("done")
