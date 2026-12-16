"""Every number the manuscript states, pulled from its source file by name.

Nothing here is typed from reading a table. Each entry names the file, the
selection and the column, so a claim can be traced to the value that produced
it and re-derived if the inputs change.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TAB = HERE / "tables"
V1 = Path("/mnt/user-data/uploads/betalactamase_ml")

L = {}          # claim -> value
SRC = {}        # claim -> how it was obtained


def put(key, value, source):
    if isinstance(value, (np.integer,)):
        value = int(value)
    elif isinstance(value, (np.floating,)):
        value = float(value)
    L[key] = value
    SRC[key] = source


# ----------------------------------------------------------------- label stats
s = json.loads((HERE / "stats_labels.json").read_text())
for k in ("n_total", "n_curated", "n_pos", "n_neg", "prevalence", "n_families",
          "rule_positives_all", "rule_agree_curated", "rule_agree_pct",
          "rule_misses", "rule_false_positives", "bj_labelled"):
    put(k, s[k], f"stats_labels.json['{k}']")

lab = pd.read_parquet(HERE / "labels.parquet")
cur = lab[lab.label_func.notna()]
fp = cur[(cur.label_func == 0) & (cur.label_v2 == 1)]
put("fp_families", fp.fam2.value_counts().to_dict(), "labels.parquet: curated neg & rule pos, by fam2")
put("fp_names", sorted(fp.protein_name.astype(str)), "labels.parquet: same rows, protein_name")

cls = cur[cur.label_func == 1].bla_class.value_counts().to_dict()
put("curated_pos_by_class", cls, "labels.parquet: label_func==1, bla_class counts")
nb = sum(v for k, v in cls.items() if str(k).startswith("class_b"))
put("curated_pos_classB", nb, "derived: class_b* of curated_pos_by_class")
put("curated_pos_classB_pct", round(100 * nb / int(s["n_pos"]), 1), "derived")

rule_pos_cls = lab[lab.label_v2 == 1].bla_class.value_counts().to_dict()
put("rule_pos_by_class", rule_pos_cls, "labels.parquet: label_v2==1, bla_class counts")
rb = sum(v for k, v in rule_pos_cls.items() if str(k).startswith("class_b"))
put("rule_pos_classB", rb, "derived")
put("rule_pos_classB_pct", round(100 * rb / int(s["rule_positives_all"]), 1), "derived")

# excluded-annotation accounting (the 29 / 21 / 8 arithmetic)
sl = pd.read_parquet(V1 / "data" / "slim_for_analysis.parquet", columns=["functional_info"])
fi = sl.functional_info
put("n_annotated", int(fi.notna().sum()), "slim_for_analysis.parquet: functional_info notna")
put("n_unknown", int(fi.astype(str).str.strip().str.lower().eq("unknown").sum()),
    "slim: functional_info == 'unknown'")
put("n_unannotated", int(fi.isna().sum()), "slim: functional_info isna")
put("n_excluded_unparseable",
    int(L["n_annotated"] - L["n_unknown"] - L["n_curated"]), "derived")

# --------------------------------------------------------------- cluster stats
w = json.loads((HERE / "stats_wf_clusters.json").read_text())
for d in w["families"]:
    f = d["family"]
    for k in ("n", "clusters", "largest_cluster", "singletons",
              "clusters_containing_both_classes"):
        if k in d:
            put(f"wf_{f}_{k}", d[k], f"stats_wf_clusters.json families[{f}]['{k}']")
put("wf_threshold", w["calibration"]["threshold"], "stats_wf_clusters.json calibration.threshold")

g2 = json.loads((HERE / "stage2_stats.json").read_text())
for k in ("n_clusters", "reduction_fold", "largest_cluster", "singletons",
          "leakage_random_split_pct"):
    put(f"full_{k}", g2[k], f"stage2_stats.json['{k}']")
for sp in ("split_random", "split_cluster", "split_family"):
    for part in ("train", "val", "test"):
        put(f"{sp}_{part}_n", g2["composition"][sp][part]["n"],
            f"stage2_stats.json composition.{sp}.{part}.n")

# ----------------------------------------------------------------- concordance
c = json.loads((HERE / "concordance_stats.json").read_text())
for k in ("overlap", "discordant", "agreement_pct", "concordant_n"):
    put(f"bj_{k}", c[k], f"concordance_stats.json['{k}']")
put("bj_concordant_pairs", c["overlap"] - c["discordant"], "derived: overlap - discordant")
put("bj_discordant_families", c["discordant_families"],
    "concordance_stats.json['discordant_families']")

# ------------------------------------------------------------------------ SHAP
sh = json.loads((HERE / "shap_curated_stats.json").read_text())
for k in ("n_explained", "max_mean_abs_shap", "top5_share_pct", "top20_share_pct",
          "top100_share_pct", "n_dims_for_50pct", "n_dims_for_90pct", "top5_dims"):
    put(f"shap_{k}", sh[k], f"shap_curated_stats.json['{k}']")

# ------------------------------------------------- canonical benchmark (Tab S3)
can = pd.read_csv(TAB / "tableS3_canonical_benchmark.csv")
rf = can[can.model == "randomforest"]
for regime in ("random_cv", "family_heldout", "within_mixed", "oxa_cluster_heldout"):
    d = rf[rf.regime == regime]
    for col in ("ap", "roc", "bacc_fold_mean"):
        put(f"{regime}_rf_{col}_min", float(d[col].min()),
            f"tableS3 regime=={regime} & model==randomforest, column '{col}', min")
        put(f"{regime}_rf_{col}_max", float(d[col].max()),
            f"tableS3 same selection, column '{col}', max")
    best = d.loc[d.bacc_fold_mean.idxmax()]
    put(f"{regime}_rf_best_rep", str(best.representation),
        f"tableS3 same selection, argmax of bacc_fold_mean")
    put(f"{regime}_rf_best_bacc", float(best.bacc_fold_mean), "tableS3 same row")

lr = can[can.model == "logreg"]
d = lr[lr.regime == "oxa_cluster_heldout"]
put("oxa_logreg_roc_min", float(d.roc.min()), "tableS3 regime==oxa_cluster_heldout & logreg, roc min")
put("oxa_logreg_roc_max", float(d.roc.max()), "tableS3 same, roc max")

# ------------------------------------------------------- per-family (Tab 4 / 5)
det = pd.read_csv(TAB / "tableS4_per_family_detail.csv")
wm = det[(det.regime == "within_mixed") & (det.model == "randomforest")]
for f in sorted(wm.family.unique()):
    d = wm[wm.family == f]
    put(f"fam_{f}_n", int(d.n.iloc[0]), f"tableS4 within_mixed/rf family=={f}, column 'n'")
    put(f"fam_{f}_npos", int(d.n_pos.iloc[0]), f"tableS4 same, 'n_pos'")
    put(f"fam_{f}_majority", float(d.majority_acc.iloc[0]), f"tableS4 same, 'majority_acc'")
    put(f"fam_{f}_roc_min", float(d.roc.min()), f"tableS4 same, 'roc' min across representations")
    put(f"fam_{f}_roc_max", float(d.roc.max()), f"tableS4 same, 'roc' max")
    put(f"fam_{f}_acc_min", float(d.accuracy.min()), f"tableS4 same, 'accuracy' min")
    put(f"fam_{f}_acc_max", float(d.accuracy.max()), f"tableS4 same, 'accuracy' max")
    put(f"fam_{f}_ci_lo_min", float(d.roc_lo.min()), f"tableS4 same, 'roc_lo' min")

ox = det[(det.regime == "oxa_cluster_heldout") & (det.model == "randomforest")]
put("oxa_cl_roc_min", float(ox.roc.min()), "tableS4 oxa_cluster_heldout/rf, 'roc' min")
put("oxa_cl_roc_max", float(ox.roc.max()), "tableS4 same, 'roc' max")
put("oxa_cl_bacc_min", float(ox.bacc.min()), "tableS4 same, 'bacc' min")
put("oxa_cl_bacc_max", float(ox.bacc.max()), "tableS4 same, 'bacc' max")
put("oxa_cl_majority", float(ox.majority_acc.iloc[0]), "tableS4 same, 'majority_acc'")

# ---------------------------------------------------- partition sensitivity
ps = json.loads((HERE / "oxa_partition_sensitivity.json").read_text())
for rep, d in ps.items():
    for k in ("n_partitions", "roc_min", "roc_max", "roc_median",
              "bacc_min", "bacc_max", "bacc_median"):
        put(f"sens_{rep}_{k}", d[k], f"oxa_partition_sensitivity.json['{rep}']['{k}']")

# OXA negative concentration, the mechanism behind the spread
wf = pd.read_parquet(HERE / "curated_wf.parquet")
curx = lab[lab.label_func.notna()].reset_index(drop=True)
oxm = curx.fam2.to_numpy() == "OXA"
dd = pd.DataFrame({"cluster": wf.wf_cluster.to_numpy()[oxm],
                   "y": curx.label_func.to_numpy()[oxm].astype(int)})
gg = dd.groupby("cluster").y.agg(["size", "sum"]); gg["neg"] = gg["size"] - gg["sum"]
put("oxa_n_negatives", int(gg.neg.sum()), "curated_wf.parquet: OXA rows, count label_func==0")
put("oxa_clusters_with_neg", int((gg.neg > 0).sum()), "same: clusters with neg>0")
put("oxa_top3_neg_share", int(gg.neg.sort_values(ascending=False).head(3).sum()),
    "same: sum of three largest per-cluster negative counts")
put("oxa_all_positive_clusters", int((gg.neg == 0).sum()), "same: clusters with neg==0")

# ------------------------------------------------------------------- Table 7
bf = pd.read_csv(HERE / "benchmark_full.tsv", sep="\t").drop_duplicates(["split", "model"])
put("t7_ap_min", float(bf[bf.model != "stratified_dummy"].avg_precision.min()),
    "benchmark_full.tsv excluding dummy, 'avg_precision' min")
put("t7_ap_max", float(bf[bf.model != "stratified_dummy"].avg_precision.max()),
    "benchmark_full.tsv excluding dummy, 'avg_precision' max")
put("t7_dummy_ap_min", float(bf[bf.model == "stratified_dummy"].avg_precision.min()),
    "benchmark_full.tsv dummy only, min")
put("t7_dummy_ap_max", float(bf[bf.model == "stratified_dummy"].avg_precision.max()),
    "benchmark_full.tsv dummy only, max")
put("t7_all_converged",
    bool((bf[bf.model.isin(["kmer_logreg", "esm2_logreg"])].note == "converged").all()),
    "benchmark_full.tsv: note column for both logistic regressions")

(HERE / "claims_ledger.json").write_text(json.dumps({"values": L, "sources": SRC}, indent=1))
print(f"{len(L)} claims extracted\n")
for k in sorted(L):
    print(f"  {k:36s} {str(L[k])[:46]:46s}  <- {SRC[k][:60]}")
