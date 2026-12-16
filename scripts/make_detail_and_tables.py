"""Per-family detail from the saved out-of-fold predictions, then every table.

stage11_canonical.py writes canonical_detail_*.tsv inside its model loop; the
re-run saved the out-of-fold predictions instead, so the detail is recomputed
here from those arrays. No model is refitted.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score

HERE = Path(__file__).resolve().parent
TAB = HERE / "tables"; TAB.mkdir(exist_ok=True)
SEED, NBOOT = 42, 2000
REPS = ["none_3mer", "carp", "esm1b", "esm2_3b", "t5xlu50", "esm2_650m"]
SHORT = {"none_3mer": "3-mer composition", "esm1b": "ESM-1b", "esm2_650m": "ESM-2 650M",
         "esm2_3b": "ESM-2 3B", "t5xlu50": "ProtT5-XL-U50", "carp": "CARP-640M"}

lab = pd.read_parquet(HERE / "labels.parquet")
wf = pd.read_parquet(HERE / "curated_wf.parquet")
cur = lab[lab.label_func.notna()].reset_index(drop=True)
assert len(cur) == len(wf)
y = cur.label_func.to_numpy().astype(int)
fam = cur.fam2.to_numpy()
wfc = wf.wf_cluster.to_numpy()
g = pd.DataFrame({"f": fam, "y": y}).groupby("f").y.agg(["size", "sum"])
mixed = g[(g["sum"] > 0) & (g["sum"] < g["size"])].index.tolist()


def boot_seq(yt, ys, fn, nb=NBOOT, seed=SEED):
    r = np.random.default_rng(seed); o = []; i = np.arange(len(yt))
    for _ in range(nb):
        q = r.choice(i, len(i), replace=True)
        if 0 < yt[q].sum() < len(q):
            try: o.append(fn(yt[q], ys[q]))
            except Exception: pass
    return o


def boot_grp(yt, ys, groups, fn, nb=NBOOT, seed=SEED):
    r = np.random.default_rng(seed); o = []
    uniq = np.unique(groups); members = {u: np.flatnonzero(groups == u) for u in uniq}
    for _ in range(nb):
        pick = r.choice(uniq, len(uniq), replace=True)
        q = np.concatenate([members[p] for p in pick])
        if 0 < yt[q].sum() < len(q):
            try: o.append(fn(yt[q], ys[q]))
            except Exception: pass
    return o


def pct(o):
    return ((round(float(np.percentile(o, 2.5)), 4), round(float(np.percentile(o, 97.5)), 4))
            if o else (None, None))


# ---- per-family detail, recomputed from the saved out-of-fold predictions ----
rows = []
for rep in REPS:
    for regime, fams in (("within_mixed", mixed), ("oxa_cluster_heldout", ["OXA"])):
        for model in ("randomforest", "logreg"):
            p = HERE / f"oof_{rep}_{model}_{regime}.npy"
            if not p.exists():
                print(f"  missing {p.name}"); continue
            oof = np.load(p)
            for f in fams:
                s = (fam == f) & ~np.isnan(oof)
                yy, pp = y[s], oof[s]
                if not (0 < yy.sum() < len(yy)):
                    continue
                lo, hi = pct(boot_seq(yy, pp, roc_auc_score))
                clo, chi = pct(boot_grp(yy, pp, wfc[s], roc_auc_score))
                rows.append({"regime": regime, "representation": rep, "model": model, "family": f,
                             "n": int(s.sum()), "n_pos": int(yy.sum()),
                             "prevalence": round(float(yy.mean()), 3),
                             "majority_acc": round(float(max(yy.mean(), 1 - yy.mean())), 4),
                             "accuracy": round(accuracy_score(yy, (pp >= .5).astype(int)), 4),
                             "roc": round(roc_auc_score(yy, pp), 4), "roc_lo": lo, "roc_hi": hi,
                             "roc_lo_cluster": clo, "roc_hi_cluster": chi,
                             "bacc": round(balanced_accuracy_score(yy, (pp >= .5).astype(int)), 4)})
detail = pd.DataFrame(rows)
detail.to_csv(HERE / "canonical_detail_all.tsv", sep="\t", index=False)
print(f"per-family detail: {len(detail)} rows")

can = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(HERE.glob("canonical_*.tsv"))
                 if "detail" not in f.name], ignore_index=True)
rf = can[can.model == "randomforest"]
det = detail[(detail.regime == "within_mixed") & (detail.model == "randomforest")]
oxa = detail[(detail.regime == "oxa_cluster_heldout") & (detail.model == "randomforest")] \
        .set_index("representation")


def out(df, name):
    df.to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8")
    print(f"  {name}.csv  ({len(df)} rows)")


out(pd.DataFrame([
    ["3-mer composition", "none (TF-IDF, char 3-grams)", "—", "sparse, refit per fold"],
    ["ESM-1b", "transformer", "650M", 1280], ["ESM-2 650M", "transformer", "650M", 1280],
    ["ESM-2 3B", "transformer", "3B", 2560], ["ProtT5-XL-U50", "encoder–decoder", "3B", 1024],
    ["CARP-640M", "convolutional", "640M", 1280]],
    columns=["Representation", "Architecture", "Parameters", "Dimensions"]), "table1_representations")

gm = g[(g["sum"] > 0) & (g["sum"] < g["size"])].sort_values("size", ascending=False)
out(pd.DataFrame({"Family": gm.index, "n": gm["size"].astype(int).values,
                  "Carbapenemase": gm["sum"].astype(int).values,
                  "Prevalence": (gm["sum"] / gm["size"]).round(3).values}), "table2_mixed_families")

rows = []
for r in REPS:
    a = rf[(rf.regime == "random_cv") & (rf.representation == r)].iloc[0]
    b = rf[(rf.regime == "family_heldout") & (rf.representation == r)].iloc[0]
    rows.append({"Representation": SHORT[r], "Random CV, AP": round(a.ap, 4),
                 "Random CV, seq 95% CI": f"{a.ap_lo:.4f}–{a.ap_hi:.4f}",
                 "Random CV, cluster 95% CI": f"{a.ap_lo_cluster:.4f}–{a.ap_hi_cluster:.4f}",
                 "Family held out, AP mean": round(b.ap_fold_mean, 3),
                 "Family held out, AP SD": round(b.ap_fold_sd, 3),
                 "Family held out, balanced acc.": round(b.bacc_fold_mean, 3)})
out(pd.DataFrame(rows), "table3_performance_by_representation")

rows = []
for f in ["OXA", "KPC", "SHV", "GES"]:
    d = det[det.family == f].set_index("representation")
    if d.empty: continue
    row = {"Family": f, "n": int(d.iloc[0]["n"]), "Positives": int(d.iloc[0]["n_pos"]),
           "Prevalence": round(float(d.iloc[0]["prevalence"]), 3),
           "Majority-class acc.": round(float(d.iloc[0]["majority_acc"]), 4)}
    for r in REPS:
        if r in d.index:
            row[f"{SHORT[r]} ROC-AUC"] = round(float(d.loc[r, "roc"]), 3)
            row[f"{SHORT[r]} 95% CI"] = f"{d.loc[r,'roc_lo']:.3f}–{d.loc[r,'roc_hi']:.3f}"
    rows.append(row)
out(pd.DataFrame(rows), "table4_within_family")

wm = det[det.family == "OXA"].set_index("representation")
rows = []
for r in REPS:
    if r not in oxa.index: continue
    rows.append({"Representation": SHORT[r],
                 "ROC-AUC, random folds": round(float(wm.loc[r, "roc"]), 3),
                 "ROC-AUC, clusters held out": round(float(oxa.loc[r, "roc"]), 3),
                 "Cluster 95% CI": f"{oxa.loc[r,'roc_lo_cluster']:.3f}–{oxa.loc[r,'roc_hi_cluster']:.3f}",
                 "Accuracy": round(float(oxa.loc[r, "accuracy"]), 4),
                 "Majority-class acc.": round(float(oxa.loc[r, "majority_acc"]), 4)})
out(pd.DataFrame(rows), "table5_oxa_cluster_check")

c = pd.read_csv(HERE / "concordance_sensitivity.tsv", sep="\t")
piv = {}
for s in ["all_curated", "concordant_only", "bush_jacoby"]:
    d = c[c.set == s].set_index("family")
    piv[s] = {f: (round(float(d.loc[f, "esm_rf_roc"]), 3), int(d.loc[f, "n"])) for f in d.index
              if not pd.isna(d.loc[f].get("esm_rf_roc", np.nan))}
rows = []
for f in ["OXA", "KPC", "GES", "SHV"]:
    row = {"Family": f}
    for s, lbl in [("all_curated", "All curated"), ("concordant_only", "Concordant only"),
                   ("bush_jacoby", "Bush-Jacoby")]:
        if f in piv[s]:
            v, n = piv[s][f]; row[lbl] = f"{v:.3f} (n={n})"
        else:
            row[lbl] = "family no longer mixed" if s == "concordant_only" else "not mixed"
    rows.append(row)
out(pd.DataFrame(rows), "table6_label_robustness")

bf = pd.read_csv(HERE / "benchmark_full.tsv", sep="\t").drop_duplicates(["split", "model"])
NM = {"kmer_logreg": "3-mer logistic regression", "kmer_1nn": "3-mer 1-NN",
      "esm2_logreg": "ESM-2 logistic regression", "esm2_randomforest": "ESM-2 random forest",
      "stratified_dummy": "Stratified dummy"}
SP = {"split_random": "Random", "split_cluster": "Cluster held out", "split_family": "Family held out"}
rows = []
for sp in ["split_random", "split_cluster", "split_family"]:
    d = bf[bf.split == sp].set_index("model")
    row = {"Split": SP[sp], "Test n": int(d.iloc[0]["n_test"]), "Positives": int(d.iloc[0]["n_pos"])}
    for m in ["kmer_logreg", "kmer_1nn", "esm2_logreg", "esm2_randomforest", "stratified_dummy"]:
        if m in d.index: row[NM[m]] = round(float(d.loc[m, "avg_precision"]), 4)
    rows.append(row)
out(pd.DataFrame(rows), "table7_full_dataset")

# ---------------------------------------------------------------- supplementary
STRONG = ["KPC", "SME", "NMC", "NMC-A", "IMI", "FRI", "BKC", "NDM", "VIM", "IMP", "GIM", "SPM",
          "AIM", "DIM", "SIM", "TMB", "KHM", "OXA-48", "OXA-181", "OXA-232", "OXA-204",
          "OXA-244", "OXA-245", "OXA-23", "OXA-24", "OXA-40", "OXA-58", "OXA-143", "OXA-235",
          "OXA-239", "OXA-372", "OXA-427"]
GESP = ["GES-2", "GES-4", "GES-5", "GES-6", "GES-11", "GES-14", "GES-18", "GES-20"]
WEAK = ["OXA-51", "OXA-66", "OXA-64", "OXA-65", "OXA-69", "OXA-71"]
s1 = [{"Family or variant": "Ambler class B (all: class_b1, class_b2, class_b3)",
       "Assigned": "positive",
       "Basis": "Metallo-β-lactamases hydrolyse carbapenems as a class property"}]
s1 += [{"Family or variant": t, "Assigned": "positive",
        "Basis": "Characterised carbapenemase family"} for t in STRONG]
s1 += [{"Family or variant": t, "Assigned": "positive",
        "Basis": "Position-170 substitution confers carbapenem hydrolysis (refs 5, 6)"} for t in GESP]
s1 += [{"Family or variant": t, "Assigned": "negative",
        "Basis": "Weak, expression-dependent activity; excluded under the primary rule"} for t in WEAK]
s1.append({"Family or variant": "GES, all other variants", "Assigned": "negative",
           "Basis": "GES-1 (Gly170) does not appreciably hydrolyse carbapenems (ref 5)"})
out(pd.DataFrame(s1), "tableS1_family_list")

s2 = cur[["protein_name", "fam2", "bla_class", "functional_info",
          "label_func", "label_v2", "label_bj"]].copy()
s2.columns = ["Protein name", "Family", "Ambler class", "BLDB functional annotation",
              "Curated label", "Family-rule label", "Bush-Jacoby label"]
out(s2, "tableS2_label_provenance")
out(can, "tableS3_canonical_benchmark")
out(detail, "tableS4_per_family_detail")

both = lab[lab.label_func.notna() & lab.label_bj.notna()]
disc = both[both.label_func != both.label_bj]
out(disc[["protein_name", "fam2", "functional_info", "label_func", "label_bj"]].rename(columns={
    "protein_name": "Protein name", "fam2": "Family",
    "functional_info": "BLDB functional annotation",
    "label_func": "Curated label", "label_bj": "Bush-Jacoby label"}), "tableS5_disputed_labels")
out(pd.read_csv(HERE / "shap_curated_top50.tsv", sep="\t"), "tableS6_shap_top50")
print(f"\nagreement check: {len(both)-len(disc)}/{len(both)} = {100*(1-len(disc)/len(both)):.1f}%")
