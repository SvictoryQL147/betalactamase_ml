"""Generate every manuscript table from the canonical results."""
# --- SUPERSEDED ---------------------------------------------------------
# This script predates the three no-pretraining baselines (3-mer frequency,
# 20-D amino-acid composition), the cluster-held-out regimes, the alignment
# comparator and the multiplicity-adjusted comparisons. Run as-is it produces
# the six-representation tables of the first submission, which the current
# manuscript does not use, and it still carries the old "3-mer composition"
# label for what is a 3-mer TF-IDF vectoriser.
#
# Current tables come from: make_figure2.py for Figure 2, and the analysis scripts
#   (alignment_baseline.py, pairwise_multiplicity.py, classB_and_selection.py,
#   threshold_and_calibration.py, mmseqs_clustering.py, mmseqs_cluster_cv.py)
#   whose results/*.tsv the manuscript tables are built from.
# It is kept for provenance. To run it anyway: BLML_ALLOW_SUPERSEDED=1
import os as _os, sys as _sys
if not _os.environ.get("BLML_ALLOW_SUPERSEDED"):
    _sys.exit(__doc__.strip().splitlines()[0] +
              "\n[superseded] see the note at the top of this file; "
              "set BLML_ALLOW_SUPERSEDED=1 to run it anyway.")
# ------------------------------------------------------------------------
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
W=(_ROOT / "results"); TAB=W/"tables"; TAB.mkdir(exist_ok=True)
SHORT={"none_3mer":"3-mer composition","esm1b":"ESM-1b","esm2_650m":"ESM-2 650M",
       "esm2_3b":"ESM-2 3B","t5xlu50":"ProtT5-XL-U50","carp":"CARP-640M"}
ORDER=["none_3mer","carp","esm1b","esm2_3b","t5xlu50","esm2_650m"]
def out(df,name,**kw):
    df.to_csv(TAB/f"{name}.csv",index=False,encoding="utf-8",**kw)
    print(f"  {name}.csv  ({len(df)} rows)")

can=pd.read_csv("canonical.tsv",sep="\t"); rf=can[can.model=="randomforest"]
lab=pd.read_parquet("labels.parquet"); wf=pd.read_parquet("curated_wf.parquet")
cur=lab[lab.label_func.notna()]

# Table 1 - representations
out(pd.DataFrame([
 ["3-mer composition","none (TF-IDF, char 3-grams)","—","sparse, refit per fold"],
 ["ESM-1b","transformer","650M",1280],["ESM-2 650M","transformer","650M",1280],
 ["ESM-2 3B","transformer","3B",2560],["ProtT5-XL-U50","encoder–decoder","3B",1024],
 ["CARP-640M","convolutional","640M",1280]],
 columns=["Representation","Architecture","Parameters","Dimensions"]),"table1_representations")

# Table 2 - mixed families
g=cur.groupby("fam2").label_func.agg(["size","sum"])
mixed=g[(g["sum"]>0)&(g["sum"]<g["size"])].sort_values("size",ascending=False)
out(pd.DataFrame({"Family":mixed.index,"n":mixed["size"].astype(int).values,
  "Carbapenemase":mixed["sum"].astype(int).values,
  "Prevalence":(mixed["sum"]/mixed["size"]).round(3).values}),"table2_mixed_families")

# Table 3 - performance by representation
rows=[]
for r in ORDER:
    a=rf[(rf.regime=="random_cv")&(rf.representation==r)].iloc[0]
    b=rf[(rf.regime=="family_heldout")&(rf.representation==r)].iloc[0]
    rows.append({"Representation":SHORT[r],
      "Random CV, AP":round(a.ap,4),
      "Random CV, seq 95% CI":f"{a.ap_lo:.4f}–{a.ap_hi:.4f}",
      "Random CV, cluster 95% CI":f"{a.ap_lo_cluster:.4f}–{a.ap_hi_cluster:.4f}",
      "Family held out, AP mean":round(b.ap_fold_mean,3),
      "Family held out, AP SD":round(b.ap_fold_sd,3),
      "Family held out, balanced acc.":round(b.bacc_fold_mean,3)})
out(pd.DataFrame(rows),"table3_performance_by_representation")

# Table 4 - within mixed families
det=pd.concat([pd.read_csv(f,sep="\t") for f in
   glob.glob("canonical_detail_*_within_mixed_randomforest.tsv")],ignore_index=True)
rows=[]
for fam in ["OXA","KPC","SHV","GES"]:
    d=det[det.family==fam].set_index("representation")
    row={"Family":fam,"n":int(d.iloc[0]["n"]),"Positives":int(d.iloc[0]["n_pos"]),
         "Prevalence":round(float(d.iloc[0]["prevalence"]),3),
         "Majority-class acc.":round(float(d.iloc[0]["majority_acc"]),4)}
    for r in ORDER:
        if r in d.index:
            row[f"{SHORT[r]} ROC-AUC"]=round(float(d.loc[r,"roc"]),3)
            row[f"{SHORT[r]} 95% CI"]=f"{d.loc[r,'roc_lo']:.3f}–{d.loc[r,'roc_hi']:.3f}"
    rows.append(row)
out(pd.DataFrame(rows),"table4_within_family")

# Table 5 - OXA cluster-held-out
oxa=pd.concat([pd.read_csv(f,sep="\t") for f in
   glob.glob("canonical_detail_*_oxa_cluster_heldout_randomforest.tsv")],
   ignore_index=True).set_index("representation")
wm=det[det.family=="OXA"].set_index("representation")
rows=[]
for r in ORDER:
    if r not in oxa.index: continue
    rows.append({"Representation":SHORT[r],
      "ROC-AUC, random folds":round(float(wm.loc[r,"roc"]),3),
      "ROC-AUC, clusters held out":round(float(oxa.loc[r,"roc"]),3),
      "Cluster 95% CI":f"{oxa.loc[r,'roc_lo_cluster']:.3f}–{oxa.loc[r,'roc_hi_cluster']:.3f}",
      "Accuracy":round(float(oxa.loc[r,"accuracy"]),4),
      "Majority-class acc.":round(float(oxa.loc[r,"majority_acc"]),4)})
out(pd.DataFrame(rows),"table5_oxa_cluster_check")

# Table 6 - label robustness
c=pd.read_csv("concordance_sensitivity.tsv",sep="\t")
piv={}
for s in ["all_curated","concordant_only","bush_jacoby"]:
    d=c[c.set==s].set_index("family")
    piv[s]={f:(round(float(d.loc[f,"esm_rf_roc"]),3),int(d.loc[f,"n"])) for f in d.index}
rows=[]
for fam in ["OXA","KPC","GES","SHV"]:
    row={"Family":fam}
    for s,lbl in [("all_curated","All curated"),("concordant_only","Concordant only"),
                  ("bush_jacoby","Bush-Jacoby")]:
        if fam in piv[s]:
            v,n=piv[s][fam]; row[lbl]=f"{v:.3f} (n={n})"
        else:
            row[lbl]="not mixed" if fam!="SHV" or s!="concordant_only" else "family no longer mixed"
    rows.append(row)
out(pd.DataFrame(rows),"table6_label_robustness")

# Table 7 - full dataset
bf=pd.read_csv("benchmark_full.tsv",sep="\t").drop_duplicates(["split","model"])
NM={"kmer_logreg":"3-mer logistic regression","kmer_1nn":"3-mer 1-NN",
    "esm2_logreg":"ESM-2 logistic regression","esm2_randomforest":"ESM-2 random forest",
    "stratified_dummy":"Stratified dummy"}
SP={"split_random":"Random","split_cluster":"Cluster held out","split_family":"Family held out"}
rows=[]
for sp in ["split_random","split_cluster","split_family"]:
    d=bf[bf.split==sp].set_index("model")
    row={"Split":SP[sp],"Test n":int(d.iloc[0]["n_test"]),"Positives":int(d.iloc[0]["n_pos"])}
    for m in ["kmer_logreg","kmer_1nn","esm2_logreg","esm2_randomforest","stratified_dummy"]:
        if m in d.index: row[NM[m]]=round(float(d.loc[m,"avg_precision"]),4)
    rows.append(row)
out(pd.DataFrame(rows),"table7_full_dataset")

# ---- Supplementary
STRONG=["KPC","SME","NMC","NMC-A","IMI","FRI","BKC","NDM","VIM","IMP","GIM","SPM","AIM",
        "DIM","SIM","TMB","KHM","OXA-48","OXA-181","OXA-232","OXA-204","OXA-244","OXA-245",
        "OXA-23","OXA-24","OXA-40","OXA-58","OXA-143","OXA-235","OXA-239","OXA-372","OXA-427"]
GESP=["GES-2","GES-4","GES-5","GES-6","GES-11","GES-14","GES-18","GES-20"]
WEAK=["OXA-51","OXA-66","OXA-64","OXA-65","OXA-69","OXA-71"]
s1=[{"Family or variant":"Ambler class B (all: class_b1, class_b2, class_b3)",
     "Assigned":"positive","Basis":"Metallo-β-lactamases hydrolyse carbapenems as a class property"}]
s1+=[{"Family or variant":t,"Assigned":"positive",
      "Basis":"Characterised carbapenemase family"} for t in STRONG]
s1+=[{"Family or variant":t,"Assigned":"positive",
      "Basis":"Position-170 substitution confers carbapenem hydrolysis (refs 5, 6)"} for t in GESP]
s1+=[{"Family or variant":t,"Assigned":"negative",
      "Basis":"Weak, expression-dependent activity; excluded under the primary rule"} for t in WEAK]
s1.append({"Family or variant":"GES, all other variants","Assigned":"negative",
           "Basis":"GES-1 (Gly170) does not appreciably hydrolyse carbapenems (ref 5)"})
out(pd.DataFrame(s1),"tableS1_family_list")

s2=cur[["protein_name","fam2","bla_class","functional_info","label_func","label_v2","label_bj"]].copy()
s2.columns=["Protein name","Family","Ambler class","BLDB functional annotation",
            "Curated label","Family-rule label","Bush-Jacoby label"]
out(s2,"tableS2_label_provenance")
out(can,"tableS3_canonical_benchmark")
out(pd.concat([det,oxa.reset_index()],ignore_index=True),"tableS4_per_family_detail")

both=lab[lab.label_func.notna()&lab.label_bj.notna()]
disc=both[both.label_func!=both.label_bj]
out(disc[["protein_name","fam2","functional_info","label_func","label_bj"]].rename(columns={
    "protein_name":"Protein name","fam2":"Family","functional_info":"BLDB functional annotation",
    "label_func":"Curated label","label_bj":"Bush-Jacoby label"}),"tableS5_disputed_labels")
out(pd.read_csv("shap_curated_top50.tsv",sep="\t"),"tableS6_shap_top50")
print(f"\nagreement check: {len(both)-len(disc)}/{len(both)} = {100*(1-len(disc)/len(both)):.1f}%")
