"""Regime 2 and 3 done properly: stratified grouping, per-fold metrics,
majority-within-family baselines, and paired bootstrap on model differences."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
                             accuracy_score, matthews_corrcoef, balanced_accuracy_score)
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
W = (_ROOT / "results"); SEED, NBOOT = 42, 2000

lab = pd.read_parquet(W/"labels.parquet")
X_all = np.load(W/"X.npy")
m = lab.label_func.notna().to_numpy()
lab_c = lab[m].reset_index(drop=True); X = X_all[m]
y = lab_c.label_func.to_numpy().astype(int)
seqs = lab_c.seq.astype(str).to_numpy(); fam = lab_c.fam2.to_numpy()
rule = lab_c.label_v2.to_numpy().astype(int)

MODELS = {
 "esm2_randomforest": ("emb", RandomForestClassifier(n_estimators=500, random_state=SEED,
                              n_jobs=-1, class_weight="balanced")),
 "esm2_logreg": ("emb", LogisticRegression(max_iter=5000, class_weight="balanced")),
 "kmer_logreg": ("kmer", LogisticRegression(max_iter=5000, class_weight="balanced")),
 "kmer_1nn":   ("kmer", KNeighborsClassifier(n_neighbors=1, metric="cosine", n_jobs=-1)),
}

def run_folds(folds):
    preds = {k: np.full(len(y), np.nan) for k in MODELS}
    per_fold = []
    for fi,(tr,te) in enumerate(folds):
        vz = TfidfVectorizer(analyzer="char", ngram_range=(3,3), min_df=2, dtype=np.float32)
        Ktr = vz.fit_transform(seqs[tr]); Kte = vz.transform(seqs[te])
        rec = {"fold":fi,"n_test":len(te),"n_pos":int(y[te].sum()),
               "prevalence":round(float(y[te].mean()),3),
               "n_test_families":len(set(fam[te]))}
        for name,(kind,mdl) in MODELS.items():
            A,B = (X[tr],X[te]) if kind=="emb" else (Ktr,Kte)
            p = clone(mdl).fit(A,y[tr]).predict_proba(B)[:,1]
            preds[name][te] = p
            if 0 < y[te].sum() < len(te):
                rec[f"{name}_ap"] = round(average_precision_score(y[te],p),4)
                rec[f"{name}_roc"] = round(roc_auc_score(y[te],p),4)
                rec[f"{name}_bacc"] = round(balanced_accuracy_score(y[te],(p>=.5).astype(int)),4)
            else:
                rec[f"{name}_ap"]=rec[f"{name}_roc"]=rec[f"{name}_bacc"]=None
        if 0 < y[te].sum() < len(te):
            rec["rule_bacc"] = round(balanced_accuracy_score(y[te],rule[te]),4)
            rec["rule_mcc"] = round(matthews_corrcoef(y[te],rule[te]),4)
        per_fold.append(rec)
    return preds, pd.DataFrame(per_fold)

# ---------- regime 2 redone: stratified group k-fold ----------
print("=== regime 2 (redone): StratifiedGroupKFold on family ===")
sgk = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
folds2 = list(sgk.split(X, y, groups=fam))
p2, pf2 = run_folds(folds2)
print(pf2.to_string(index=False))
pf2.to_csv(W/"family_heldout_per_fold.tsv", sep="\t", index=False)
print("\nmacro mean over folds (AP / ROC / balanced acc):")
summary2 = {}
for name in MODELS:
    aps = pf2[f"{name}_ap"].dropna().astype(float)
    rocs = pf2[f"{name}_roc"].dropna().astype(float)
    baccs = pf2[f"{name}_bacc"].dropna().astype(float)
    summary2[name] = {"ap_mean":round(aps.mean(),4),"ap_sd":round(aps.std(ddof=1),4),
                      "roc_mean":round(rocs.mean(),4),"roc_sd":round(rocs.std(ddof=1),4),
                      "bacc_mean":round(baccs.mean(),4),"bacc_sd":round(baccs.std(ddof=1),4)}
    print(f"  {name:20s} AP={aps.mean():.4f}±{aps.std(ddof=1):.4f}  "
          f"ROC={rocs.mean():.4f}±{rocs.std(ddof=1):.4f}  bACC={baccs.mean():.4f}")
rb = pf2["rule_bacc"].dropna().astype(float)
summary2["family_name_rule"] = {"bacc_mean":round(rb.mean(),4),"bacc_sd":round(rb.std(ddof=1),4)}
print(f"  family_name_rule     bACC={rb.mean():.4f}±{rb.std(ddof=1):.4f}")

# ---------- regime 1 paired bootstrap: does ESM-2 beat k-mers? ----------
print("\n=== regime 1: is ESM-2 better than 3-mer composition? ===")
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
p1, pf1 = run_folds(list(skf.split(X,y)))
r = np.random.default_rng(SEED); diffs=[]; i=np.arange(len(y))
for _ in range(NBOOT):
    b = r.choice(i,len(i),replace=True)
    if 0 < y[b].sum() < len(b):
        diffs.append(average_precision_score(y[b],p1["esm2_randomforest"][b])
                     - average_precision_score(y[b],p1["kmer_logreg"][b]))
diffs=np.array(diffs)
paired = {"ap_esm_rf":round(average_precision_score(y,p1["esm2_randomforest"]),4),
          "ap_kmer_logreg":round(average_precision_score(y,p1["kmer_logreg"]),4),
          "delta_ap":round(float(diffs.mean()),5),
          "delta_ci":[round(float(np.percentile(diffs,2.5)),5),
                      round(float(np.percentile(diffs,97.5)),5)],
          "p_two_sided":round(float(2*min((diffs<=0).mean(),(diffs>=0).mean())),4)}
print(json.dumps(paired, indent=2))

# ---------- regime 3 redone with baselines and CIs ----------
print("\n=== regime 3 (redone): within mixed families ===")
g = pd.DataFrame({"fam":fam,"y":y}).groupby("fam").y.agg(['size','sum'])
mixed = g[(g['sum']>0)&(g['sum']<g['size'])].index.tolist()
idx_mixed = np.flatnonzero(np.isin(fam,mixed))
folds3=[]
for _, te_m in StratifiedKFold(5,shuffle=True,random_state=SEED).split(idx_mixed,y[idx_mixed]):
    te = idx_mixed[te_m]; folds3.append((np.setdiff1d(np.arange(len(y)),te), te))
p3,_ = run_folds(folds3)

def roc_ci(yt,ys,nb=NBOOT,seed=SEED):
    rr=np.random.default_rng(seed); out=[]; i=np.arange(len(yt))
    for _ in range(nb):
        b=rr.choice(i,len(i),replace=True)
        if 0 < yt[b].sum() < len(b): out.append(roc_auc_score(yt[b],ys[b]))
    return (round(float(np.percentile(out,2.5)),3),round(float(np.percentile(out,97.5)),3)) if out else (None,None)

per=[]
for f in mixed:
    s = fam==f; yy=y[s]
    maj = int(yy.mean()>=0.5)
    row={"family":f,"n":int(s.sum()),"n_pos":int(yy.sum()),
         "prevalence":round(float(yy.mean()),3),
         "majority_baseline_acc":round(max(yy.mean(),1-yy.mean()),4),
         "rule_acc":round(accuracy_score(yy,rule[s]),4),
         "rule_bacc":round(balanced_accuracy_score(yy,rule[s]),4)}
    for name in ("esm2_randomforest","kmer_logreg"):
        pp=p3[name][s]
        row[f"{name}_acc"]=round(accuracy_score(yy,(pp>=.5).astype(int)),4)
        if 0<yy.sum()<len(yy):
            row[f"{name}_roc"]=round(roc_auc_score(yy,pp),4)
            lo,hi=roc_ci(yy,pp); row[f"{name}_roc_ci"]=f"{lo}-{hi}"
            row[f"{name}_bacc"]=round(balanced_accuracy_score(yy,(pp>=.5).astype(int)),4)
    per.append(row)
per=pd.DataFrame(per)
print(per.to_string(index=False))
per.to_csv(W/"mixed_family_detail.tsv", sep="\t", index=False)

out={"summary_family_heldout":summary2,"paired_regime1":paired,
     "mixed_families":mixed,"n_in_mixed":int(len(idx_mixed))}
(W/"stage6_stats.json").write_text(json.dumps(out,indent=2))
print("\nSaved family_heldout_per_fold.tsv, mixed_family_detail.tsv, stage6_stats.json")
