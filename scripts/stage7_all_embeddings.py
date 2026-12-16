"""
Compare every available protein language model representation under the same
four regimes, on the curated functional label set.

This decides whether the paper's claim is narrow ("ESM-2 650M embeddings add
little") or broad ("no current pLM representation adds much on this task").
"""
import json, sys, gc
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             balanced_accuracy_score, accuracy_score)
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
W = (_ROOT / "results"); U = (_ROOT / "data")
SEED, NBOOT = 42, 2000

lab = pd.read_parquet(W/"labels.parquet")
m = lab.label_func.notna().to_numpy()
lab_c = lab[m].reset_index(drop=True)
y = lab_c.label_func.to_numpy().astype(int)
seqs = lab_c.seq.astype(str).to_numpy(); fam = lab_c.fam2.to_numpy()
rule = lab_c.label_v2.to_numpy().astype(int)
print(f"curated n={len(y)} pos={y.sum()} families={len(set(fam))}", flush=True)

# representation registry: name -> loader returning the full 29,445-row matrix
REPS = {"esm2_650m": lambda: np.load(W/"X.npy", mmap_mode="r")}
for col, dim in [("esm1b",None),("esm2_3b",None),("carp",None),("t5xlu50",None)]:
    p = U/f"emb_{col}.npy"
    if p.exists():
        REPS[col] = (lambda pp=p: np.load(pp, mmap_mode="r"))
print("representations available:", list(REPS), flush=True)

g = pd.DataFrame({"fam":fam,"y":y}).groupby("fam").y.agg(['size','sum'])
mixed = g[(g['sum']>0)&(g['sum']<g['size'])].index.tolist()
idx_mixed = np.flatnonzero(np.isin(fam,mixed))

def ci(a,b,fn,nb=NBOOT,seed=SEED):
    r=np.random.default_rng(seed); o=[]; i=np.arange(len(a))
    for _ in range(nb):
        q=r.choice(i,len(i),replace=True)
        if 0<a[q].sum()<len(q):
            try:o.append(fn(a[q],b[q]))
            except Exception:pass
    return (round(float(np.percentile(o,2.5)),4),round(float(np.percentile(o,97.5)),4)) if o else (None,None)

def regimes():
    yield "random_cv", list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(np.zeros(len(y)),y))
    yield "family_heldout", list(StratifiedGroupKFold(5,shuffle=True,random_state=SEED)
                                 .split(np.zeros(len(y)),y,groups=fam))
    f3=[]
    for _,te_m in StratifiedKFold(5,shuffle=True,random_state=SEED).split(idx_mixed,y[idx_mixed]):
        te=idx_mixed[te_m]; f3.append((np.setdiff1d(np.arange(len(y)),te),te))
    yield "within_mixed", f3

rows=[]
DONE=set()
OUTF=W/"all_embeddings_benchmark.tsv"
if OUTF.exists():
    _d=pd.read_csv(OUTF,sep="\t")
    rows=_d.to_dict("records")
    DONE=set(zip(_d.regime,_d.representation,_d.model))
    print(f"resuming: {len(DONE)} combos already done",flush=True)
# --- baseline that uses no representation at all
for rname, folds in regimes():
    if (rname,"none_3mer","logreg") in DONE: continue
    oofk=np.full(len(y),np.nan)
    per=[]
    for tr,te in folds:
        vz=TfidfVectorizer(analyzer="char",ngram_range=(3,3),min_df=2,dtype=np.float32)
        Ktr=vz.fit_transform(seqs[tr]);Kte=vz.transform(seqs[te])
        p=LogisticRegression(max_iter=5000,class_weight="balanced").fit(Ktr,y[tr]).predict_proba(Kte)[:,1]
        oofk[te]=p
        if 0<y[te].sum()<len(te):
            per.append((average_precision_score(y[te],p),roc_auc_score(y[te],p),
                        balanced_accuracy_score(y[te],(p>=.5).astype(int))))
    sel = np.isin(np.arange(len(y)),idx_mixed) if rname=="within_mixed" else np.ones(len(y),bool)
    per=np.array(per)
    al,ah=ci(y[sel],oofk[sel],average_precision_score)
    rows.append({"regime":rname,"representation":"none_3mer","model":"logreg",
                 "ap_pooled":round(average_precision_score(y[sel],oofk[sel]),4),"ap_lo":al,"ap_hi":ah,
                 "roc_pooled":round(roc_auc_score(y[sel],oofk[sel]),4),
                 "ap_fold_mean":round(per[:,0].mean(),4),"ap_fold_sd":round(per[:,0].std(ddof=1),4),
                 "roc_fold_mean":round(per[:,1].mean(),4),"roc_fold_sd":round(per[:,1].std(ddof=1),4),
                 "bacc_fold_mean":round(per[:,2].mean(),4)})
    print(f"  [{rname}] none_3mer AP={rows[-1]['ap_pooled']} "
          f"foldAP={rows[-1]['ap_fold_mean']}±{rows[-1]['ap_fold_sd']}", flush=True)
    np.save(W/f"oof_none_3mer_{rname}.npy", oofk)

# --- each representation
for repname, load in REPS.items():
    Xfull = load()
    X = np.ascontiguousarray(Xfull[m])
    print(f"\n{repname}: {X.shape}", flush=True)
    for mdlname, mdl in (("randomforest", RandomForestClassifier(n_estimators=300,random_state=SEED,
                                             n_jobs=2,class_weight="balanced")),
                         ("logreg", LogisticRegression(max_iter=3000,class_weight="balanced"))):
        for rname, folds in regimes():
            if (rname,repname,mdlname) in DONE: continue
            oof=np.full(len(y),np.nan); per=[]
            for tr,te in folds:
                p=clone(mdl).fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
                oof[te]=p
                if 0<y[te].sum()<len(te):
                    per.append((average_precision_score(y[te],p),roc_auc_score(y[te],p),
                                balanced_accuracy_score(y[te],(p>=.5).astype(int))))
            sel = np.isin(np.arange(len(y)),idx_mixed) if rname=="within_mixed" else np.ones(len(y),bool)
            per=np.array(per)
            al,ah=ci(y[sel],oof[sel],average_precision_score)
            rows.append({"regime":rname,"representation":repname,"model":mdlname,
                "ap_pooled":round(average_precision_score(y[sel],oof[sel]),4),"ap_lo":al,"ap_hi":ah,
                "roc_pooled":round(roc_auc_score(y[sel],oof[sel]),4),
                "ap_fold_mean":round(per[:,0].mean(),4),"ap_fold_sd":round(per[:,0].std(ddof=1),4),
                "roc_fold_mean":round(per[:,1].mean(),4),"roc_fold_sd":round(per[:,1].std(ddof=1),4),
                "bacc_fold_mean":round(per[:,2].mean(),4)})
            print(f"  [{rname}] {repname}/{mdlname} AP={rows[-1]['ap_pooled']} "
                  f"foldAP={rows[-1]['ap_fold_mean']}±{rows[-1]['ap_fold_sd']} "
                  f"bACC={rows[-1]['bacc_fold_mean']}", flush=True)
            np.save(W/f"oof_{repname}_{mdlname}_{rname}.npy", oof)
            pd.DataFrame(rows).to_csv(W/"all_embeddings_benchmark.tsv",sep="\t",index=False)
    del X, Xfull; gc.collect()

# --- paired bootstrap of every representation against the 3-mer baseline
print("\n=== paired bootstrap vs 3-mer composition (random_cv) ===", flush=True)
base=np.load(W/"oof_none_3mer_random_cv.npy")
paired=[]
for repname in REPS:
    f=W/f"oof_{repname}_randomforest_random_cv.npy"
    if not f.exists(): continue
    p=np.load(f); r=np.random.default_rng(SEED); d=[]; i=np.arange(len(y))
    for _ in range(NBOOT):
        q=r.choice(i,len(i),replace=True)
        if 0<y[q].sum()<len(q):
            d.append(average_precision_score(y[q],p[q])-average_precision_score(y[q],base[q]))
    d=np.array(d)
    paired.append({"representation":repname,"delta_ap":round(float(d.mean()),5),
                   "lo":round(float(np.percentile(d,2.5)),5),
                   "hi":round(float(np.percentile(d,97.5)),5),
                   "p_two_sided":round(float(2*min((d<=0).mean(),(d>=0).mean())),4)})
    print(json.dumps(paired[-1]), flush=True)
pd.DataFrame(paired).to_csv(W/"paired_vs_3mer.tsv",sep="\t",index=False)
print("\nSaved all_embeddings_benchmark.tsv, paired_vs_3mer.tsv", flush=True)
