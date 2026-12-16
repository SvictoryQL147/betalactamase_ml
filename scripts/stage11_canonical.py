"""CANONICAL analysis. One configuration for every number in the paper.

  Random forest : n_estimators=500, class_weight='balanced', random_state=42
  Logistic reg  : max_iter=5000, class_weight='balanced'
  Cross-val     : 5-fold, shuffle, random_state=42
  Bootstrap     : 2000 resamples, sequence-level AND cluster-level

Regimes:
  1 random_cv              StratifiedKFold over the curated set
  2 family_heldout         StratifiedGroupKFold by family
  3 within_mixed           folds drawn from mixed-family members only
  4 oxa_cluster_heldout    OXA only, folds are whole 90%-identity clusters
                           (KPC/SHV/GES form one cluster each, so no
                            cluster-disjoint split exists for them)

Usage: python stage11_canonical.py <representation>
"""
import json, sys, gc
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GroupKFold
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             balanced_accuracy_score, accuracy_score)
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
W=(_ROOT / "results"); U=(_ROOT / "data")
SEED, NBOOT, NTREES = 42, 2000, 500
REP = sys.argv[1]
OUT = W/"canonical.tsv"

lab=pd.read_parquet(W/"labels.parquet")
wf=pd.read_parquet(W/"curated_wf.parquet")
m=lab.label_func.notna().to_numpy()
cur=lab[m].reset_index(drop=True)
assert len(cur)==len(wf)
y=cur.label_func.to_numpy().astype(int); seqs=cur.seq.astype(str).to_numpy()
fam=cur.fam2.to_numpy(); wfc=wf.wf_cluster.to_numpy()

REPS={"none_3mer":None,
      "esm2_650m":W/"X.npy","esm1b":U/"emb_esm1b.npy","esm2_3b":U/"emb_esm2_3b.npy",
      "carp":U/"emb_carp.npy","t5xlu50":U/"emb_t5xlu50.npy"}
if REP not in REPS: raise SystemExit(f"unknown rep {REP}; choose from {list(REPS)}")
X = None if REP=="none_3mer" else np.ascontiguousarray(np.load(REPS[REP],mmap_mode="r")[m])
print(f"{REP}: {'3-mer (sparse, per fold)' if X is None else X.shape}  n={len(y)} pos={y.sum()}",flush=True)

g=pd.DataFrame({"f":fam,"y":y}).groupby("f").y.agg(['size','sum'])
mixed=g[(g['sum']>0)&(g['sum']<g['size'])].index.tolist()
idx_mixed=np.flatnonzero(np.isin(fam,mixed))
oxa=np.flatnonzero(fam=="OXA")

def regimes():
    yield "random_cv", list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(np.zeros(len(y)),y)), np.ones(len(y),bool), fam
    yield "family_heldout", list(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(np.zeros(len(y)),y,groups=fam)), np.ones(len(y),bool), fam
    f3=[]
    for _,te_m in StratifiedKFold(5,shuffle=True,random_state=SEED).split(idx_mixed,y[idx_mixed]):
        te=idx_mixed[te_m]; f3.append((np.setdiff1d(np.arange(len(y)),te),te))
    sel3=np.zeros(len(y),bool); sel3[idx_mixed]=True
    yield "within_mixed", f3, sel3, wfc
    # OXA, whole 90%-identity clusters held out
    f4=[]
    for _,te_o in GroupKFold(5).split(oxa,y[oxa],groups=wfc[oxa]):
        te=oxa[te_o]; f4.append((np.setdiff1d(np.arange(len(y)),te),te))
    sel4=np.zeros(len(y),bool); sel4[oxa]=True
    yield "oxa_cluster_heldout", f4, sel4, wfc

def boot_seq(yt,ys,fn,nb=NBOOT,seed=SEED):
    r=np.random.default_rng(seed); o=[]; i=np.arange(len(yt))
    for _ in range(nb):
        q=r.choice(i,len(i),replace=True)
        if 0<yt[q].sum()<len(q):
            try:o.append(fn(yt[q],ys[q]))
            except Exception:pass
    return o

def boot_grp(yt,ys,groups,fn,nb=NBOOT,seed=SEED):
    """Cluster-aware bootstrap: resample whole groups with replacement."""
    r=np.random.default_rng(seed); o=[]
    uniq=np.unique(groups); members={u:np.flatnonzero(groups==u) for u in uniq}
    for _ in range(nb):
        pick=r.choice(uniq,len(uniq),replace=True)
        q=np.concatenate([members[p] for p in pick])
        if 0<yt[q].sum()<len(q):
            try:o.append(fn(yt[q],ys[q]))
            except Exception:pass
    return o

def pct(o):
    return (round(float(np.percentile(o,2.5)),4),round(float(np.percentile(o,97.5)),4)) if o else (None,None)

MODELS={"randomforest":RandomForestClassifier(n_estimators=NTREES,random_state=SEED,
                        n_jobs=2,class_weight="balanced"),
        "logreg":LogisticRegression(max_iter=5000,class_weight="balanced")}

rows=[]
for rname,folds,sel,grp in regimes():
    for mdlname,mdl in MODELS.items():
        oof=np.full(len(y),np.nan); per=[]
        for tr,te in folds:
            if X is None:
                vz=TfidfVectorizer(analyzer="char",ngram_range=(3,3),min_df=2,dtype=np.float32)
                A=vz.fit_transform(seqs[tr]); B=vz.transform(seqs[te])
            else:
                A,B=X[tr],X[te]
            p=clone(mdl).fit(A,y[tr]).predict_proba(B)[:,1]
            oof[te]=p
            if 0<y[te].sum()<len(te):
                per.append((average_precision_score(y[te],p),roc_auc_score(y[te],p),
                            balanced_accuracy_score(y[te],(p>=.5).astype(int))))
        per=np.array(per)
        ys_,yt_=oof[sel],y[sel]
        ok=~np.isnan(ys_); ys_,yt_,grp_=ys_[ok],yt_[ok],grp[sel][ok]
        ap_lo,ap_hi=pct(boot_seq(yt_,ys_,average_precision_score))
        rc_lo,rc_hi=pct(boot_seq(yt_,ys_,roc_auc_score))
        gap_lo,gap_hi=pct(boot_grp(yt_,ys_,grp_,average_precision_score))
        grc_lo,grc_hi=pct(boot_grp(yt_,ys_,grp_,roc_auc_score))
        rows.append({"regime":rname,"representation":REP,"model":mdlname,
          "n":int(len(yt_)),"n_pos":int(yt_.sum()),"prevalence":round(float(yt_.mean()),4),
          "ap":round(average_precision_score(yt_,ys_),4),"ap_lo":ap_lo,"ap_hi":ap_hi,
          "ap_lo_cluster":gap_lo,"ap_hi_cluster":gap_hi,
          "roc":round(roc_auc_score(yt_,ys_),4),"roc_lo":rc_lo,"roc_hi":rc_hi,
          "roc_lo_cluster":grc_lo,"roc_hi_cluster":grc_hi,
          "ap_fold_mean":round(per[:,0].mean(),4),"ap_fold_sd":round(per[:,0].std(ddof=1),4),
          "roc_fold_mean":round(per[:,1].mean(),4),"roc_fold_sd":round(per[:,1].std(ddof=1),4),
          "bacc_fold_mean":round(per[:,2].mean(),4),
          "majority_acc":round(float(max(yt_.mean(),1-yt_.mean())),4),
          "accuracy":round(accuracy_score(yt_,(ys_>=.5).astype(int)),4),
          "n_trees":NTREES,"n_boot":NBOOT})
        print(f"  [{rname}] {mdlname}: AP={rows[-1]['ap']} seqCI={ap_lo}-{ap_hi} "
              f"clustCI={gap_lo}-{gap_hi} ROC={rows[-1]['roc']} "
              f"foldAP={rows[-1]['ap_fold_mean']}±{rows[-1]['ap_fold_sd']}",flush=True)
        np.save(W/f"oofC_{REP}_{mdlname}_{rname}.npy",oof)
        pd.DataFrame(rows).to_csv(W/f"canonical_{REP}.tsv",sep="\t",index=False)

        # per-family detail for the within-family regimes
        if rname in ("within_mixed","oxa_cluster_heldout"):
            det=[]
            fams = mixed if rname=="within_mixed" else ["OXA"]
            for f in fams:
                s=(fam==f)&sel&~np.isnan(oof)
                yy=y[s]; pp=oof[s]
                if not (0<yy.sum()<len(yy)): continue
                lo,hi=pct(boot_seq(yy,pp,roc_auc_score))
                clo,chi=pct(boot_grp(yy,pp,wfc[s],roc_auc_score))
                det.append({"regime":rname,"representation":REP,"model":mdlname,"family":f,
                  "n":int(s.sum()),"n_pos":int(yy.sum()),"prevalence":round(float(yy.mean()),3),
                  "majority_acc":round(float(max(yy.mean(),1-yy.mean())),4),
                  "accuracy":round(accuracy_score(yy,(pp>=.5).astype(int)),4),
                  "roc":round(roc_auc_score(yy,pp),4),"roc_lo":lo,"roc_hi":hi,
                  "roc_lo_cluster":clo,"roc_hi_cluster":chi,
                  "bacc":round(balanced_accuracy_score(yy,(pp>=.5).astype(int)),4)})
            if det:
                pd.DataFrame(det).to_csv(W/f"canonical_detail_{REP}_{rname}_{mdlname}.tsv",
                                         sep="\t",index=False)
                print(pd.DataFrame(det)[["family","n","n_pos","roc","roc_lo","roc_hi",
                                         "roc_lo_cluster","roc_hi_cluster","accuracy",
                                         "majority_acc"]].to_string(index=False),flush=True)
print("DONE",flush=True)
