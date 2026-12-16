"""Sensitivity: restrict to sequences where BLDB's two curated fields agree.

The 12 disagreements matter disproportionately: 10 are GES variants and one is
SHV-38, the single curated SHV positive on which the SHV result rests.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             accuracy_score, balanced_accuracy_score)
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
W=(_ROOT / "results"); SEED,NBOOT=42,2000
lab=pd.read_parquet(W/"labels.parquet"); X_all=np.load(W/"X.npy")

both = lab.label_func.notna() & lab.label_bj.notna()
disc = both & (lab.label_func != lab.label_bj)
print(f"curated(functional_info): {int(lab.label_func.notna().sum())}")
print(f"Bush-Jacoby labelled:     {int(lab.label_bj.notna().sum())}")
print(f"overlap: {int(both.sum())}  discordant: {int(disc.sum())}")
print("\ndiscordant entries:")
d=lab[disc]
print(d[["protein_name","functional_info","label_func","label_bj","fam2"]].to_string(index=False))
print("\ndiscordant by family:")
print(d.fam2.value_counts().to_string())

# Label set A: functional_info, excluding discordant sequences
keep = lab.label_func.notna() & ~disc
print(f"\nconcordant-restricted set: {int(keep.sum())} "
      f"(dropped {int(lab.label_func.notna().sum()-keep.sum())})")

def evaluate(mask, label_col, tag):
    idx=np.flatnonzero(mask.to_numpy())
    X=X_all[idx]; y=lab.loc[mask,label_col].to_numpy().astype(int)
    fam=lab.loc[mask,"fam2"].to_numpy(); seqs=lab.loc[mask,"seq"].astype(str).to_numpy()
    g=pd.DataFrame({"f":fam,"y":y}).groupby("f").y.agg(['size','sum'])
    mixed=g[(g['sum']>0)&(g['sum']<g['size'])].index.tolist()
    im=np.flatnonzero(np.isin(fam,mixed))
    print(f"\n--- {tag}: n={len(y)} pos={y.sum()} ({100*y.mean():.1f}%) "
          f"mixed families={mixed} ---")
    folds=[]
    for _,te_m in StratifiedKFold(5,shuffle=True,random_state=SEED).split(im,y[im]):
        te=im[te_m]; folds.append((np.setdiff1d(np.arange(len(y)),te),te))
    oof_rf=np.full(len(y),np.nan); oof_k=np.full(len(y),np.nan)
    for tr,te in folds:
        oof_rf[te]=RandomForestClassifier(n_estimators=300,random_state=SEED,n_jobs=2,
                    class_weight="balanced").fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
        vz=TfidfVectorizer(analyzer="char",ngram_range=(3,3),min_df=2,dtype=np.float32)
        Ktr=vz.fit_transform(seqs[tr]);Kte=vz.transform(seqs[te])
        oof_k[te]=LogisticRegression(max_iter=5000,class_weight="balanced")\
                    .fit(Ktr,y[tr]).predict_proba(Kte)[:,1]
    out=[]
    for f in mixed:
        s=fam==f; yy=y[s]
        if not (0<yy.sum()<len(yy)): 
            out.append({"set":tag,"family":f,"n":int(s.sum()),"n_pos":int(yy.sum()),
                        "note":"single-class after restriction"}); continue
        def rci(p):
            r=np.random.default_rng(SEED); o=[]; i=np.arange(len(yy))
            for _ in range(NBOOT):
                q=r.choice(i,len(i),replace=True)
                if 0<yy[q].sum()<len(q): o.append(roc_auc_score(yy[q],p[q]))
            return (round(float(np.percentile(o,2.5)),3),round(float(np.percentile(o,97.5)),3)) if o else (None,None)
        lo,hi=rci(oof_rf[s]); klo,khi=rci(oof_k[s])
        out.append({"set":tag,"family":f,"n":int(s.sum()),"n_pos":int(yy.sum()),
          "prevalence":round(float(yy.mean()),3),
          "majority_acc":round(float(max(yy.mean(),1-yy.mean())),4),
          "esm_rf_roc":round(roc_auc_score(yy,oof_rf[s]),4),"esm_rf_ci":f"{lo}-{hi}",
          "esm_rf_acc":round(accuracy_score(yy,(oof_rf[s]>=.5).astype(int)),4),
          "kmer_roc":round(roc_auc_score(yy,oof_k[s]),4),"kmer_ci":f"{klo}-{khi}"})
    df=pd.DataFrame(out); print(df.to_string(index=False))
    return df

a=evaluate(lab.label_func.notna(), "label_func", "all_curated")
b=evaluate(keep, "label_func", "concordant_only")
c=evaluate(lab.label_bj.notna(), "label_bj", "bush_jacoby")
res=pd.concat([a,b,c],ignore_index=True)
res.to_csv(W/"concordance_sensitivity.tsv",sep="\t",index=False)
(W/"concordance_stats.json").write_text(json.dumps({
  "overlap":int(both.sum()),"discordant":int(disc.sum()),
  "agreement_pct":round(100*float((lab.loc[both,'label_func']==lab.loc[both,'label_bj']).mean()),1),
  "discordant_families":d.fam2.value_counts().to_dict(),
  "concordant_n":int(keep.sum())},indent=2))
print("\nSaved concordance_sensitivity.tsv, concordance_stats.json")
