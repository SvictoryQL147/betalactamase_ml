import sys, gc, numpy as np, pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, accuracy_score, balanced_accuracy_score)
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
W=(_ROOT / "results"); SEED, NBOOT = 42, 500
OUT = W/"benchmark_full.tsv"
SPLIT = sys.argv[1]
X = np.load(W/"X.npy", mmap_mode="r")
lab = pd.read_parquet(W/"splits.parquet")
seqs = lab.seq.astype(str).to_numpy(); y = lab.label_v2.to_numpy().astype(int)
s = lab[SPLIT].to_numpy(); tr=np.flatnonzero(s=="train"); te=np.flatnonzero(s=="test")
yt=y[te]
print(f"{SPLIT}: train={len(tr)} test={len(te)} pos={int(yt.sum())} "
      f"prev={yt.mean():.4f} allneg_acc={1-yt.mean():.5f}", flush=True)
def ci(a,b,fn,nb=NBOOT):
    r=np.random.default_rng(SEED); o=[]; i=np.arange(len(a))
    for _ in range(nb):
        q=r.choice(i,len(i),replace=True)
        if 0<a[q].sum()<len(q):
            try:o.append(fn(a[q],b[q]))
            except Exception:pass
    return (round(float(np.percentile(o,2.5)),4),round(float(np.percentile(o,97.5)),4)) if o else (None,None)
def emit(model,yp,yhat):
    al,ah=ci(yt,yp,average_precision_score); rl,rh=ci(yt,yp,roc_auc_score)
    row={"split":SPLIT,"model":model,"n_test":len(yt),"n_pos":int(yt.sum()),
         "prevalence":round(float(yt.mean()),4),
         "avg_precision":round(average_precision_score(yt,yp),4),"ap_lo":al,"ap_hi":ah,
         "roc_auc":round(roc_auc_score(yt,yp),4),"roc_lo":rl,"roc_hi":rh,
         "accuracy":round(accuracy_score(yt,yhat),5),
         "balanced_accuracy":round(balanced_accuracy_score(yt,yhat),4),
         "precision":round(precision_score(yt,yhat,zero_division=0),4),
         "recall":round(recall_score(yt,yhat,zero_division=0),4),
         "f1":round(f1_score(yt,yhat,zero_division=0),4),
         "tp":int(((yhat==1)&(yt==1)).sum()),"fp":int(((yhat==1)&(yt==0)).sum()),
         "fn":int(((yhat==0)&(yt==1)).sum()),"tn":int(((yhat==0)&(yt==0)).sum())}
    pd.DataFrame([row]).to_csv(OUT,sep="\t",index=False,mode="a",header=not OUT.exists())
    print(f"  {model:20s} AP={row['avg_precision']} ({al}-{ah}) ROC={row['roc_auc']} "
          f"bACC={row['balanced_accuracy']} P={row['precision']} R={row['recall']}", flush=True)
d=DummyClassifier(strategy="stratified",random_state=SEED).fit(np.zeros((len(tr),1)),y[tr])
emit("stratified_dummy",d.predict_proba(np.zeros((len(te),1)))[:,1],d.predict(np.zeros((len(te),1))))
vz=TfidfVectorizer(analyzer="char",ngram_range=(3,3),min_df=3,dtype=np.float32)
Ktr=vz.fit_transform(seqs[tr]);Kte=vz.transform(seqs[te])
m=LogisticRegression(max_iter=2000,class_weight="balanced").fit(Ktr,y[tr])
emit("kmer_logreg",m.predict_proba(Kte)[:,1],m.predict(Kte));del m
m=KNeighborsClassifier(n_neighbors=1,metric="cosine",n_jobs=1).fit(Ktr,y[tr])
emit("kmer_1nn",m.predict_proba(Kte)[:,1],m.predict(Kte));del m,Ktr,Kte,vz;gc.collect()
Xtr=np.ascontiguousarray(X[tr]);Xte=np.ascontiguousarray(X[te])
m=RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=1,class_weight="balanced").fit(Xtr,y[tr])
emit("esm2_randomforest",m.predict_proba(Xte)[:,1],m.predict(Xte));del m;gc.collect()
m=LogisticRegression(max_iter=600,class_weight="balanced").fit(Xtr,y[tr])
emit("esm2_logreg",m.predict_proba(Xte)[:,1],m.predict(Xte))
print("DONE",flush=True)
