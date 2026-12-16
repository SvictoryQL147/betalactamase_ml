"""Within-family identity clusters, for the leakage check on the within-family
experiment. Calibrates a k-mer cosine threshold against Needleman-Wunsch
identity at 90%, then single-linkage clusters each family separately."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from Bio import Align
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
W=(_ROOT / "results"); SEED=42; TARGET=0.90
rng=np.random.default_rng(SEED)

lab=pd.read_parquet(W/"labels.parquet")
cur=lab[lab.label_func.notna()].reset_index(drop=True)
g=cur.groupby("fam2").label_func.agg(['size','sum'])
mixed=g[(g['sum']>0)&(g['sum']<g['size'])].index.tolist()
print("mixed families:",mixed,flush=True)

aligner=Align.PairwiseAligner(mode="global",match_score=1,mismatch_score=0,
                              open_gap_score=-1,extend_gap_score=-0.5)
def ident(a,b):
    try: aln=aligner.align(a,b)[0]
    except Exception: return 0.0
    sa,sb=str(aln[0]),str(aln[1])
    m=sum(1 for p,q in zip(sa,sb) if p==q and p!="-")
    return m/max(1,min(len(a),len(b)))

# calibrate on pairs drawn from within the mixed families
cal=[]
for f in mixed:
    s=cur[cur.fam2==f].seq.astype(str).to_numpy()
    if len(s)<3: continue
    vec=TfidfVectorizer(analyzer="char",ngram_range=(4,4),min_df=1,dtype=np.float32)
    Xk=vec.fit_transform(s); S=cosine_similarity(Xk)
    iu=np.triu_indices(len(s),1)
    pick=rng.choice(len(iu[0]),size=min(400,len(iu[0])),replace=False)
    for p in pick:
        i,j=iu[0][p],iu[1][p]
        cal.append((float(S[i,j]),ident(s[i],s[j])))
cal=np.array(cal)
print(f"calibration pairs: {len(cal)}",flush=True)
best=None;thr=0.9
for t in np.arange(0.50,0.995,0.005):
    pred=cal[:,0]>=t; true=cal[:,1]>=TARGET
    tp=int((pred&true).sum());fp=int((pred&~true).sum());fn=int((~pred&true).sum())
    f1=2*tp/max(1,2*tp+fp+fn)
    if best is None or f1>best: best,thr=f1,float(t)
pred=cal[:,0]>=thr; true=cal[:,1]>=TARGET
tp=int((pred&true).sum());fp=int((pred&~true).sum());fn=int((~pred&true).sum())
calib={"target_identity":TARGET,"threshold":round(thr,3),"f1":round(best,3),
       "precision":round(tp/max(1,tp+fp),3),"recall":round(tp/max(1,tp+fn),3),
       "n_pairs":int(len(cal)),
       "spearman":round(float(pd.Series(cal[:,0]).corr(pd.Series(cal[:,1]),method="spearman")),3)}
print("calibration:",json.dumps(calib),flush=True)

# cluster within each family
cur["wf_cluster"]=pd.Series([""]*len(cur), dtype="object")
rows=[]
for f in cur.fam2.unique():
    idx=np.flatnonzero((cur.fam2==f).to_numpy())
    s=cur.seq.astype(str).to_numpy()[idx]
    if len(idx)==1:
        cur.loc[idx,"wf_cluster"]=f"{f}_0"; rows.append({"family":f,"n":1,"clusters":1}); continue
    vec=TfidfVectorizer(analyzer="char",ngram_range=(4,4),min_df=1,dtype=np.float32)
    Xk=vec.fit_transform(s); S=cosine_similarity(Xk)
    A=(S>=thr).astype(int); np.fill_diagonal(A,1)
    n,labels=connected_components(coo_matrix(A),directed=False)
    cur.loc[idx,"wf_cluster"]=[f"{f}_{c}" for c in labels]
    if f in mixed:
        sizes=pd.Series(labels).value_counts()
        pos=cur.label_func.to_numpy()[idx]
        mixed_cl=sum(1 for c in set(labels)
                     if 0<pos[labels==c].sum()<len(pos[labels==c]))
        rows.append({"family":f,"n":len(idx),"clusters":int(n),
                     "largest_cluster":int(sizes.iloc[0]),
                     "singletons":int((sizes==1).sum()),
                     "clusters_containing_both_classes":mixed_cl})
print("\nwithin-family clustering (mixed families):",flush=True)
print(pd.DataFrame(rows).to_string(index=False))
cur[["seq","fam2","label_func","label_bj","label_v2","wf_cluster"]].to_parquet(W/"curated_wf.parquet",index=False)
(W/"wf_cluster_stats.json").write_text(json.dumps({"calibration":calib,"families":rows},indent=2))
print("\nSaved curated_wf.parquet, wf_cluster_stats.json",flush=True)
