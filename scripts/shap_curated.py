import json, numpy as np, pandas as pd, shap
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
W=(_ROOT / "results"); SEED=42
lab=pd.read_parquet(W/"labels.parquet"); X_all=np.load(W/"X.npy")
m=lab.label_func.notna().to_numpy(); lab_c=lab[m].reset_index(drop=True); X=X_all[m]
y=lab_c.label_func.to_numpy().astype(int)
tr,te=train_test_split(np.arange(len(y)),test_size=0.2,random_state=SEED,stratify=y)
rf=RandomForestClassifier(n_estimators=200,random_state=SEED,n_jobs=2,
                          class_weight="balanced").fit(X[tr],y[tr])
from sklearn.metrics import average_precision_score,roc_auc_score
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
p=rf.predict_proba(X[te])[:,1]
print(f"holdout AP={average_precision_score(y[te],p):.4f} ROC={roc_auc_score(y[te],p):.4f} n={len(te)}",flush=True)
ex=shap.TreeExplainer(rf,feature_perturbation="tree_path_dependent")
sv=ex.shap_values(X[te],check_additivity=False)
sv=sv[1] if isinstance(sv,list) else (sv[...,1] if np.asarray(sv).ndim==3 else sv)
sv=np.asarray(sv); print("shap",sv.shape,flush=True)
ma=np.abs(sv).mean(0); o=np.argsort(ma)[::-1]; cum=np.cumsum(ma[o])/ma.sum()
top=pd.DataFrame({"rank":np.arange(1,51),"dimension":o[:50],"mean_abs_shap":ma[o[:50]],
                  "mean_signed_shap":sv[:,o[:50]].mean(0)})
top.to_csv(W/"shap_curated_top50.tsv",sep="\t",index=False,float_format="%.6f")
out={"n_explained":int(len(te)),"top5_dims":o[:5].tolist(),
     "top5_mean_abs_shap":[round(float(v),5) for v in ma[o[:5]]],
     "top10_dims":o[:10].tolist(),"max_mean_abs_shap":round(float(ma.max()),5),
     "sum_mean_abs_shap":round(float(ma.sum()),5),
     "top5_share_pct":round(100*float(ma[o[:5]].sum()/ma.sum()),2),
     "top20_share_pct":round(100*float(ma[o[:20]].sum()/ma.sum()),2),
     "top100_share_pct":round(100*float(ma[o[:100]].sum()/ma.sum()),2),
     "n_dims_for_50pct":int(np.searchsorted(cum,0.50)+1),
     "n_dims_for_90pct":int(np.searchsorted(cum,0.90)+1),
     "paper_dims_rank":{str(d):int(np.flatnonzero(o==d)[0])+1 for d in [710,1116,99,435,985]},
     "paper_dims_mean_abs_shap":{str(d):round(float(ma[d]),5) for d in [710,1116,99,435,985]}}
print(json.dumps(out,indent=2))
(W/"shap_curated_stats.json").write_text(json.dumps(out,indent=2))
print(top.head(10).to_string(index=False,float_format=lambda v:f"{v:.5f}"))
