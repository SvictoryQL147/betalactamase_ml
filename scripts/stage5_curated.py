"""Primary analysis on the curated-function label set (non-circular)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, accuracy_score, matthews_corrcoef)
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
W = (_ROOT / "results"); SEED, NBOOT = 42, 2000
rng = np.random.default_rng(SEED)

lab = pd.read_parquet(W/"labels.parquet")
X_all = np.load(W/"X.npy")
m = lab.label_func.notna().to_numpy()
lab_c = lab[m].reset_index(drop=True)
X = X_all[m]
y = lab_c.label_func.to_numpy().astype(int)
seqs = lab_c.seq.astype(str).to_numpy()
fam = lab_c.fam2.to_numpy()
rule = lab_c.label_v2.to_numpy().astype(int)   # the hand-written family rule
print(f"n={len(y)} pos={y.sum()} ({100*y.mean():.1f}%) families={len(set(fam))}")

def ci(yt, ys, fn, nb=NBOOT, seed=SEED):
    r = np.random.default_rng(seed); out=[]; i=np.arange(len(yt))
    for _ in range(nb):
        b = r.choice(i, len(i), replace=True)
        if 0 < yt[b].sum() < len(b):
            try: out.append(fn(yt[b], ys[b]))
            except Exception: pass
    return (round(float(np.percentile(out,2.5)),4), round(float(np.percentile(out,97.5)),4)) if out else (np.nan,np.nan)

def score(regime, model, yt, yp, yhat):
    ap_lo, ap_hi = ci(yt, yp, average_precision_score)
    rc_lo, rc_hi = ci(yt, yp, roc_auc_score)
    f_lo, f_hi = ci(yt, yhat, f1_score)
    return {"regime":regime,"model":model,"n":len(yt),"n_pos":int(yt.sum()),
            "prevalence":round(float(yt.mean()),4),
            "avg_precision":round(average_precision_score(yt,yp),4),"ap_lo":ap_lo,"ap_hi":ap_hi,
            "roc_auc":round(roc_auc_score(yt,yp),4),"roc_lo":rc_lo,"roc_hi":rc_hi,
            "accuracy":round(accuracy_score(yt,yhat),4),
            "precision":round(precision_score(yt,yhat,zero_division=0),4),
            "recall":round(recall_score(yt,yhat,zero_division=0),4),
            "f1":round(f1_score(yt,yhat,zero_division=0),4),"f1_lo":f_lo,"f1_hi":f_hi,
            "mcc":round(matthews_corrcoef(yt,yhat),4),
            "tp":int(((yhat==1)&(yt==1)).sum()),"fp":int(((yhat==1)&(yt==0)).sum()),
            "fn":int(((yhat==0)&(yt==1)).sum()),"tn":int(((yhat==0)&(yt==0)).sum())}

def models():
    return {
      "esm2_randomforest": ("emb", RandomForestClassifier(n_estimators=500, random_state=SEED,
                                   n_jobs=-1, class_weight="balanced")),
      "esm2_logreg": ("emb", LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)),
      "kmer_logreg": ("kmer", LogisticRegression(max_iter=5000, class_weight="balanced")),
      "kmer_1nn":    ("kmer", KNeighborsClassifier(n_neighbors=1, metric="cosine", n_jobs=-1)),
    }

def oof(splitter_folds):
    """Return pooled out-of-fold probabilities per model."""
    preds = {k: np.full(len(y), np.nan) for k in models()}
    for tr, te in splitter_folds:
        vz = TfidfVectorizer(analyzer="char", ngram_range=(3,3), min_df=2, dtype=np.float32)
        Ktr = vz.fit_transform(seqs[tr]); Kte = vz.transform(seqs[te])
        for name, (kind, mdl) in models().items():
            A, B = (X[tr], X[te]) if kind=="emb" else (Ktr, Kte)
            from sklearn.base import clone
            mm = clone(mdl).fit(A, y[tr])
            preds[name][te] = mm.predict_proba(B)[:,1]
    return preds

rows = []

# ---- regime 1: random stratified 5-fold CV (optimistic bound)
print("\n=== regime 1: random 5-fold CV ===")
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
folds = list(skf.split(X, y))
p1 = oof(folds)
rows.append(score("random_cv","family_name_rule",y,rule.astype(float),rule))
for k,v in p1.items():
    rows.append(score("random_cv",k,y,v,(v>=0.5).astype(int)))
    print(f"  {k:20s} AP={rows[-1]['avg_precision']} ROC={rows[-1]['roc_auc']} F1={rows[-1]['f1']}")
print(f"  family_name_rule     acc={rows[0]['accuracy']} F1={rows[0]['f1']} MCC={rows[0]['mcc']}")

# ---- regime 2: family-held-out (GroupKFold on family)
print("\n=== regime 2: family-held-out 5-fold ===")
gkf = GroupKFold(5)
folds2 = list(gkf.split(X, y, groups=fam))
for i,(tr,te) in enumerate(folds2):
    print(f"  fold {i}: train={len(tr)} test={len(te)} test_pos={int(y[te].sum())} "
          f"test_families={len(set(fam[te]))}")
p2 = oof(folds2)
rows.append(score("family_heldout","family_name_rule",y,rule.astype(float),rule))
for k,v in p2.items():
    rows.append(score("family_heldout",k,y,v,(v>=0.5).astype(int)))
    print(f"  {k:20s} AP={rows[-1]['avg_precision']} ROC={rows[-1]['roc_auc']} F1={rows[-1]['f1']}")

# ---- regime 3: within mixed families (the clinically relevant case)
print("\n=== regime 3: within mixed families ===")
g = pd.DataFrame({"fam":fam,"y":y}).groupby("fam").y.agg(['size','sum'])
mixed = g[(g['sum']>0)&(g['sum']<g['size'])].index.tolist()
print(f"  mixed families: {mixed}")
mask_mixed = np.isin(fam, mixed)
# CV only within mixed-family members; train on everything else plus other folds
folds3 = []
idx_mixed = np.flatnonzero(mask_mixed)
skf3 = StratifiedKFold(5, shuffle=True, random_state=SEED)
for tr_m, te_m in skf3.split(idx_mixed, y[idx_mixed]):
    te = idx_mixed[te_m]
    tr = np.setdiff1d(np.arange(len(y)), te)
    folds3.append((tr, te))
p3 = oof(folds3)
sel = mask_mixed
rows.append(score("within_mixed_family","family_name_rule",y[sel],rule[sel].astype(float),rule[sel]))
print(f"  family_name_rule     acc={rows[-1]['accuracy']} F1={rows[-1]['f1']} MCC={rows[-1]['mcc']}")
for k,v in p3.items():
    vv = v[sel]
    rows.append(score("within_mixed_family",k,y[sel],vv,(vv>=0.5).astype(int)))
    print(f"  {k:20s} AP={rows[-1]['avg_precision']} ROC={rows[-1]['roc_auc']} F1={rows[-1]['f1']}")

# per-family breakdown for the best model in regime 3
best = p3["esm2_randomforest"]
per = []
for f in mixed:
    s = fam == f
    yy, pp = y[s], best[s]
    if np.isnan(pp).all(): continue
    per.append({"family":f,"n":int(s.sum()),"n_pos":int(yy.sum()),
                "esm_rf_accuracy":round(accuracy_score(yy,(pp>=0.5).astype(int)),4),
                "esm_rf_roc_auc":round(roc_auc_score(yy,pp),4) if 0<yy.sum()<len(yy) else None,
                "rule_accuracy":round(accuracy_score(yy,rule[s]),4)})
pd.DataFrame(per).to_csv(W/"curated_mixed_family_breakdown.tsv", sep="\t", index=False)
print("\nper mixed family (ESM-2 RF vs the rule):")
print(pd.DataFrame(per).to_string(index=False))

res = pd.DataFrame(rows)
res.to_csv(W/"curated_benchmark.tsv", sep="\t", index=False)
(W/"curated_meta.json").write_text(json.dumps({
    "n":int(len(y)),"n_pos":int(y.sum()),"prevalence":round(float(y.mean()),4),
    "n_families":int(len(set(fam))),"mixed_families":mixed,
    "n_in_mixed":int(mask_mixed.sum()),
    "rule_overall_accuracy":round(float((rule==y).mean()),4)}, indent=2))
print("\nSaved curated_benchmark.tsv, curated_mixed_family_breakdown.tsv, curated_meta.json")
