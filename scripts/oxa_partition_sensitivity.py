"""How much does the OXA cluster-held-out estimate depend on the fold assignment?

The regime holds out whole 90%-identity clusters within OXA. Only 35 of the 699
OXA sequences are negative and they sit in 9 of the 39 clusters, three of which
hold 28 of them. A 5-fold cluster-disjoint split therefore concentrates most of
the discriminable signal in one or two folds, and the pooled estimate depends on
which fold receives them.

This repeats the evaluation over many random cluster-to-fold assignments and
reports the distribution of the pooled ROC-AUC, in place of a point estimate.

    python oxa_partition_sensitivity.py [n_partitions]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

HERE = Path(__file__).resolve().parent
SEED, NTREES = 42, 500
N_PART = int(sys.argv[1]) if len(sys.argv) > 1 else 20
REPS = {"none_3mer": None, "esm2_650m": "X_esm2_650m.npy"}

lab = pd.read_parquet(HERE / "labels.parquet")
wf = pd.read_parquet(HERE / "curated_wf.parquet")
cur = lab[lab.label_func.notna()].reset_index(drop=True)
y = cur.label_func.to_numpy().astype(int)
seqs = cur.seq.astype(str).to_numpy()
fam = cur.fam2.to_numpy()
wfc = wf.wf_cluster.to_numpy()
oxa = np.flatnonzero(fam == "OXA")
clusters = np.unique(wfc[oxa])
print(f"OXA: {len(oxa)} sequences, {int(y[oxa].sum())} positive, "
      f"{int((y[oxa]==0).sum())} negative, {len(clusters)} clusters", flush=True)

rows = []
for rep, path in REPS.items():
    X = None if path is None else np.ascontiguousarray(
        np.load(HERE / path, mmap_mode="r")[lab.label_func.notna().to_numpy()])
    mdl = RandomForestClassifier(n_estimators=NTREES, random_state=SEED,
                                 n_jobs=-1, class_weight="balanced")
    for p in range(N_PART):
        rng = np.random.default_rng(1000 + p)
        # assign whole clusters to 5 folds at random
        order = rng.permutation(len(clusters))
        fold_of = {clusters[c]: i % 5 for i, c in enumerate(order)}
        folds = np.array([fold_of[c] for c in wfc[oxa]])
        oof = np.full(len(y), np.nan)
        for k in range(5):
            te = oxa[folds == k]
            if len(te) == 0:
                continue
            tr = np.setdiff1d(np.arange(len(y)), te)
            if X is None:
                vz = TfidfVectorizer(analyzer="char", ngram_range=(3, 3),
                                     min_df=2, dtype=np.float32)
                A, B = vz.fit_transform(seqs[tr]), vz.transform(seqs[te])
            else:
                A, B = X[tr], X[te]
            oof[te] = clone(mdl).fit(A, y[tr]).predict_proba(B)[:, 1]
        s = oxa[~np.isnan(oof[oxa])]
        yy, pp = y[s], oof[s]
        if not (0 < yy.sum() < len(yy)):
            continue
        rows.append({"representation": rep, "partition": p,
                     "roc": round(roc_auc_score(yy, pp), 4),
                     "bacc": round(balanced_accuracy_score(yy, (pp >= .5).astype(int)), 4)})
        print(f"  {rep:11s} partition {p:2d}: ROC={rows[-1]['roc']:.4f} "
              f"bacc={rows[-1]['bacc']:.4f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(HERE / "oxa_partition_sensitivity.tsv", sep="\t", index=False)
summary = {}
for rep, d in df.groupby("representation"):
    summary[rep] = {"n_partitions": len(d),
                    "roc_min": float(d.roc.min()), "roc_max": float(d.roc.max()),
                    "roc_median": float(d.roc.median()),
                    "roc_iqr": [float(d.roc.quantile(.25)), float(d.roc.quantile(.75))],
                    "bacc_min": float(d.bacc.min()), "bacc_max": float(d.bacc.max()),
                    "bacc_median": float(d.bacc.median())}
(HERE / "oxa_partition_sensitivity.json").write_text(json.dumps(summary, indent=2))
print("\n" + json.dumps(summary, indent=2))
