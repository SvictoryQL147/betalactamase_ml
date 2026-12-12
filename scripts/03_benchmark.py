"""
03_benchmark.py
---------------
Evaluate the ESM-2 + Random Forest model against baselines, on all three
splits, with precision-recall metrics and bootstrap confidence intervals.

Four things this fixes in the current manuscript:

1. NO BASELINE. "ROC-AUC 0.994" is only meaningful next to something. If
   k-mer logistic regression or a nearest-neighbour identity lookup scores
   0.99 too, then ESM-2 is not doing the work and the paper's framing has to
   change. A reviewer will ask for exactly this.

2. ROC-AUC ON A 4% POSITIVE CLASS. ROC-AUC is optimistic under heavy
   imbalance because the huge negative class makes the false-positive rate
   look tiny. Average precision (PR-AUC) is the honest headline here, and
   with a 4% base rate a random classifier sits at AP = 0.04, not 0.5.

3. NO UNCERTAINTY. A single deterministic split gives one number with no
   interval. The current text says confidence intervals were "not estimated";
   they are cheap -- bootstrap the test set.

4. "THE MODEL WAS SELECTED BASED ON VALIDATION ROC-AUC." No selection
   happens anywhere in the code: one model, one configuration. Either tune
   something on the validation set or drop the sentence. This script tunes
   nothing, so the sentence should go.

Run:  python scripts/03_benchmark.py
Out:  results/benchmark.tsv, results/benchmark_report.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
N_BOOT = 1000
Path("results").mkdir(parents=True, exist_ok=True)

EMB = "esm2_650m"

print("Loading ...")
tbl = pq.ParquetFile("data/bldb_labelled.parquet").read(columns=[EMB, "seq", "carbapenemase"])
data = tbl.to_pandas()
X_emb = np.stack(data[EMB].values).astype(np.float32)
seqs = data["seq"].astype(str).to_numpy()
y = data["carbapenemase"].to_numpy()

splits = pd.read_parquet("results/splits.parquet")
assert len(splits) == len(data), "splits.parquet is out of step with the labelled data"

print(f"X={X_emb.shape}  positives={y.sum()} ({100*y.mean():.2f}%)")


def bootstrap_ci(y_true, y_score, fn, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    idx = np.arange(len(y_true))
    for _ in range(n):
        b = rng.choice(idx, size=len(idx), replace=True)
        if y_true[b].sum() == 0 or y_true[b].sum() == len(b):
            continue
        vals.append(fn(y_true[b], y_score[b]))
    if not vals:
        return (np.nan, np.nan)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def evaluate(split_col, model_name, y_true, y_prob, y_pred):
    roc = roc_auc_score(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    roc_lo, roc_hi = bootstrap_ci(y_true, y_prob, roc_auc_score)
    ap_lo, ap_hi = bootstrap_ci(y_true, y_prob, average_precision_score)
    return {
        "split": split_col,
        "model": model_name,
        "n_test": len(y_true),
        "n_pos": int(y_true.sum()),
        "prevalence": round(float(y_true.mean()), 4),
        "roc_auc": round(roc, 4),
        "roc_auc_lo": round(roc_lo, 4),
        "roc_auc_hi": round(roc_hi, 4),
        "avg_precision": round(ap, 4),
        "avg_precision_lo": round(ap_lo, 4),
        "avg_precision_hi": round(ap_hi, 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "tp": int(((y_pred == 1) & (y_true == 1)).sum()),
        "fp": int(((y_pred == 1) & (y_true == 0)).sum()),
        "fn": int(((y_pred == 0) & (y_true == 1)).sum()),
        "tn": int(((y_pred == 0) & (y_true == 0)).sum()),
    }


def kmer_features(train_seqs, test_seqs):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=3)
    return vec.fit_transform(train_seqs), vec.transform(test_seqs)


rows = []
for split_col in ("split_random", "split_cluster", "split_family"):
    s = splits[split_col].to_numpy()
    tr = s == "train"
    te = s == "test"
    if y[te].sum() == 0:
        print(f"skipping {split_col}: no positives in test")
        continue
    print(f"\n=== {split_col}  train={tr.sum()} test={te.sum()} "
          f"test_pos={int(y[te].sum())} ===")

    # --- 0. prevalence floor
    dummy = DummyClassifier(strategy="stratified", random_state=SEED).fit(X_emb[tr], y[tr])
    rows.append(evaluate(split_col, "stratified_dummy", y[te],
                         dummy.predict_proba(X_emb[te])[:, 1], dummy.predict(X_emb[te])))

    # --- 1. the reported model
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1,
                                class_weight="balanced")
    rf.fit(X_emb[tr], y[tr])
    rows.append(evaluate(split_col, "esm2_randomforest", y[te],
                         rf.predict_proba(X_emb[te])[:, 1], rf.predict(X_emb[te])))
    print(f"  esm2_rf           AP={rows[-1]['avg_precision']}  ROC={rows[-1]['roc_auc']}")

    # --- 2. linear probe on the same embeddings: is the forest adding anything?
    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=3000, class_weight="balanced"))
    lr.fit(X_emb[tr], y[tr])
    rows.append(evaluate(split_col, "esm2_logreg", y[te],
                         lr.predict_proba(X_emb[te])[:, 1], lr.predict(X_emb[te])))
    print(f"  esm2_logreg       AP={rows[-1]['avg_precision']}  ROC={rows[-1]['roc_auc']}")

    # --- 3. no language model at all: raw 3-mer composition
    Xtr_k, Xte_k = kmer_features(seqs[tr], seqs[te])
    lrk = LogisticRegression(max_iter=3000, class_weight="balanced")
    lrk.fit(Xtr_k, y[tr])
    rows.append(evaluate(split_col, "kmer_logreg", y[te],
                         lrk.predict_proba(Xte_k)[:, 1], lrk.predict(Xte_k)))
    print(f"  kmer_logreg       AP={rows[-1]['avg_precision']}  ROC={rows[-1]['roc_auc']}")

    # --- 4. nearest neighbour: the alignment-free stand-in for BLAST
    knn = KNeighborsClassifier(n_neighbors=1, metric="cosine", n_jobs=-1)
    knn.fit(Xtr_k, y[tr])
    rows.append(evaluate(split_col, "kmer_1nn", y[te],
                         knn.predict_proba(Xte_k)[:, 1], knn.predict(Xte_k)))
    print(f"  kmer_1nn          AP={rows[-1]['avg_precision']}  ROC={rows[-1]['roc_auc']}")

res = pd.DataFrame(rows)
res.to_csv("results/benchmark.tsv", sep="\t", index=False)

lines = ["BENCHMARK", "=" * 70, ""]
for split_col, grp in res.groupby("split", sort=False):
    lines.append(f"--- {split_col} ---")
    lines.append(grp[["model", "n_pos", "prevalence", "roc_auc", "roc_auc_lo",
                      "roc_auc_hi", "avg_precision", "avg_precision_lo",
                      "avg_precision_hi", "precision", "recall", "f1"]]
                 .to_string(index=False))
    lines.append("")
lines += [
    "READING THIS:",
    "- Compare esm2_randomforest against kmer_logreg and kmer_1nn. If the gap is",
    "  small, the embeddings are not the source of the performance and the",
    "  manuscript's framing must change.",
    "- Compare split_random against split_cluster and split_family. The drop is",
    "  the share of performance that was near-duplicate or family recognition.",
    "- Quote average precision alongside ROC-AUC. A stratified dummy sits near",
    "  AP = prevalence; that is the number to beat, not 0.5.",
]
Path("results/benchmark_report.txt").write_text("\n".join(lines), encoding="utf-8")
print("\nWrote results/benchmark.tsv and results/benchmark_report.txt")
