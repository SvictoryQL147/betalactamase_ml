"""How many of the non-class-B positives does each full-design classifier recover?

Section 3.8 reported that class-B membership alone reaches average precision
0.912 on the family-rule label and misses 393 positives, and the text then said
the fitted models "recover most of what class B alone misses". Average
precision for the whole target does not establish that. This script measures it
directly: it refits the models of Table 8 with the configuration used there,
keeps the per-sequence test predictions, and splits recall on the held-out
positives into the class-B and non-class-B parts.

Models, splits and hyperparameters are copied from full_split_benchmark.py so
the numbers are comparable with Table 8; the script re-reports that table's
average precision alongside its own output as a check that the refit matches.
RandomForestClassifier is given n_jobs=2 rather than 1, which changes speed
only, not the fitted trees, since random_state is fixed.

Writes, under results/:
  nonB_recovery.tsv            recall by split, model and class-B status
  nonB_recovery_by_family.tsv  non-class-B positives recovered, by family

Run from the repository root, after rerun_pipeline.py has written
results/splits.parquet and the ESM-2 650M matrix:

    python scripts/nonB_recovery.py
"""
import gc
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neighbors import KNeighborsClassifier

_ROOT = Path(os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
RES = _ROOT / "results"
SEED = 42
SPLITS = ["split_random", "split_cluster", "split_family"]

X_PATH = next((p for p in (RES / "X.npy", RES / "X_esm2_650m.npy") if p.exists()), None)
if X_PATH is None:
    raise SystemExit(f"no embedding matrix at {RES}/X.npy or {RES}/X_esm2_650m.npy")

sp = pd.read_parquet(RES / "splits.parquet")
seqs = sp.seq.astype(str).to_numpy()
y = sp.label_v2.to_numpy().astype(int)
fam = sp.fam2.astype(str).to_numpy()
# Ambler class B exactly as classB_and_selection.py defines it.
is_b = sp.bla_class.astype(str).str.strip().str.lower().str.match(r"^class_b[123]?$").to_numpy()
print(f"{len(y)} sequences, {y.sum()} rule positives, "
      f"{int((y == 1).sum() - (is_b & (y == 1)).sum())} of them outside class B")

X = np.load(X_PATH, mmap_mode="r")
rows, fam_rows = [], []

for split in SPLITS:
    s = sp[split].to_numpy()
    tr, te = np.flatnonzero(s == "train"), np.flatnonzero(s == "test")
    yte, bte, fte = y[te], is_b[te], fam[te]
    print(f"\n{split}: train={len(tr)} test={len(te)} pos={int(yte.sum())} "
          f"(class B {int((bte & (yte == 1)).sum())}, "
          f"non-B {int((~bte & (yte == 1)).sum())})", flush=True)

    preds = {}
    vz = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=3, dtype=np.float32)
    Ktr, Kte = vz.fit_transform(seqs[tr]), vz.transform(seqs[te])
    m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Ktr, y[tr])
    preds["kmer_logreg"] = (m.predict(Kte), m.predict_proba(Kte)[:, 1])
    m = KNeighborsClassifier(n_neighbors=1, metric="cosine", n_jobs=2).fit(Ktr, y[tr])
    preds["kmer_1nn"] = (m.predict(Kte), m.predict_proba(Kte)[:, 1])
    del m, Ktr, Kte, vz
    gc.collect()

    Xtr, Xte = np.ascontiguousarray(X[tr]), np.ascontiguousarray(X[te])
    m = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=2,
                               class_weight="balanced").fit(Xtr, y[tr])
    preds["esm2_randomforest"] = (m.predict(Xte), m.predict_proba(Xte)[:, 1])
    del m
    gc.collect()
    m = LogisticRegression(max_iter=600, class_weight="balanced").fit(Xtr, y[tr])
    preds["esm2_logreg"] = (m.predict(Xte), m.predict_proba(Xte)[:, 1])
    del m, Xtr, Xte
    gc.collect()

    for model, (yhat, prob) in preds.items():
        pos = yte == 1
        b_pos, n_pos_ = pos & bte, pos & ~bte
        row = {
            "split": split, "model": model,
            "ap_refit": round(float(average_precision_score(yte, prob)), 4),
            "test_positives": int(pos.sum()),
            "classB_positives": int(b_pos.sum()),
            "classB_recovered": int((yhat[b_pos] == 1).sum()),
            "nonB_positives": int(n_pos_.sum()),
            "nonB_recovered": int((yhat[n_pos_] == 1).sum()),
        }
        row["classB_recall"] = round(row["classB_recovered"] / row["classB_positives"], 4) \
            if row["classB_positives"] else None
        row["nonB_recall"] = round(row["nonB_recovered"] / row["nonB_positives"], 4) \
            if row["nonB_positives"] else None
        rows.append(row)
        print(f"  {model:20s} AP={row['ap_refit']:.4f}  "
              f"class-B recall {row['classB_recovered']}/{row['classB_positives']}  "
              f"non-B recall {row['nonB_recovered']}/{row['nonB_positives']}"
              f" ({row['nonB_recall']})", flush=True)

        for f in sorted(set(fte[n_pos_])):
            sel = n_pos_ & (fte == f)
            fam_rows.append({"split": split, "model": model, "family": f,
                             "n": int(sel.sum()),
                             "recovered": int((yhat[sel] == 1).sum())})

out = pd.DataFrame(rows)
out.to_csv(RES / "nonB_recovery.tsv", sep="\t", index=False)
pd.DataFrame(fam_rows).to_csv(RES / "nonB_recovery_by_family.tsv", sep="\t", index=False)

# consistency check against the published Table 8
bf = RES / "benchmark_full.tsv"
if bf.exists():
    pub = pd.read_csv(bf, sep="\t")[["split", "model", "avg_precision"]]
    cmp = out.merge(pub, on=["split", "model"], how="left")
    cmp["delta"] = (cmp.ap_refit - cmp.avg_precision).abs().round(5)
    print("\nrefit vs published Table 8 average precision:")
    print(cmp[["split", "model", "ap_refit", "avg_precision", "delta"]].to_string(index=False))
    worst = cmp.delta.max()
    print(f"\nlargest absolute difference: {worst}")

print(f"\nwrote {RES/'nonB_recovery.tsv'} and {RES/'nonB_recovery_by_family.tsv'}")
