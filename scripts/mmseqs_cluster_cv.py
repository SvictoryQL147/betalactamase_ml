"""Cluster-disjoint cross-validation using MMseqs2 clusters (reviewer concern 2).

Family-held-out evaluation withholds whole families, but two sequences in
different families may still be homologous, so a model can meet a close
relative of a test sequence during training even when its family is absent.
This runs the same benchmark with whole 70%-identity clusters withheld
instead, over the curated set, and reports how families and clusters overlap.

Clusters here come from MMseqs2 easy-cluster at 70% identity with 80%
bidirectional coverage (--min-seq-id 0.7 -c 0.8 --cov-mode 0 --cluster-mode 0),
an established alignment-based clusterer, rather than the 5-mer TF-IDF cosine
proxy used elsewhere. Everything else is identical to curated_cluster_cv.py,
so the two runs isolate the effect of the clustering method.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
SEED, NBOOT, NTREES = 42, 2000, 500
AA = list("ACDEFGHIKLMNPQRSTVWY")
REPS = {"none_3mer": None, "freq_3mer": None, "aa20": None,
        "esm2_650m": "X_esm2_650m.npy",
        "esm1b": "/mnt/user-data/uploads/betalactamase_ml/data/emb_esm1b.npy",
        "esm2_3b": "/mnt/user-data/uploads/betalactamase_ml/data/emb_esm2_3b.npy",
        "carp": "/mnt/user-data/uploads/betalactamase_ml/data/emb_carp.npy",
        "t5xlu50": "/mnt/user-data/uploads/betalactamase_ml/data/emb_t5xlu50.npy"}


def log(*a): print(*a, flush=True)


def aa20_matrix(seqs):
    idx = {c: i for i, c in enumerate(AA)}
    X = np.zeros((len(seqs), 20), dtype=np.float32)
    for r, s in enumerate(seqs):
        for ch in s:
            j = idx.get(ch)
            if j is not None: X[r, j] += 1.0
        t = X[r].sum()
        if t: X[r] /= t
    return X


def overlap_report(fam, clu):
    """How families and 70%-identity clusters relate on the curated set."""
    df = pd.DataFrame({"fam": fam, "clu": clu})
    per_fam = df.groupby("fam").clu.nunique()
    per_clu = df.groupby("clu").fam.nunique()
    rep = {
        "n_sequences": int(len(df)),
        "n_families": int(df.fam.nunique()),
        "n_clusters": int(df.clu.nunique()),
        "families_spanning_multiple_clusters": int((per_fam > 1).sum()),
        "clusters_spanning_multiple_families": int((per_clu > 1).sum()),
        "max_clusters_in_one_family": int(per_fam.max()),
        "max_families_in_one_cluster": int(per_clu.max()),
        "sequences_in_multi_family_clusters":
            int(df[df.clu.isin(per_clu[per_clu > 1].index)].shape[0]),
    }
    rep["pct_sequences_in_multi_family_clusters"] = round(
        100 * rep["sequences_in_multi_family_clusters"] / rep["n_sequences"], 1)
    return rep


def main(reps):
    from sklearn.base import clone
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from sklearn.preprocessing import normalize
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import (average_precision_score, roc_auc_score,
                                 balanced_accuracy_score, accuracy_score)

    sp = pd.read_parquet(HERE / "splits.parquet")
    m = sp.label_func.notna().to_numpy()
    cur = sp[m].reset_index(drop=True)
    y = cur.label_func.to_numpy().astype(int)
    seqs = cur.seq.astype(str).to_numpy()
    fam = cur.fam2.to_numpy()
    clu = np.load(HERE / "mmseqs" / "mmseqs_labels.npy")[m, 2]  # MMseqs2 70% identity

    rep_ov = overlap_report(fam, clu)
    log("family / cluster overlap on the curated set:")
    for k, v in rep_ov.items(): log(f"  {k}: {v}")
    (HERE / "mmseqs_cluster_overlap.json").write_text(
        __import__("json").dumps(rep_ov, indent=1))

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                 .split(np.zeros(len(y)), y, groups=clu))

    def boot_seq(yt, ys, fn, nb=NBOOT, seed=SEED):
        r = np.random.default_rng(seed); o = []; i = np.arange(len(yt))
        for _ in range(nb):
            q = r.choice(i, len(i), replace=True)
            if 0 < yt[q].sum() < len(q):
                try: o.append(fn(yt[q], ys[q]))
                except Exception: pass
        return o

    def boot_grp(yt, ys, groups, fn, nb=NBOOT, seed=SEED):
        r = np.random.default_rng(seed); o = []; kept = 0
        uniq = np.unique(groups); members = {u: np.flatnonzero(groups == u) for u in uniq}
        for _ in range(nb):
            pick = r.choice(uniq, len(uniq), replace=True)
            q = np.concatenate([members[p] for p in pick])
            if 0 < yt[q].sum() < len(q):
                kept += 1
                try: o.append(fn(yt[q], ys[q]))
                except Exception: pass
        return o, kept

    def pct(o):
        return ((round(float(np.percentile(o, 2.5)), 4), round(float(np.percentile(o, 97.5)), 4))
                if o else (None, None))

    MODELS = {"randomforest": RandomForestClassifier(n_estimators=NTREES, random_state=SEED,
                                                     n_jobs=2, class_weight="balanced"),
              "logreg": LogisticRegression(max_iter=5000, class_weight="balanced")}
    out = HERE / "mmseqs_cluster_cv.tsv"
    rows = []
    for rep in reps:
        X = None
        if rep == "aa20":
            X = aa20_matrix(seqs)
        elif REPS[rep] is not None:
            p = REPS[rep]
            p = HERE / p if not str(p).startswith("/") else Path(p)
            X = np.ascontiguousarray(np.load(p, mmap_mode="r")[m])
        for mdlname, mdl in MODELS.items():
            oof = np.full(len(y), np.nan); per = []
            for tr, te in folds:
                if rep == "none_3mer":
                    vz = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=2, dtype=np.float32)
                    A, B = vz.fit_transform(seqs[tr]), vz.transform(seqs[te])
                elif rep == "freq_3mer":
                    vz = CountVectorizer(analyzer="char", ngram_range=(3, 3), min_df=2, dtype=np.float32)
                    A = normalize(vz.fit_transform(seqs[tr]), norm="l1")
                    B = normalize(vz.transform(seqs[te]), norm="l1")
                else:
                    A, B = X[tr], X[te]
                p_ = clone(mdl).fit(A, y[tr]).predict_proba(B)[:, 1]
                oof[te] = p_
                if 0 < y[te].sum() < len(te):
                    per.append((average_precision_score(y[te], p_), roc_auc_score(y[te], p_),
                                balanced_accuracy_score(y[te], (p_ >= .5).astype(int))))
            per = np.array(per)
            ap_lo, ap_hi = pct(boot_seq(y, oof, average_precision_score))
            gl, kept = boot_grp(y, oof, clu, average_precision_score)
            gap_lo, gap_hi = pct(gl)
            rows.append({"regime": "mmseqs_cluster_heldout", "representation": rep,
                         "model": mdlname, "n": int(len(y)), "n_pos": int(y.sum()),
                         "ap": round(average_precision_score(y, oof), 4),
                         "ap_lo": ap_lo, "ap_hi": ap_hi,
                         "ap_lo_cluster": gap_lo, "ap_hi_cluster": gap_hi,
                         "cluster_resamples_kept": kept, "cluster_resamples_total": NBOOT,
                         "roc": round(roc_auc_score(y, oof), 4),
                         "ap_fold_mean": round(per[:, 0].mean(), 4),
                         "ap_fold_sd": round(per[:, 0].std(ddof=1), 4),
                         "bacc_fold_mean": round(per[:, 2].mean(), 4),
                         "majority_acc": round(float(max(y.mean(), 1 - y.mean())), 4),
                         "accuracy": round(accuracy_score(y, (oof >= .5).astype(int)), 4)})
            log(f"  {rep}/{mdlname}: AP={rows[-1]['ap']} "
                f"foldmean={rows[-1]['ap_fold_mean']}±{rows[-1]['ap_fold_sd']} "
                f"bacc={rows[-1]['bacc_fold_mean']} ROC={rows[-1]['roc']}")
            np.save(HERE / f"oof_{rep}_{mdlname}_mmseqs_cluster_heldout.npy", oof)
            pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    log(f"wrote {out.name}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["none_3mer", "freq_3mer", "aa20", "carp",
                          "esm1b", "esm2_3b", "t5xlu50", "esm2_650m"])
