"""Re-run of the curated-label analysis with the 21 recovered BLDB entries.

Changes from the published v1:
  * functional_info values carrying a trailing "view" (a BLDB web-table
    artefact) are normalised, recovering 21 labelled sequences.
    Curated set 2,183 -> 2,204; positives 1,139 -> 1,151.
  * nothing else: same rule, same clustering, same models, same seeds.

Each stage writes its output and is skipped if that output exists, so the
script can be re-run after an interruption.

    python rerun_pipeline.py labels
    python rerun_pipeline.py clusters
    python rerun_pipeline.py canonical <representation>
    python rerun_pipeline.py concordance
    python rerun_pipeline.py shap
"""
import json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = Path("/mnt/user-data/uploads/betalactamase_ml")
DATA, TAB = SRC / "data", SRC / "tables"
OUT = HERE                      # this copy writes beside itself
SEED, NBOOT, NTREES = 42, 2000, 500
MIXED_TARGET = 0.90


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------- stage: labels
def derive_family(name):
    """'OXA-48' -> 'OXA'; 'CTX-M-P4' -> 'CTX-M-P4'. Trailing variant number only."""
    return re.sub(r"-\d+$", "", str(name).strip()).upper()


def normalise_functional(v):
    """Strip the stray 'view' BLDB's web table appends to some annotations."""
    if not isinstance(v, str):
        return None
    s = re.sub(r"\s*\bview\b\s*$", "", v.strip(), flags=re.I).strip()
    return s.lower() if s else None


POS_FUNC = {"carbapenemase"}
NEG_FUNC = {"esbl", "esbl + irt", "narrow", "narrow spectrum",
            "broad spectrum", "broad spectrum + caz"}
BJ_CARBA = {"2f", "2df", "2def", "3", "3a", "3b"}
BJ_NON = {"2be", "2b", "2br", "2ber", "2d", "2de", "2c", "2e", "2a",
          "1", "1 and 1e", "1e", "2b + caz"}


def build_labels():
    out = HERE / "labels.parquet"
    if out.exists():
        log("labels.parquet exists, skipping")
        return pd.read_parquet(out)

    sl = pd.read_parquet(DATA / "slim_for_analysis.parquet",
                         columns=["seq", "bla_class", "protein_name", "#name",
                                  "functional_info", "esm2_650m"])
    meta = pd.read_csv(DATA / "meta_extra.csv.gz")
    assert len(meta) == len(sl), f"row mismatch {len(meta)} vs {len(sl)}"

    lab = pd.DataFrame({
        "seq": sl.seq.astype(str),
        "bla_class": sl.bla_class,
        "protein_name": sl.protein_name.fillna(sl["#name"]),
        "functional_info": sl.functional_info,
    })
    lab["fam2"] = lab.protein_name.map(derive_family)

    norm = lab.functional_info.map(normalise_functional)
    lf = pd.Series(np.nan, index=lab.index)
    lf[norm.isin(POS_FUNC)] = 1.0
    lf[norm.isin(NEG_FUNC)] = 0.0
    lab["label_func"] = lf

    # family-membership rule, taken verbatim from the published stage1_label.py
    # so that the re-run differs from v1 only in the curated label set.
    STRONG = ["KPC", "SME", "NMC", "NMC-A", "IMI", "FRI", "BKC", "NDM", "VIM", "IMP",
              "GIM", "SPM", "AIM", "DIM", "SIM", "TMB", "KHM", "OXA-48", "OXA-181",
              "OXA-232", "OXA-204", "OXA-244", "OXA-245", "OXA-23", "OXA-24", "OXA-40",
              "OXA-58", "OXA-143", "OXA-235", "OXA-239", "OXA-372", "OXA-427"]
    GES_POS = ["GES-2", "GES-4", "GES-5", "GES-6", "GES-11", "GES-14", "GES-18", "GES-20"]
    WEAK_OXA = ["OXA-51", "OXA-66", "OXA-64", "OXA-65", "OXA-69", "OXA-71"]

    def matcher(terms):
        pats = []
        for t in sorted(set(terms), key=len, reverse=True):
            tail = r"(?!\d)" if t[-1].isdigit() else r""
            pats.append(rf"(?<![A-Za-z0-9]){re.escape(t)}{tail}")
        return re.compile("|".join(pats), re.IGNORECASE)

    full = pd.read_parquet(DATA / "slim_for_analysis.parquet",
                           columns=["protein_family", "subfamily", "protein_name", "bla_class"])
    NAME_COLS = [c for c in ("protein_family", "subfamily", "protein_name") if c in full.columns]
    names = full[NAME_COLS].astype("object").fillna("").astype(str).agg(" | ".join, axis=1)
    _cl = full.bla_class.astype(str).str.strip().str.lower()
    is_classb = _cl.str.match(r"^class[_ ]?b\d?$")
    if "superfamily" in meta.columns:
        is_classb = is_classb | (meta.superfamily.astype(str).str.strip().str.upper() == "MBL")
    M_POS, M_WEAK = matcher(STRONG + GES_POS), matcher(WEAK_OXA)
    fam_hit, weak_hit = names.str.contains(M_POS), names.str.contains(M_WEAK)
    lab["label_v2"] = ((is_classb | fam_hit) & ~(weak_hit & ~is_classb & ~fam_hit)).astype(int)

    # the full dataset is untouched by the relabelling, so the rule must
    # reproduce the published counts exactly. If it does not, stop.
    pub = json.loads((SRC / "results" / "stage1_stats.json").read_text())
    for k, got in (("v2_positives", int(lab.label_v2.sum())),
                   ("classB_positives", int(is_classb.sum())),
                   ("family_match_positives", int(fam_hit.sum())),
                   ("weak_oxa_excluded", int((weak_hit & ~is_classb & ~fam_hit).sum()))):
        assert got == pub[k], f"rule does not reproduce v1: {k} {got} != published {pub[k]}"
    log("family rule reproduces the published counts exactly")

    ph = meta.phenotype.astype(str).str.strip().str.lower()
    bj = pd.Series(np.nan, index=lab.index)
    bj[ph.isin(BJ_CARBA)] = 1.0
    bj[ph.isin(BJ_NON)] = 0.0
    lab["label_bj"] = bj

    lab.to_parquet(out, index=False)
    np.save(HERE / "X_esm2_650m.npy",
            np.vstack(sl.esm2_650m.to_numpy()).astype(np.float32))

    cur = lab[lab.label_func.notna()]
    stats = {
        "n_total": int(len(lab)),
        "n_curated": int(len(cur)),
        "n_pos": int((cur.label_func == 1).sum()),
        "n_neg": int((cur.label_func == 0).sum()),
        "prevalence": round(float(cur.label_func.mean()), 4),
        "n_families": int(cur.fam2.nunique()),
        "rule_positives_all": int(lab.label_v2.sum()),
        "rule_agree_curated": int((cur.label_func == cur.label_v2).sum()),
        "rule_agree_pct": round(100 * float((cur.label_func == cur.label_v2).mean()), 1),
        "rule_misses": int(((cur.label_func == 1) & (cur.label_v2 == 0)).sum()),
        "rule_false_positives": int(((cur.label_func == 0) & (cur.label_v2 == 1)).sum()),
        "bj_labelled": int(lab.label_bj.notna().sum()),
    }
    (HERE / "stats_labels.json").write_text(json.dumps(stats, indent=1))
    log(json.dumps(stats, indent=1))
    return lab


# ------------------------------------------------------------- stage: clusters
def build_wf_clusters():
    out = HERE / "curated_wf.parquet"
    if out.exists():
        log("curated_wf.parquet exists, skipping")
        return pd.read_parquet(out)

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from Bio import Align

    rng = np.random.default_rng(SEED)
    lab = pd.read_parquet(HERE / "labels.parquet")
    cur = lab[lab.label_func.notna()].reset_index(drop=True)
    g = cur.groupby("fam2").label_func.agg(["size", "sum"])
    mixed = g[(g["sum"] > 0) & (g["sum"] < g["size"])].index.tolist()
    log("mixed families:", mixed)

    aligner = Align.PairwiseAligner(mode="global", match_score=1, mismatch_score=0,
                                    open_gap_score=-1, extend_gap_score=-0.5)

    def ident(a, b):
        try:
            aln = aligner.align(a, b)[0]
        except Exception:
            return 0.0
        sa, sb = str(aln[0]), str(aln[1])
        m = sum(1 for p, q in zip(sa, sb) if p == q and p != "-")
        return m / max(1, min(len(a), len(b)))

    cal = []
    for f in mixed:
        s = cur[cur.fam2 == f].seq.astype(str).to_numpy()
        if len(s) < 3:
            continue
        vec = TfidfVectorizer(analyzer="char", ngram_range=(4, 4), min_df=1, dtype=np.float32)
        S = cosine_similarity(vec.fit_transform(s))
        iu = np.triu_indices(len(s), 1)
        pick = rng.choice(len(iu[0]), size=min(400, len(iu[0])), replace=False)
        for p in pick:
            i, j = iu[0][p], iu[1][p]
            cal.append((float(S[i, j]), ident(s[i], s[j])))
    cal = np.array(cal)
    log(f"calibration pairs: {len(cal)}")

    best, thr = None, 0.9
    for t in np.arange(0.50, 0.995, 0.005):
        pred, true = cal[:, 0] >= t, cal[:, 1] >= MIXED_TARGET
        tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if best is None or f1 > best:
            best, thr = f1, float(t)
    pred, true = cal[:, 0] >= thr, cal[:, 1] >= MIXED_TARGET
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    calib = {"target_identity": MIXED_TARGET, "threshold": round(thr, 3), "f1": round(best, 3),
             "precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3),
             "n_pairs": int(len(cal)),
             "spearman": round(float(pd.Series(cal[:, 0]).corr(pd.Series(cal[:, 1]), method="spearman")), 3)}
    log("calibration:", json.dumps(calib))

    cur["wf_cluster"] = pd.Series([""] * len(cur), dtype="object")
    rows = []
    for f in cur.fam2.unique():
        idx = np.flatnonzero((cur.fam2 == f).to_numpy())
        s = cur.seq.astype(str).to_numpy()[idx]
        if len(idx) == 1:
            cur.loc[idx, "wf_cluster"] = f"{f}_0"
            continue
        vec = TfidfVectorizer(analyzer="char", ngram_range=(4, 4), min_df=1, dtype=np.float32)
        S = cosine_similarity(vec.fit_transform(s))
        A = (S >= thr).astype(int)
        np.fill_diagonal(A, 1)
        n, labels = connected_components(coo_matrix(A), directed=False)
        cur.loc[idx, "wf_cluster"] = [f"{f}_{c}" for c in labels]
        if f in mixed:
            sizes = pd.Series(labels).value_counts()
            pos = cur.label_func.to_numpy()[idx]
            both = sum(1 for c in set(labels) if 0 < pos[labels == c].sum() < len(pos[labels == c]))
            rows.append({"family": f, "n": len(idx), "clusters": int(n),
                         "largest_cluster": int(sizes.iloc[0]),
                         "singletons": int((sizes == 1).sum()),
                         "clusters_containing_both_classes": both})
    log(pd.DataFrame(rows).to_string(index=False))
    cur.to_parquet(out, index=False)
    (HERE / "stats_wf_clusters.json").write_text(
        json.dumps({"calibration": calib, "families": rows}, indent=2))
    return cur


# ------------------------------------------------------------ stage: canonical
REPS = {"none_3mer": None, "esm2_650m": "X_esm2_650m.npy",
        "esm1b": DATA / "emb_esm1b.npy", "esm2_3b": DATA / "emb_esm2_3b.npy",
        "carp": DATA / "emb_carp.npy", "t5xlu50": DATA / "emb_t5xlu50.npy"}


def canonical(rep):
    out = HERE / f"canonical_{rep}.tsv"
    if out.exists():
        done = sum(1 for _ in out.open()) - 1          # 4 regimes x 2 models
        if done >= 8:
            log(f"canonical_{rep}.tsv complete ({done} rows), skipping")
            return
        log(f"canonical_{rep}.tsv partial ({done}/8 rows), redoing")
        out.unlink()
    from sklearn.base import clone
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GroupKFold
    from sklearn.metrics import (average_precision_score, roc_auc_score,
                                 balanced_accuracy_score, accuracy_score)

    lab = pd.read_parquet(HERE / "labels.parquet")
    wf = pd.read_parquet(HERE / "curated_wf.parquet")
    m = lab.label_func.notna().to_numpy()
    cur = lab[m].reset_index(drop=True)
    assert len(cur) == len(wf)
    y = cur.label_func.to_numpy().astype(int)
    seqs = cur.seq.astype(str).to_numpy()
    fam = cur.fam2.to_numpy()
    wfc = wf.wf_cluster.to_numpy()

    if rep == "none_3mer":
        X = None
    else:
        p = REPS[rep]
        p = HERE / p if isinstance(p, str) else p
        X = np.ascontiguousarray(np.load(p, mmap_mode="r")[m])
    log(f"{rep}: {'3-mer sparse per fold' if X is None else X.shape}  n={len(y)} pos={y.sum()}")

    g = pd.DataFrame({"f": fam, "y": y}).groupby("f").y.agg(["size", "sum"])
    mixed = g[(g["sum"] > 0) & (g["sum"] < g["size"])].index.tolist()
    idx_mixed = np.flatnonzero(np.isin(fam, mixed))
    oxa = np.flatnonzero(fam == "OXA")

    def regimes():
        yield ("random_cv",
               list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)),
               np.ones(len(y), bool), fam)
        yield ("family_heldout",
               list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                    .split(np.zeros(len(y)), y, groups=fam)),
               np.ones(len(y), bool), fam)
        f3 = []
        for _, te_m in StratifiedKFold(5, shuffle=True, random_state=SEED).split(idx_mixed, y[idx_mixed]):
            te = idx_mixed[te_m]
            f3.append((np.setdiff1d(np.arange(len(y)), te), te))
        sel3 = np.zeros(len(y), bool); sel3[idx_mixed] = True
        yield "within_mixed", f3, sel3, wfc
        f4 = []
        for _, te_o in GroupKFold(5).split(oxa, y[oxa], groups=wfc[oxa]):
            te = oxa[te_o]
            f4.append((np.setdiff1d(np.arange(len(y)), te), te))
        sel4 = np.zeros(len(y), bool); sel4[oxa] = True
        yield "oxa_cluster_heldout", f4, sel4, wfc

    def boot_seq(yt, ys, fn, nb=NBOOT, seed=SEED):
        r = np.random.default_rng(seed); o = []; i = np.arange(len(yt))
        for _ in range(nb):
            q = r.choice(i, len(i), replace=True)
            if 0 < yt[q].sum() < len(q):
                try: o.append(fn(yt[q], ys[q]))
                except Exception: pass
        return o

    def boot_grp(yt, ys, groups, fn, nb=NBOOT, seed=SEED):
        r = np.random.default_rng(seed); o = []
        uniq = np.unique(groups); members = {u: np.flatnonzero(groups == u) for u in uniq}
        for _ in range(nb):
            pick = r.choice(uniq, len(uniq), replace=True)
            q = np.concatenate([members[p] for p in pick])
            if 0 < yt[q].sum() < len(q):
                try: o.append(fn(yt[q], ys[q]))
                except Exception: pass
        return o

    def pct(o):
        return ((round(float(np.percentile(o, 2.5)), 4), round(float(np.percentile(o, 97.5)), 4))
                if o else (None, None))

    MODELS = {"randomforest": RandomForestClassifier(n_estimators=NTREES, random_state=SEED,
                                                     n_jobs=2, class_weight="balanced"),
              "logreg": LogisticRegression(max_iter=5000, class_weight="balanced")}
    rows = []
    for rname, folds, sel, grp in regimes():
        for mdlname, mdl in MODELS.items():
            oof = np.full(len(y), np.nan); per = []
            for tr, te in folds:
                if X is None:
                    vz = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=2, dtype=np.float32)
                    A, B = vz.fit_transform(seqs[tr]), vz.transform(seqs[te])
                else:
                    A, B = X[tr], X[te]
                p = clone(mdl).fit(A, y[tr]).predict_proba(B)[:, 1]
                oof[te] = p
                if 0 < y[te].sum() < len(te):
                    per.append((average_precision_score(y[te], p), roc_auc_score(y[te], p),
                                balanced_accuracy_score(y[te], (p >= .5).astype(int))))
            per = np.array(per)
            ys_, yt_ = oof[sel], y[sel]
            ok = ~np.isnan(ys_)
            ys_, yt_, grp_ = ys_[ok], yt_[ok], grp[sel][ok]
            ap_lo, ap_hi = pct(boot_seq(yt_, ys_, average_precision_score))
            rc_lo, rc_hi = pct(boot_seq(yt_, ys_, roc_auc_score))
            gap_lo, gap_hi = pct(boot_grp(yt_, ys_, grp_, average_precision_score))
            grc_lo, grc_hi = pct(boot_grp(yt_, ys_, grp_, roc_auc_score))
            rows.append({"regime": rname, "representation": rep, "model": mdlname,
                         "n": int(len(yt_)), "n_pos": int(yt_.sum()),
                         "prevalence": round(float(yt_.mean()), 4),
                         "ap": round(average_precision_score(yt_, ys_), 4),
                         "ap_lo": ap_lo, "ap_hi": ap_hi,
                         "ap_lo_cluster": gap_lo, "ap_hi_cluster": gap_hi,
                         "roc": round(roc_auc_score(yt_, ys_), 4),
                         "roc_lo": rc_lo, "roc_hi": rc_hi,
                         "roc_lo_cluster": grc_lo, "roc_hi_cluster": grc_hi,
                         "ap_fold_mean": round(per[:, 0].mean(), 4),
                         "ap_fold_sd": round(per[:, 0].std(ddof=1), 4),
                         "roc_fold_mean": round(per[:, 1].mean(), 4),
                         "roc_fold_sd": round(per[:, 1].std(ddof=1), 4),
                         "bacc_fold_mean": round(per[:, 2].mean(), 4),
                         "majority_acc": round(float(max(yt_.mean(), 1 - yt_.mean())), 4),
                         "accuracy": round(accuracy_score(yt_, (ys_ >= .5).astype(int)), 4),
                         "n_trees": NTREES, "n_boot": NBOOT})
            log(f"  [{rname}] {mdlname}: AP={rows[-1]['ap']} ROC={rows[-1]['roc']} "
                f"bacc={rows[-1]['bacc_fold_mean']}")
            np.save(HERE / f"oof_{rep}_{mdlname}_{rname}.npy", oof)
            pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    log(f"wrote {out.name}")


# ---------------------------------------------------------- stage: concordance
def concordance():
    out = OUT / "concordance_sensitivity.tsv"
    if out.exists():
        log("concordance exists, skipping"); return
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, accuracy_score

    lab = pd.read_parquet(OUT / "labels.parquet")
    X_all = np.load(OUT / "X_esm2_650m.npy")
    both = lab.label_func.notna() & lab.label_bj.notna()
    disc = both & (lab.label_func != lab.label_bj)
    keep = lab.label_func.notna() & ~disc
    d = lab[disc]
    log(f"overlap {int(both.sum())}  discordant {int(disc.sum())}")
    log(d[["protein_name", "functional_info", "label_func", "label_bj", "fam2"]].to_string(index=False))

    def evaluate(mask, col, tag):
        idx = np.flatnonzero(mask.to_numpy())
        X = X_all[idx]; y = lab.loc[mask, col].to_numpy().astype(int)
        fam = lab.loc[mask, "fam2"].to_numpy(); seqs = lab.loc[mask, "seq"].astype(str).to_numpy()
        g = pd.DataFrame({"f": fam, "y": y}).groupby("f").y.agg(["size", "sum"])
        mixed = g[(g["sum"] > 0) & (g["sum"] < g["size"])].index.tolist()
        im = np.flatnonzero(np.isin(fam, mixed))
        log(f"\n--- {tag}: n={len(y)} pos={y.sum()} mixed={mixed} ---")
        folds = []
        for _, te_m in StratifiedKFold(5, shuffle=True, random_state=SEED).split(im, y[im]):
            te = im[te_m]; folds.append((np.setdiff1d(np.arange(len(y)), te), te))
        oof_rf = np.full(len(y), np.nan); oof_k = np.full(len(y), np.nan)
        for tr, te in folds:
            oof_rf[te] = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=2,
                           class_weight="balanced").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            vz = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=2, dtype=np.float32)
            Ktr, Kte = vz.fit_transform(seqs[tr]), vz.transform(seqs[te])
            oof_k[te] = LogisticRegression(max_iter=5000, class_weight="balanced") \
                          .fit(Ktr, y[tr]).predict_proba(Kte)[:, 1]
        rows = []
        for f in mixed:
            s = fam == f; yy = y[s]
            if not (0 < yy.sum() < len(yy)):
                rows.append({"set": tag, "family": f, "n": int(s.sum()), "n_pos": int(yy.sum()),
                             "note": "single-class after restriction"}); continue
            def rci(p):
                r = np.random.default_rng(SEED); o = []; i = np.arange(len(yy))
                for _ in range(NBOOT):
                    q = r.choice(i, len(i), replace=True)
                    if 0 < yy[q].sum() < len(q): o.append(roc_auc_score(yy[q], p[q]))
                return ((round(float(np.percentile(o, 2.5)), 3), round(float(np.percentile(o, 97.5)), 3))
                        if o else (None, None))
            lo, hi = rci(oof_rf[s]); klo, khi = rci(oof_k[s])
            rows.append({"set": tag, "family": f, "n": int(s.sum()), "n_pos": int(yy.sum()),
                         "prevalence": round(float(yy.mean()), 3),
                         "majority_acc": round(float(max(yy.mean(), 1 - yy.mean())), 4),
                         "esm_rf_roc": round(roc_auc_score(yy, oof_rf[s]), 4), "esm_rf_ci": f"{lo}-{hi}",
                         "esm_rf_acc": round(accuracy_score(yy, (oof_rf[s] >= .5).astype(int)), 4),
                         "kmer_roc": round(roc_auc_score(yy, oof_k[s]), 4), "kmer_ci": f"{klo}-{khi}"})
        df = pd.DataFrame(rows); log(df.to_string(index=False)); return df

    res = pd.concat([evaluate(lab.label_func.notna(), "label_func", "all_curated"),
                     evaluate(keep, "label_func", "concordant_only"),
                     evaluate(lab.label_bj.notna(), "label_bj", "bush_jacoby")], ignore_index=True)
    res.to_csv(out, sep="\t", index=False)
    (OUT / "concordance_stats.json").write_text(json.dumps({
        "overlap": int(both.sum()), "discordant": int(disc.sum()),
        "agreement_pct": round(100 * float((lab.loc[both, "label_func"] == lab.loc[both, "label_bj"]).mean()), 1),
        "discordant_families": d.fam2.value_counts().to_dict(),
        "concordant_n": int(keep.sum())}, indent=2))
    d[["protein_name", "fam2", "functional_info", "label_func", "label_bj"]].to_csv(
        OUT / "disputed_labels.csv", index=False)
    log("wrote concordance_sensitivity.tsv, concordance_stats.json, disputed_labels.csv")


# ----------------------------------------------------------------- stage: shap
def shap_stage():
    out = OUT / "shap_curated_stats.json"
    if out.exists():
        log("shap exists, skipping"); return
    import shap
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import average_precision_score, roc_auc_score

    lab = pd.read_parquet(OUT / "labels.parquet")
    X_all = np.load(OUT / "X_esm2_650m.npy")
    m = lab.label_func.notna().to_numpy()
    y = lab[m].label_func.to_numpy().astype(int); X = X_all[m]
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y)
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=2,
                                class_weight="balanced").fit(X[tr], y[tr])
    p = rf.predict_proba(X[te])[:, 1]
    log(f"holdout AP={average_precision_score(y[te], p):.4f} "
        f"ROC={roc_auc_score(y[te], p):.4f} n={len(te)}")
    sv = shap.TreeExplainer(rf, feature_perturbation="tree_path_dependent") \
             .shap_values(X[te], check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.asarray(sv).ndim == 3 else sv)
    sv = np.asarray(sv)
    ma = np.abs(sv).mean(0); o = np.argsort(ma)[::-1]; cum = np.cumsum(ma[o]) / ma.sum()
    pd.DataFrame({"rank": np.arange(1, 51), "dimension": o[:50], "mean_abs_shap": ma[o[:50]],
                  "mean_signed_shap": sv[:, o[:50]].mean(0)}) \
      .to_csv(OUT / "shap_curated_top50.tsv", sep="\t", index=False, float_format="%.6f")
    stats = {"n_explained": int(len(te)), "top5_dims": o[:5].tolist(),
             "max_mean_abs_shap": round(float(ma.max()), 5),
             "sum_mean_abs_shap": round(float(ma.sum()), 5),
             "top5_share_pct": round(100 * float(ma[o[:5]].sum() / ma.sum()), 2),
             "top20_share_pct": round(100 * float(ma[o[:20]].sum() / ma.sum()), 2),
             "top100_share_pct": round(100 * float(ma[o[:100]].sum() / ma.sum()), 2),
             "n_dims_for_50pct": int(np.searchsorted(cum, 0.50) + 1),
             "n_dims_for_90pct": int(np.searchsorted(cum, 0.90) + 1)}
    out.write_text(json.dumps(stats, indent=2)); log(json.dumps(stats, indent=2))




# --------------------------------------------------------------- stage: splits
def build_splits():
    out = OUT / "splits.parquet"
    if out.exists():
        log("splits.parquet exists, skipping"); return
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors
    from sklearn.model_selection import train_test_split
    from Bio import Align
    TARGET_ID = 0.70
    rng = np.random.default_rng(SEED)
    lab = pd.read_parquet(OUT / "labels.parquet")
    y = lab.label_v2.to_numpy(); seqs = lab.seq.astype(str).to_numpy(); n = len(seqs)
    log(f"{n} sequences, {y.sum()} positive")
    vec = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), min_df=2, dtype=np.float32)
    Xk = vec.fit_transform(seqs); log(f"  5-mer matrix {Xk.shape}")
    K = 25
    nn = NearestNeighbors(n_neighbors=min(K + 1, n), metric="cosine", n_jobs=-1).fit(Xk)
    dist, ind = nn.kneighbors(Xk); sim = 1.0 - dist
    aligner = Align.PairwiseAligner(mode="global", match_score=1, mismatch_score=0,
                                    open_gap_score=-1, extend_gap_score=-0.5)
    def identity(a, b):
        try: aln = aligner.align(a, b)[0]
        except Exception: return 0.0
        sa, sb = str(aln[0]), str(aln[1])
        return sum(1 for p, q in zip(sa, sb) if p == q and p != "-") / max(1, min(len(a), len(b)))
    flat = [(i, int(ind[i, j]), float(sim[i, j])) for i in range(n) for j in range(1, ind.shape[1])]
    pick = rng.choice(len(flat), size=min(2500, len(flat)), replace=False)
    cal = []
    for p_ in pick:
        i, j, s = flat[p_]
        if i == j: continue
        cal.append((s, identity(seqs[i], seqs[j])))
    cal = np.array(cal); log(f"  {len(cal)} calibration pairs")
    best, best_thr = None, 0.5
    for thr in np.arange(0.20, 0.96, 0.01):
        pred, true = cal[:, 0] >= thr, cal[:, 1] >= TARGET_ID
        tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if best is None or f1 > best: best, best_thr = f1, float(thr)
    pred, true = cal[:, 0] >= best_thr, cal[:, 1] >= TARGET_ID
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    calib = {"threshold": round(best_thr, 3), "f1": round(best, 3),
             "precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3),
             "n_pairs": int(len(cal)), "target_identity": TARGET_ID,
             "spearman": round(float(pd.Series(cal[:, 0]).corr(pd.Series(cal[:, 1]), method="spearman")), 3)}
    log("  calibration:", json.dumps(calib))
    rows, cols = [], []
    for i in range(n):
        for j in range(1, ind.shape[1]):
            if sim[i, j] >= best_thr: rows.append(i); cols.append(int(ind[i, j]))
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    ncomp, clusters = connected_components(g, directed=False)
    sizes = pd.Series(clusters).value_counts()
    log(f"{ncomp} clusters, largest {int(sizes.iloc[0])}, singletons {int((sizes==1).sum())}")
    lab["cluster_id"] = clusters
    def grouped_holdout(groups, yy, seed=SEED, val=0.10, test=0.10):
        gg = pd.DataFrame({"g": groups, "y": yy})
        st = gg.groupby("g")["y"].agg(["size", "sum"]).sample(frac=1.0, random_state=seed)
        want_p = {"test": test * int(yy.sum()), "val": val * int(yy.sum())}
        want_n = {"test": test * len(yy) * 1.6, "val": val * len(yy) * 1.6}
        got_p = {"test": 0, "val": 0}; got_n = {"test": 0, "val": 0}; assign = {}
        for grp, r in st.iterrows():
            done = False
            for part in ("test", "val"):
                if got_p[part] + r["sum"] <= want_p[part] and got_n[part] + r["size"] <= want_n[part]:
                    assign[grp] = part; got_p[part] += r["sum"]; got_n[part] += r["size"]; done = True; break
            if not done: assign[grp] = "train"
        return pd.Series(groups).map(assign).to_numpy()
    idx = np.arange(n)
    tr, tmp = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
    va, te = train_test_split(tmp, test_size=0.5, random_state=SEED, stratify=y[tmp])
    sr = np.array(["train"] * n, dtype=object); sr[va] = "val"; sr[te] = "test"
    lab["split_random"] = sr
    lab["split_cluster"] = grouped_holdout(clusters, y)
    lab["split_family"] = grouped_holdout(lab.fam2.to_numpy(), y)
    comp = {}
    for col in ("split_random", "split_cluster", "split_family"):
        tt = lab.groupby(col)["label_v2"].agg(["size", "sum"])
        comp[col] = {k: {"n": int(v["size"]), "pos": int(v["sum"])} for k, v in tt.iterrows()}
    tr_cl = set(lab.loc[lab.split_random == "train", "cluster_id"])
    leak = float(lab.loc[lab.split_random == "test", "cluster_id"].isin(tr_cl).mean())
    stats = {"calibration": calib, "n_clusters": int(ncomp), "reduction_fold": round(n / ncomp, 1),
             "largest_cluster": int(sizes.iloc[0]), "singletons": int((sizes == 1).sum()),
             "leakage_random_split_pct": round(100 * leak, 1), "composition": comp,
             "n_families": int(lab.fam2.nunique())}
    (OUT / "stage2_stats.json").write_text(json.dumps(stats, indent=2))
    lab.to_parquet(out, index=False)
    pub = json.loads((SRC / "results" / "stage2_stats.json").read_text())
    for k in ("n_clusters", "largest_cluster", "singletons", "leakage_random_split_pct"):
        log(f"  {k}: v1 {pub[k]}  ->  re-run {stats[k]}" + ("" if pub[k] == stats[k] else "   <-- DIFFERS"))


# -------------------------------------------------------------- stage: table 7
def table7():
    out = OUT / "benchmark_full.tsv"
    if out.exists(): out.unlink()
    import gc
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.dummy import DummyClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                                 recall_score, f1_score, accuracy_score, balanced_accuracy_score)
    from sklearn.exceptions import ConvergenceWarning
    import warnings
    NBOOT7 = 500
    X = np.load(OUT / "X_esm2_650m.npy", mmap_mode="r")
    lab = pd.read_parquet(OUT / "splits.parquet")
    seqs = lab.seq.astype(str).to_numpy(); y = lab.label_v2.to_numpy().astype(int)
    for SPLIT in ("split_random", "split_cluster", "split_family"):
        s = lab[SPLIT].to_numpy()
        tr = np.flatnonzero(s == "train"); te = np.flatnonzero(s == "test"); yt = y[te]
        log(f"\n{SPLIT}: train={len(tr)} test={len(te)} pos={int(yt.sum())}")
        def ci(a, b, fn, nb=NBOOT7):
            r = np.random.default_rng(SEED); o = []; i = np.arange(len(a))
            for _ in range(nb):
                q = r.choice(i, len(i), replace=True)
                if 0 < a[q].sum() < len(q):
                    try: o.append(fn(a[q], b[q]))
                    except Exception: pass
            return ((round(float(np.percentile(o, 2.5)), 4), round(float(np.percentile(o, 97.5)), 4))
                    if o else (None, None))
        def emit(model, yp, yhat, note=""):
            al, ah = ci(yt, yp, average_precision_score); rl, rh = ci(yt, yp, roc_auc_score)
            row = {"split": SPLIT, "model": model, "n_test": len(yt), "n_pos": int(yt.sum()),
                   "prevalence": round(float(yt.mean()), 4),
                   "avg_precision": round(average_precision_score(yt, yp), 4), "ap_lo": al, "ap_hi": ah,
                   "roc_auc": round(roc_auc_score(yt, yp), 4), "roc_lo": rl, "roc_hi": rh,
                   "accuracy": round(accuracy_score(yt, yhat), 5),
                   "balanced_accuracy": round(balanced_accuracy_score(yt, yhat), 4),
                   "precision": round(precision_score(yt, yhat, zero_division=0), 4),
                   "recall": round(recall_score(yt, yhat, zero_division=0), 4),
                   "f1": round(f1_score(yt, yhat, zero_division=0), 4), "note": note}
            pd.DataFrame([row]).to_csv(out, sep="\t", index=False, mode="a", header=not out.exists())
            log(f"  {model:20s} AP={row['avg_precision']} ROC={row['roc_auc']} "
                f"bACC={row['balanced_accuracy']} {note}")
        d = DummyClassifier(strategy="stratified", random_state=SEED).fit(np.zeros((len(tr), 1)), y[tr])
        emit("stratified_dummy", d.predict_proba(np.zeros((len(te), 1)))[:, 1],
             d.predict(np.zeros((len(te), 1))))
        vz = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=3, dtype=np.float32)
        Ktr, Kte = vz.fit_transform(seqs[tr]), vz.transform(seqs[te])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            m = LogisticRegression(max_iter=5000, class_weight="balanced").fit(Ktr, y[tr])
            conv = "NOT CONVERGED" if any(issubclass(x.category, ConvergenceWarning) for x in w) else "converged"
        emit("kmer_logreg", m.predict_proba(Kte)[:, 1], m.predict(Kte), conv); del m
        m = KNeighborsClassifier(n_neighbors=1, metric="cosine", n_jobs=1).fit(Ktr, y[tr])
        emit("kmer_1nn", m.predict_proba(Kte)[:, 1], m.predict(Kte)); del m, Ktr, Kte, vz; gc.collect()
        Xtr = np.ascontiguousarray(X[tr]); Xte = np.ascontiguousarray(X[te])
        m = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1,
                                   class_weight="balanced").fit(Xtr, y[tr])
        emit("esm2_randomforest", m.predict_proba(Xte)[:, 1], m.predict(Xte)); del m; gc.collect()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            m = LogisticRegression(max_iter=5000, class_weight="balanced").fit(Xtr, y[tr])
            conv = "NOT CONVERGED" if any(issubclass(x.category, ConvergenceWarning) for x in w) else "converged"
        emit("esm2_logreg", m.predict_proba(Xte)[:, 1], m.predict(Xte), conv)
        del Xtr, Xte, m; gc.collect()
    log("wrote benchmark_full.tsv")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "labels"
    if what == "labels":
        build_labels()
    elif what == "clusters":
        build_labels(); build_wf_clusters()
    elif what == "splits":
        build_splits()
    elif what == "table7":
        table7()
    elif what == "concordance":
        concordance()
    elif what == "shap":
        shap_stage()
    elif what == "canonical":
        canonical(sys.argv[2])
    else:
        sys.exit(f"unknown stage {what}")
