"""Stage 2: identity clustering (calibrated k-mer proxy) + the three splits."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from Bio import Align
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))

W = (_ROOT / "results")
SEED, TARGET_ID = 42, 0.70
rng = np.random.default_rng(SEED)

lab = pd.read_parquet(W/"labels.parquet")
y = lab.label_v2.to_numpy()
seqs = lab.seq.astype(str).to_numpy()
n = len(seqs)
print(f"{n} sequences, {y.sum()} positive")

# ---- candidate neighbours via 5-mer TF-IDF cosine
print("Vectorising 5-mers ...")
vec = TfidfVectorizer(analyzer="char", ngram_range=(5,5), min_df=2, dtype=np.float32)
Xk = vec.fit_transform(seqs)
print(f"  {Xk.shape}")
K = 25
nn = NearestNeighbors(n_neighbors=min(K+1, n), metric="cosine", n_jobs=-1).fit(Xk)
dist, ind = nn.kneighbors(Xk)
sim = 1.0 - dist
print(f"  neighbour sim: median {np.median(sim[:,1]):.3f}")

# ---- calibrate cosine -> alignment identity
aligner = Align.PairwiseAligner(mode="global", match_score=1, mismatch_score=0,
                                open_gap_score=-1, extend_gap_score=-0.5)
def identity(a, b):
    try:
        aln = aligner.align(a, b)[0]
    except Exception:
        return 0.0
    sa, sb = str(aln[0]), str(aln[1])
    m = sum(1 for p, q in zip(sa, sb) if p == q and p != "-")
    return m / max(1, min(len(a), len(b)))

print("Calibrating cosine against alignment identity ...")
cal = []
flat = [(i, int(ind[i, j]), float(sim[i, j])) for i in range(n) for j in range(1, ind.shape[1])]
pick = rng.choice(len(flat), size=min(2500, len(flat)), replace=False)
for p in pick:
    i, j, s = flat[p]
    if i == j: continue
    cal.append((s, identity(seqs[i], seqs[j])))
cal = np.array(cal)
print(f"  {len(cal)} calibration pairs")

best, best_thr = None, 0.5
for thr in np.arange(0.20, 0.96, 0.01):
    pred = cal[:,0] >= thr
    true = cal[:,1] >= TARGET_ID
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    f1 = 2*tp/max(1, 2*tp+fp+fn)
    if best is None or f1 > best:
        best, best_thr = f1, float(thr)
pred = cal[:,0] >= best_thr; true = cal[:,1] >= TARGET_ID
tp = int((pred&true).sum()); fp = int((pred&~true).sum()); fn = int((~pred&true).sum())
calib = {"threshold": round(best_thr,3), "f1": round(best,3),
         "precision": round(tp/max(1,tp+fp),3), "recall": round(tp/max(1,tp+fn),3),
         "n_pairs": int(len(cal)), "target_identity": TARGET_ID,
         "spearman": round(float(pd.Series(cal[:,0]).corr(pd.Series(cal[:,1]), method="spearman")),3)}
print("  calibration:", json.dumps(calib))

# ---- graph + connected components
rows, cols = [], []
for i in range(n):
    for j in range(1, ind.shape[1]):
        if sim[i,j] >= best_thr:
            rows.append(i); cols.append(int(ind[i,j]))
from scipy.sparse import coo_matrix
g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n,n))
ncomp, clusters = connected_components(g, directed=False)
sizes = pd.Series(clusters).value_counts()
print(f"\n{ncomp} clusters (reduction {n/ncomp:.1f}x), largest {int(sizes.iloc[0])}, "
      f"singletons {int((sizes==1).sum())}")

lab["cluster_id"] = clusters

def grouped_holdout(groups, y, seed=SEED, val=0.10, test=0.10):
    g = pd.DataFrame({"g": groups, "y": y})
    st = g.groupby("g")["y"].agg(["size","sum"]).sample(frac=1.0, random_state=seed)
    tot_pos = int(y.sum()); tot_n = len(y)
    want_p = {"test": test*tot_pos, "val": val*tot_pos}
    want_n = {"test": test*tot_n*1.6, "val": val*tot_n*1.6}
    got_p = {"test":0,"val":0}; got_n = {"test":0,"val":0}
    assign = {}
    for grp, r in st.iterrows():
        done = False
        for part in ("test","val"):
            if got_p[part] + r["sum"] <= want_p[part] and got_n[part] + r["size"] <= want_n[part]:
                assign[grp] = part; got_p[part] += r["sum"]; got_n[part] += r["size"]; done = True; break
        if not done: assign[grp] = "train"
    return pd.Series(groups).map(assign).to_numpy()

idx = np.arange(n)
tr, tmp = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
va, te = train_test_split(tmp, test_size=0.5, random_state=SEED, stratify=y[tmp])
sr = np.array(["train"]*n, dtype=object); sr[va]="val"; sr[te]="test"
lab["split_random"] = sr
lab["split_cluster"] = grouped_holdout(clusters, y)
lab["split_family"] = grouped_holdout(lab.fam2.to_numpy(), y)

comp = {}
for col in ("split_random","split_cluster","split_family"):
    t = lab.groupby(col)["label_v2"].agg(["size","sum"])
    comp[col] = {k: {"n": int(v["size"]), "pos": int(v["sum"])} for k,v in t.iterrows()}
    print(f"\n{col}"); print(t.to_string())

# leakage: share of random-split test seqs sharing a cluster with a training seq
tr_cl = set(lab.loc[lab.split_random=="train","cluster_id"])
te_mask = lab.split_random=="test"
leak = float(lab.loc[te_mask,"cluster_id"].isin(tr_cl).mean())
print(f"\nrandom-split test sequences sharing a {TARGET_ID:.0%}-identity cluster "
      f"with training data: {100*leak:.1f}%")

out = {"calibration": calib, "n_clusters": int(ncomp), "reduction_fold": round(n/ncomp,1),
       "largest_cluster": int(sizes.iloc[0]), "singletons": int((sizes==1).sum()),
       "leakage_random_split_pct": round(100*leak,1), "composition": comp,
       "n_families": int(lab.fam2.nunique())}
(W/"stage2_stats.json").write_text(json.dumps(out, indent=2))
lab.to_parquet(W/"splits.parquet", index=False)
print("\nSaved splits.parquet, stage2_stats.json")
