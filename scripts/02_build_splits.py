"""
02_build_splits.py
------------------
Build three evaluation splits. This is the script that decides whether the
0.994 ROC-AUC means what the manuscript currently claims it means.

WHY: BLDB is dense with near-identical variants of the same family -- dozens
of KPC, hundreds of OXA and TEM variants differing by one or two residues.
A uniformly random split puts near-duplicates of the same enzyme in both
training and test, so the classifier can score well by recognising enzymes
it has effectively already seen. That inflates the headline number and it
does not test the claim the paper actually makes, which is that the model
can flag NOVEL or divergent carbapenemases that alignment-based tools miss.

    split_random    the original stratified 80/10/10 -- keep it, as the
                    optimistic bound, and label it as such
    split_cluster   sequences clustered at ~70% identity, whole clusters
                    assigned to one side -- no near-duplicate leakage
    split_family    whole families held out (GroupKFold on family) -- the
                    only split that tests generalisation to unseen families

Expect the numbers to fall, probably a lot, on the last two. That is the
finding, not a failure: a drop quantifies how much of the performance was
family recognition. Report all three.

Clustering uses MMseqs2 when available (preferred), otherwise a pure-Python
k-mer fallback.

Run:  python scripts/02_build_splits.py
Out:  results/splits.parquet   (seq_id, cluster_id, family, fold_* columns)
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

IDENTITY = 0.70
SEED = 42
Path("results").mkdir(parents=True, exist_ok=True)

df = pd.read_parquet("data/bldb_labelled.parquet",
                     columns=[c for c in ["seq", "carbapenemase", "protein_family",
                                          "subfamily", "protein_name"]])
df = df.reset_index(drop=True)
df["seq_id"] = np.arange(len(df))
y = df["carbapenemase"].to_numpy()

fam_col = "protein_family" if "protein_family" in df.columns else "protein_name"
df["family"] = df[fam_col].astype(str).str.strip().str.upper()

print(f"{len(df)} sequences, {y.sum()} positive, {df['family'].nunique()} families")


# ---------------------------------------------------------------- clustering
def cluster_mmseqs(seqs, identity):
    exe = shutil.which("mmseqs")
    if not exe:
        return None
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fa = td / "in.fasta"
        with fa.open("w") as fh:
            for i, s in enumerate(seqs):
                fh.write(f">{i}\n{s}\n")
        subprocess.run(
            [exe, "easy-cluster", str(fa), str(td / "res"), str(td / "tmp"),
             "--min-seq-id", str(identity), "-c", "0.8", "--cov-mode", "0",
             "-v", "1"],
            check=True, stdout=subprocess.DEVNULL,
        )
        tsv = td / "res_cluster.tsv"
        rep = {}
        for line in tsv.read_text().splitlines():
            r, m = line.split("\t")
            rep[int(m)] = r
        labels = {r: k for k, r in enumerate(sorted(set(rep.values())))}
        return np.array([labels[rep[i]] for i in range(len(seqs))])


def cluster_kmer_fallback(seqs, identity):
    """Connected components over a k-mer cosine graph.

    Not a substitute for real alignment-based clustering, but it does break
    up the near-duplicate blocks, which is the point.
    """
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors

    vec = TfidfVectorizer(analyzer="char", ngram_range=(4, 4), min_df=2)
    X = vec.fit_transform(seqs)
    # cosine distance threshold roughly tracking the identity threshold
    radius = 1.0 - identity
    nn = NearestNeighbors(radius=radius, metric="cosine", n_jobs=-1).fit(X)
    graph = nn.radius_neighbors_graph(X, mode="connectivity")
    n_comp, labels = connected_components(graph, directed=False)
    print(f"  k-mer fallback produced {n_comp} clusters")
    return labels


seqs = df["seq"].astype(str).tolist()
print(f"Clustering at {IDENTITY:.0%} identity ...")
clusters = cluster_mmseqs(seqs, IDENTITY)
if clusters is None:
    print("  mmseqs2 not on PATH -- using k-mer fallback.")
    print("  For the manuscript, install MMseqs2 and rerun: conda install -c bioconda mmseqs2")
    clusters = cluster_kmer_fallback(seqs, IDENTITY)
else:
    print(f"  mmseqs2 produced {len(set(clusters))} clusters")
df["cluster_id"] = clusters


# ------------------------------------------------------------------- splits
def grouped_holdout(groups, y, seed=SEED, val_frac=0.1, test_frac=0.1):
    """Assign whole groups to train/val/test, greedily balancing positives."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"g": groups, "y": y})
    stats = g.groupby("g")["y"].agg(["size", "sum"]).sample(frac=1.0, random_state=seed)
    total_pos = int(y.sum())
    want = {"test": test_frac * total_pos, "val": val_frac * total_pos}
    got = {"test": 0, "val": 0}
    assign = {}
    for grp, row in stats.iterrows():
        placed = False
        for part in ("test", "val"):
            if got[part] + row["sum"] <= want[part]:
                assign[grp] = part
                got[part] += row["sum"]
                placed = True
                break
        if not placed:
            assign[grp] = "train"
    out = pd.Series(groups).map(assign).to_numpy()
    # Guard: a split with no positives on one side cannot be scored.
    for part in ("val", "test"):
        if y[out == part].sum() == 0:
            raise RuntimeError(f"{part} split has no positives; lower the thresholds")
    return out


from sklearn.model_selection import train_test_split

idx = np.arange(len(df))
tr, tmp = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
va, te = train_test_split(tmp, test_size=0.5, random_state=SEED, stratify=y[tmp])
split_random = np.array(["train"] * len(df), dtype=object)
split_random[va] = "val"
split_random[te] = "test"
df["split_random"] = split_random

df["split_cluster"] = grouped_holdout(df["cluster_id"].to_numpy(), y)
df["split_family"] = grouped_holdout(df["family"].to_numpy(), y)

for col in ("split_random", "split_cluster", "split_family"):
    print(f"\n{col}")
    t = df.groupby(col)["carbapenemase"].agg(["size", "sum"])
    print(t.to_string())

keep = ["seq_id", "cluster_id", "family", "carbapenemase",
        "split_random", "split_cluster", "split_family"]
df[keep].to_parquet("results/splits.parquet", index=False)
print("\nWrote results/splits.parquet")
