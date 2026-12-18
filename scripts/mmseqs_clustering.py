"""MMseqs2 clustering: validate the TF-IDF identity proxy and sweep the threshold.

Reviewer concerns 2 and 3 of the second review, and concern 4 of the third.

Clusters all 29,445 sequences with MMseqs2 at 50/60/70/80/90% identity, compares
the 70% partition against the k-mer cosine proxy used in stage2_splits.py, and
repeats the comparison for the 90%-identity within-OXA clustering of section 3.6.

MMseqs2 must be on PATH (conda install -c bioconda mmseqs2). Version used for the
published numbers: 20.ae60e. Clustering is greedy set cover (--cluster-mode 0),
not single linkage, so it is not subject to chaining.

Writes, under results/:
  threshold_sensitivity.tsv        cluster counts and redundancy at five thresholds
  clustering_validation.json       proxy vs MMseqs2 at 70%
  oxa_clustering_validation.json   proxy vs MMseqs2 at 90%, within OXA
  mmseqs/mmseqs_labels.npy         (n, 5) cluster label matrix, one column per threshold
  mmseqs/oxa_mmseqs90.npy          OXA 90% labels, in oxa_idx order
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

_ROOT = Path(os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
RES = _ROOT / "results"
MM = RES / "mmseqs"
MM.mkdir(parents=True, exist_ok=True)
SEED = 42
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]


def log(*a):
    print(*a, flush=True)


def need_mmseqs():
    if shutil.which("mmseqs") is None:
        raise SystemExit(
            "mmseqs not found on PATH. Install with:\n"
            "  conda install -c bioconda mmseqs2\n"
            "Published numbers used MMseqs2 20.ae60e."
        )


def cluster(fasta, out_prefix, min_seq_id):
    """Greedy set-cover clustering at a given identity, 80% bidirectional coverage."""
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"mm_{out_prefix.name}"
    subprocess.run(
        ["mmseqs", "easy-cluster", str(fasta), str(out_prefix), str(tmp),
         "--min-seq-id", str(min_seq_id), "-c", "0.8", "--cov-mode", "0",
         "--cluster-mode", "0", "--threads", "2", "-v", "1"],
        check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    allseqs = out_prefix.parent / f"{out_prefix.name}_all_seqs.fasta"
    allseqs.unlink(missing_ok=True)
    return out_prefix.parent / f"{out_prefix.name}_cluster.tsv"


def read_clusters(tsv, index_of, n):
    """Map an MMseqs2 cluster TSV onto dense integer labels in row order."""
    t = pd.read_csv(tsv, sep="\t", header=None, names=["rep", "mem"])
    codes = pd.factorize(t["rep"])[0]
    out = np.full(n, -1)
    for mem, c in zip(t["mem"].str.slice(1).astype(int), codes):
        out[index_of[mem]] = c
    assert (out >= 0).all(), f"{tsv}: some sequences missing from the clustering"
    return out


def redundancy(labels, test_mask, train_mask):
    """Share of test sequences sharing a cluster with at least one training sequence."""
    return 100 * np.isin(labels[test_mask], np.unique(labels[train_mask])).mean()


def main():
    need_mmseqs()
    sp = pd.read_parquet(RES / "splits.parquet")
    n = len(sp)
    seqs = sp["seq"].astype(str).to_numpy()
    proxy = sp.cluster_id.to_numpy()
    split = sp.split_random.astype(str).to_numpy()
    te, tr = split == "test", split == "train"

    fasta = MM / "all.fasta"
    if not fasta.exists():
        with open(fasta, "w") as f:
            for i, s in enumerate(seqs):
                f.write(f">s{i}\n{s}\n")
    identity = {i: i for i in range(n)}

    rows, labels = [], []
    for th in THRESHOLDS:
        tag = f"id{str(th).replace('.', '')}"
        tsv = MM / f"clu_{tag}_cluster.tsv"
        if not tsv.exists():
            cluster(fasta, MM / f"clu_{tag}", th)
        lab = read_clusters(tsv, identity, n)
        labels.append(lab)
        sizes = pd.Series(lab).value_counts()
        rows.append(dict(threshold=th, clusters=int(sizes.size),
                         fold_reduction=round(n / sizes.size, 1),
                         largest=int(sizes.iloc[0]),
                         singletons=int((sizes == 1).sum()),
                         pct_test_sharing_cluster=round(redundancy(lab, te, tr), 1),
                         method="MMseqs2"))
        log(f"  {th}: {sizes.size} clusters, {rows[-1]['pct_test_sharing_cluster']}% redundancy")

    ps = pd.Series(proxy).value_counts()
    rows.append(dict(threshold=0.7, clusters=int(ps.size),
                     fold_reduction=round(n / ps.size, 1), largest=int(ps.iloc[0]),
                     singletons=int((ps == 1).sum()),
                     pct_test_sharing_cluster=round(redundancy(proxy, te, tr), 1),
                     method="TF-IDF proxy (published)"))
    pd.DataFrame(rows).to_csv(RES / "threshold_sensitivity.tsv", sep="\t", index=False)

    L = np.column_stack(labels)
    np.save(MM / "mmseqs_labels.npy", L)
    c70 = L[:, THRESHOLDS.index(0.7)]

    # pair-level agreement between the two 70% partitions, over a random sample
    rng = np.random.default_rng(SEED)
    a, b = rng.integers(0, n, 3_000_000), rng.integers(0, n, 3_000_000)
    k = a != b
    a, b = a[k], b[k]
    same_p, same_m = proxy[a] == proxy[b], c70[a] == c70[b]
    tp = int((same_p & same_m).sum())
    fp = int((same_p & ~same_m).sum())
    fn = int((~same_p & same_m).sum())
    tn = int((~same_p & ~same_m).sum())
    val = dict(proxy_clusters=int(ps.size), mmseqs70_clusters=int(pd.Series(c70).nunique()),
               adjusted_rand=float(adjusted_rand_score(proxy, c70)),
               adjusted_mi=float(adjusted_mutual_info_score(proxy, c70)),
               pair_agreement_pct=float(100 * (tp + tn) / len(a)),
               proxy_grouped_mmseqs_split=fp, mmseqs_grouped_proxy_split=fn)
    (RES / "clustering_validation.json").write_text(json.dumps(val, indent=1))
    log(f"  70%: proxy {val['proxy_clusters']} vs MMseqs2 {val['mmseqs70_clusters']} clusters, "
        f"ARI {val['adjusted_rand']:.3f}, pair agreement {val['pair_agreement_pct']:.2f}%")

    # ---- the 90%-identity within-OXA clustering of section 3.6
    m = sp.label_func.notna().to_numpy()
    cur = sp[m].reset_index(drop=True)
    y = cur.label_func.to_numpy().astype(int)
    oxa = np.flatnonzero(cur.fam2.astype(str).str.upper().to_numpy() == "OXA")
    np.save(MM / "oxa_idx.npy", oxa)
    ofa = MM / "oxa.fasta"
    if not ofa.exists():
        with open(ofa, "w") as f:
            for i in oxa:
                f.write(f">s{i}\n{cur.seq.iloc[i]}\n")
    otsv = MM / "clu_oxa90_cluster.tsv"
    if not otsv.exists():
        cluster(ofa, MM / "clu_oxa90", 0.9)
    olab = read_clusters(otsv, {v: i for i, v in enumerate(oxa)}, len(oxa))
    np.save(MM / "oxa_mmseqs90.npy", olab)
    yo = y[oxa]
    wf_proxy = pd.read_parquet(RES / "curated_wf.parquet").wf_cluster.to_numpy()[oxa]

    def describe(c):
        s = pd.Series(c).value_counts()
        neg = {k for k in set(c) if (yo[c == k] == 0).any()}
        top3 = sorted(((yo[c == k] == 0).sum() for k in neg), reverse=True)[:3]
        return dict(clusters=int(s.size), largest=int(s.iloc[0]),
                    singletons=int((s == 1).sum()),
                    label_mixed=int(sum(1 for k in set(c) if len(set(yo[c == k])) > 1)),
                    clusters_with_negative=int(len(neg)),
                    negatives_in_top3=int(sum(top3)))

    ov = dict(proxy=describe(wf_proxy), mmseqs=describe(olab),
              adjusted_rand=float(adjusted_rand_score(wf_proxy, olab)))
    (RES / "oxa_clustering_validation.json").write_text(json.dumps(ov, indent=1))
    log(f"  OXA 90%: proxy {ov['proxy']['clusters']} vs MMseqs2 {ov['mmseqs']['clusters']} "
        f"clusters, ARI {ov['adjusted_rand']:.4f}")
    log("done")


if __name__ == "__main__":
    main()
