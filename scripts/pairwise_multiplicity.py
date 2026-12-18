"""Paired cluster-level bootstrap on differences between representations.

Reviewer concern 5 of the second review (fold SDs are not a test of a
difference) and concern 3 of the third (multiplicity across 28 comparisons).

For every pair of representations, resamples whole fold-defining groups —
families under family-held-out evaluation, identity clusters under the two
cluster-held-out regimes — and scores both representations on the same
resample, so each comparison is paired on identical held-out sequences and the
shared difficulty of a resample cancels.

Twenty-eight comparisons are made within each regime and metric. No subset was
prespecified as primary, so all 28 are treated as one exploratory family:
p-values are adjusted by Benjamini-Hochberg, with Holm also reported. Bootstrap
p-values are two-sided, twice the smaller tail proportion, floored at 1/nboot.

Writes results/pairwise_multiplicity.tsv.
"""
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC

_ROOT = Path(os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
RES = _ROOT / "results"
SEED, NBOOT = 42, 2000
ORDER = ["aa20", "freq_3mer", "none_3mer", "carp", "esm1b", "esm2_3b", "t5xlu50", "esm2_650m"]
NICE = {"aa20": "20-D composition", "freq_3mer": "3-mer frequency",
        "none_3mer": "3-mer TF-IDF", "carp": "CARP-640M", "esm1b": "ESM-1b",
        "esm2_3b": "ESM-2 3B", "t5xlu50": "ProtT5-XL", "esm2_650m": "ESM-2 650M"}


def holm(p):
    n = len(p)
    order = np.argsort(p)
    out = np.empty(n)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (n - i) * p[j])
        out[j] = min(run, 1.0)
    return out


def benjamini_hochberg(p):
    n = len(p)
    order = np.argsort(p)
    out = np.empty(n)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        j = order[i]
        prev = min(prev, n * p[j] / (i + 1))
        out[j] = min(prev, 1.0)
    return out


def main():
    sp = pd.read_parquet(RES / "splits.parquet")
    m = sp.label_func.notna().to_numpy()
    cur = sp[m].reset_index(drop=True)
    y = cur.label_func.to_numpy().astype(int)
    groups_by_regime = {
        "family_heldout": cur.fam2.astype(str).to_numpy(),
        "curated_cluster_heldout": cur.cluster_id.to_numpy(),
        "mmseqs_cluster_heldout": np.load(RES / "mmseqs" / "mmseqs_labels.npy")[m, 2],
    }

    rows = []
    for regime, g in groups_by_regime.items():
        members = [np.where(g == c)[0] for c in pd.unique(g)]
        P = np.column_stack([np.load(RES / f"oof_{k}_randomforest_{regime}.npy") for k in ORDER])
        rng = np.random.default_rng(SEED)
        boot = {"AP": np.full((NBOOT, len(ORDER)), np.nan),
                "ROC-AUC": np.full((NBOOT, len(ORDER)), np.nan)}
        for b in range(NBOOT):
            idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
            yy = y[idx]
            if yy.min() == yy.max():
                continue
            for j in range(len(ORDER)):
                boot["AP"][b, j] = AP(yy, P[idx, j])
                boot["ROC-AUC"][b, j] = AUC(yy, P[idx, j])
        for metric, M in boot.items():
            fn = AP if metric == "AP" else AUC
            obs = {k: fn(y, P[:, j]) for j, k in enumerate(ORDER)}
            block = []
            for a, bb in itertools.combinations(range(len(ORDER)), 2):
                d = M[:, a] - M[:, bb]
                d = d[~np.isnan(d)]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / len(d))
                block.append(dict(regime=regime, metric=metric,
                                  rep_a=NICE[ORDER[a]], rep_b=NICE[ORDER[bb]],
                                  diff=round(obs[ORDER[a]] - obs[ORDER[bb]], 4),
                                  ci_lo=round(lo, 4), ci_hi=round(hi, 4), p_raw=round(p, 4)))
            praw = np.array([r["p_raw"] for r in block])
            for r, ph, pb in zip(block, holm(praw), benjamini_hochberg(praw)):
                r["p_holm"] = round(float(ph), 4)
                r["p_bh"] = round(float(pb), 4)
                r["sig_raw"] = bool(r["p_raw"] < 0.05)
                r["sig_holm"] = bool(ph < 0.05)
                r["sig_bh"] = bool(pb < 0.05)
            rows += block
            n_bh = sum(r["sig_bh"] for r in block)
            print(f"  {regime:26s} {metric:8s}: "
                  f"raw {sum(r['sig_raw'] for r in block):2d}/28  BH {n_bh:2d}/28  "
                  f"Holm {sum(r['sig_holm'] for r in block):2d}/28", flush=True)
    pd.DataFrame(rows).to_csv(RES / "pairwise_multiplicity.tsv", sep="\t", index=False)
    print("done")


if __name__ == "__main__":
    main()
