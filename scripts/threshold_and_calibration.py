"""Threshold sweep, calibration, and pooled out-of-fold metrics.

Reviewer concern 6 of the second review (report an operating characteristic, not
only a threshold-free score), concern 5 of the third (0.5 is not a calibrated
posterior under class weighting), and concern 2 of the third (pooled out-of-fold
figures alongside fold means, so the regimes are commensurate).

The threshold sweep is reported to show where the separating signal sits, NOT as
a recommended operating point: those thresholds were read off the evaluation
data, which is the selection the fixed 0.5 threshold exists to avoid. Choosing
an operating point for use needs an independent validation set.

Writes, under results/:
  oxa_threshold_sweep.tsv  sensitivity/specificity/PPV/NPV at thresholds 0.1-0.9
  calibration.tsv          Brier score, expected calibration error, mean prediction
  pooled_oof.tsv           pooled out-of-fold AP and ROC-AUC per representation
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score as AP, roc_auc_score as AUC,
                             brier_score_loss)

_ROOT = Path(os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
RES = _ROOT / "results"
ORDER = ["none_3mer", "freq_3mer", "aa20", "carp", "esm1b", "esm2_3b", "t5xlu50", "esm2_650m"]
NICE = {"aa20": "20-D composition", "freq_3mer": "3-mer frequency",
        "none_3mer": "3-mer TF-IDF", "carp": "CARP-640M", "esm1b": "ESM-1b",
        "esm2_3b": "ESM-2 3B", "t5xlu50": "ProtT5-XL", "esm2_650m": "ESM-2 650M"}
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
REGIMES = ["random_cv", "family_heldout", "curated_cluster_heldout", "mmseqs_cluster_heldout"]


def expected_calibration_error(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e, n = 0.0, len(y)
    for i in range(bins):
        hi = p <= 1 if i == bins - 1 else p < edges[i + 1]
        m = (p >= edges[i]) & hi
        if m.sum():
            e += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return e


def main():
    sp = pd.read_parquet(RES / "splits.parquet")
    cur = sp[sp.label_func.notna()].reset_index(drop=True)
    y = cur.label_func.to_numpy().astype(int)
    is_oxa = cur.fam2.astype(str).str.upper().eq("OXA").to_numpy()
    yo = y[is_oxa]

    # ---- OXA operating characteristics across thresholds
    rows = []
    for k in ORDER:
        f = RES / f"oof_{k}_randomforest_oxa_cluster_heldout.npy"
        if not f.exists():
            continue
        p = np.load(f)
        p = p[is_oxa] if p.shape[0] == len(y) else p
        for t in THRESHOLDS:
            pred = (p >= t).astype(int)
            tp = int(((pred == 1) & (yo == 1)).sum())
            tn = int(((pred == 0) & (yo == 0)).sum())
            fp = int(((pred == 1) & (yo == 0)).sum())
            fn = int(((pred == 0) & (yo == 1)).sum())
            rows.append(dict(representation=NICE[k], threshold=t,
                             sensitivity=round(tp / max(tp + fn, 1), 3),
                             specificity=round(tn / max(tn + fp, 1), 3),
                             PPV=round(tp / max(tp + fp, 1), 3),
                             NPV=round(tn / max(tn + fn, 1), 3),
                             negatives_found=tn, negatives_total=int((yo == 0).sum())))
    pd.DataFrame(rows).to_csv(RES / "oxa_threshold_sweep.tsv", sep="\t", index=False)
    print(f"  OXA threshold sweep: {len(rows)} rows", flush=True)

    # ---- calibration on the curated set
    cal = []
    for rg in ("family_heldout", "curated_cluster_heldout"):
        for k in ORDER:
            f = RES / f"oof_{k}_randomforest_{rg}.npy"
            if not f.exists():
                continue
            p = np.load(f)
            cal.append(dict(regime=rg, representation=NICE[k],
                            brier=round(brier_score_loss(y, p), 4),
                            ece=round(expected_calibration_error(y, p), 4),
                            mean_pred=round(p.mean(), 4), prevalence=round(y.mean(), 4)))
    pd.DataFrame(cal).to_csv(RES / "calibration.tsv", sep="\t", index=False)
    print(f"  calibration: {len(cal)} rows", flush=True)

    # ---- pooled out-of-fold, for commensurability with the fold means of Table 3
    pooled = []
    for rg in REGIMES:
        for k in ORDER:
            f = RES / f"oof_{k}_randomforest_{rg}.npy"
            if not f.exists():
                continue
            p = np.load(f)
            pooled.append(dict(regime=rg, representation=NICE[k],
                               pooled_ap=round(AP(y, p), 4), pooled_roc=round(AUC(y, p), 4)))
    pd.DataFrame(pooled).to_csv(RES / "pooled_oof.tsv", sep="\t", index=False)
    print(f"  pooled out-of-fold: {len(pooled)} rows", flush=True)
    print("done")


if __name__ == "__main__":
    main()
