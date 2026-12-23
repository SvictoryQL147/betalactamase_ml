"""Build supplementary tables S7-S16 in tables/ from the stored files in results/.

These tables were previously assembled by hand, which left no record of how each
one was produced and let one of them (S16) ship with a scalar broadcast across
every column. Everything here is a direct read of a results/ file, so the whole
supplement regenerates from the repository.

Run from the repository root:

    python scripts/make_supplementary_tables.py

Each table is written only if its source exists; the script reports what it
wrote and exits non-zero if any source is missing.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
TAB = ROOT / "tables"
TAB.mkdir(exist_ok=True)

# Supplementary tables that are a straight copy of one results/ file.
COPY = {
    "tableS7_oxa_threshold_sweep.csv": "oxa_threshold_sweep.tsv",
    "tableS8_calibration.csv": "calibration.tsv",
    "tableS9_clustering_thresholds.csv": "threshold_sensitivity.tsv",
    "tableS10_paired_bootstrap.csv": "pairwise_multiplicity.tsv",
    "tableS11_mmseqs_benchmark.csv": "mmseqs_cluster_cv.tsv",
    "tableS12b_class_label_crosstab.csv": "crosstab_class_by_label.tsv",
    "tableS12c_nonB_positives_by_family.csv": "nonB_positives_by_family.tsv",
    "tableS13b_alignment_within_family.csv": "alignment_within_family.tsv",
    "tableS14_pooled_oof.csv": "pooled_oof.tsv",
    "tableS15_selection_flow.csv": "curated_selection_flow.tsv",
    "tableS15b_curated_vs_excluded.csv": "curated_vs_excluded_by_class.tsv",
    "tableS17_nonB_recovery.csv": "nonB_recovery.tsv",
    "tableS17b_nonB_recovery_by_family.csv": "nonB_recovery_by_family.tsv",
}

missing = []
written = []


def need(name):
    p = RES / name
    if not p.exists():
        missing.append(name)
        return None
    return p


def write(df, name):
    df.to_csv(TAB / name, index=False)
    written.append((name, df.shape))


for out_name, src in COPY.items():
    p = need(src)
    if p is not None:
        write(pd.read_csv(p, sep="\t"), out_name)

# S12: the class-B direct baseline, a flat metric/value table.
p = need("classB_direct_baseline.json")
if p is not None:
    d = json.loads(p.read_text())
    write(pd.DataFrame({"metric": list(d), "value": list(d.values())}),
          "tableS12_classB_baseline.csv")

# S13: pooled alignment metrics joined to the fold-level summary.
pb, pf = need("alignment_baseline.tsv"), need("alignment_baseline_folds.tsv")
if pb is not None and pf is not None:
    base = pd.read_csv(pb, sep="\t")
    folds = pd.read_csv(pf, sep="\t")
    write(base.merge(folds, on=["tool", "regime"], how="left"),
          "tableS13_alignment_baseline.csv")

# S16: the OXA 90%-identity clustering compared between the two methods.
# The adjusted Rand index describes the pair of partitions, not either one, so
# it is a single value and is reported in the caption rather than as a row.
# Writing it as a row previously broadcast it across all six count columns.
p = need("oxa_clustering_validation.json")
if p is not None:
    d = json.loads(p.read_text())
    cols = ["clusters", "largest", "singletons", "label_mixed",
            "clusters_with_negative", "negatives_in_top3"]
    s16 = pd.DataFrame(
        [{"partition": k, **{c: int(d[k][c]) for c in cols}}
         for k in ("proxy", "mmseqs")])
    write(s16, "tableS16_oxa_clustering_validation.csv")
    print(f"  adjusted Rand index between the two partitions: "
          f"{d['adjusted_rand']:.4f}  (stated in the Table S16 caption)")

for name, shape in written:
    print(f"  {name}  {shape[0]} rows x {shape[1]} cols")
if missing:
    print(f"\nmissing sources in results/: {missing}", file=sys.stderr)
    sys.exit(1)
print(f"\n{len(written)} supplementary tables written to {TAB}")
