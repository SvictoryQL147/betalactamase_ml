"""Table 3: average precision by representation and regime, with the comparator.

Supersedes the Table 3 produced by make_tables.py. Reads
canonical_fold_metrics_precise.tsv rather than canonical_with_baselines.tsv:
the latter stores four decimals, which round a second time when formatted to
three places, and three published cells were one digit wrong that way.

Writes tables/table3_performance_by_representation.csv.
"""
import os
from pathlib import Path

import pandas as pd

_ROOT = Path(os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
RES = _ROOT / "results"
TAB = _ROOT / "tables"
TAB.mkdir(exist_ok=True)

NICE = {"aa20": "20-D composition", "freq_3mer": "3-mer frequency",
        "none_3mer": "3-mer TF-IDF", "carp": "CARP-640M", "esm1b": "ESM-1b",
        "esm2_3b": "ESM-2 3B", "t5xlu50": "ProtT5-XL", "esm2_650m": "ESM-2 650M"}
ORDER = ["aa20", "freq_3mer", "none_3mer", "carp", "esm1b", "esm2_3b", "t5xlu50", "esm2_650m"]
COLS = ["Random CV, AP", "Families held out, AP mean", "Families held out, AP SD",
        "Families held out, balanced acc.", "Clusters held out, AP mean",
        "Clusters held out, AP SD", "Clusters held out, balanced acc."]


def main():
    rnd = pd.read_csv(RES / "canonical_with_baselines.tsv", sep="\t")
    rnd = rnd[(rnd.model == "randomforest") & (rnd.regime == "random_cv")].set_index("representation")
    P = pd.read_csv(RES / "canonical_fold_metrics_precise.tsv", sep="\t")
    fam = P[P.regime == "family_heldout"].set_index("representation")
    clu = P[P.regime == "curated_cluster_heldout"].set_index("representation")
    AL = pd.read_csv(RES / "alignment_baseline_folds.tsv", sep="\t").set_index(["tool", "regime"])
    PO = pd.read_csv(RES / "alignment_baseline.tsv", sep="\t").set_index(["tool", "regime"])

    rows = []
    for k in ORDER:
        n = NICE[k]
        rows.append(dict(zip(["Representation"] + COLS, [
            n, f"{rnd.loc[k].ap:.4f}",
            f"{fam.loc[n].ap_fold_mean:.3f}", f"{fam.loc[n].ap_fold_sd:.3f}",
            f"{fam.loc[n].bacc_fold_mean:.3f}",
            f"{clu.loc[n].ap_fold_mean:.3f}", f"{clu.loc[n].ap_fold_sd:.3f}",
            f"{clu.loc[n].bacc_fold_mean:.3f}"])))
    for t in ("BLASTP", "DIAMOND"):
        f_, c_ = AL.loc[(t, "family_heldout")], AL.loc[(t, "curated_cluster_heldout")]
        rows.append(dict(zip(["Representation"] + COLS, [
            f"{t} (comparator)", f"{PO.loc[(t, 'random_cv')].AP:.4f}",
            f"{f_.ap_fold_mean:.3f}", f"{f_.ap_fold_sd:.3f}", f"{f_.bacc_fold_mean:.3f}",
            f"{c_.ap_fold_mean:.3f}", f"{c_.ap_fold_sd:.3f}", f"{c_.bacc_fold_mean:.3f}"])))

    out = TAB / "table3_performance_by_representation.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  {out.name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
