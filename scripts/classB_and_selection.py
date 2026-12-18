"""Class B as a direct predictor, and how the curated set was selected.

Reviewer concerns 1 and 8 of the third review.

Concern 1: showing that a class-B classifier reproduces the carbapenemase
classifier's predictions is not the same as showing class B predicts the labels.
This evaluates class-B membership directly against the family-derived labels and
cross-tabulates label by Ambler class, so the residual — the non-class-B
positives the models do learn — is visible.

Concern 8: the curated set is selected by availability of one BLDB field, not by
sampling. This records the exclusion counts and the coverage by Ambler class.

Writes, under results/:
  classB_direct_baseline.json       confusion matrix and metrics
  crosstab_class_by_label.tsv       label by Ambler class
  nonB_positives_by_family.tsv      the non-class-B positives, by family
  curated_selection_flow.tsv        exclusion counts
  curated_vs_excluded_by_class.tsv  curated-set coverage by Ambler class
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score, confusion_matrix,
                             precision_score, recall_score, balanced_accuracy_score,
                             accuracy_score)

_ROOT = Path(os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
RES = _ROOT / "results"


def main():
    sp = pd.read_parquet(RES / "splits.parquet")
    cl = sp.bla_class.astype(str).str.strip().str.lower()
    is_b = cl.str.match(r"^class_b[123]?$").to_numpy()
    y = sp.label_v2.to_numpy().astype(int)

    # ---- class B used directly as a predictor of the family-derived label
    tn, fp, fn, tp = confusion_matrix(y, is_b.astype(int)).ravel()
    res = dict(n=int(len(y)), positives=int(y.sum()), class_B=int(is_b.sum()),
               TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn),
               precision=round(precision_score(y, is_b), 4),
               recall=round(recall_score(y, is_b), 4),
               specificity=round(tn / (tn + fp), 4),
               balanced_accuracy=round(balanced_accuracy_score(y, is_b), 4),
               accuracy=round(accuracy_score(y, is_b), 4),
               average_precision=round(average_precision_score(y, is_b.astype(float)), 4),
               roc_auc=round(roc_auc_score(y, is_b.astype(float)), 4),
               prevalence=round(float(y.mean()), 4))
    (RES / "classB_direct_baseline.json").write_text(json.dumps(res, indent=1))
    print(f"  class B alone: precision {res['precision']}, recall {res['recall']}, "
          f"AP {res['average_precision']}; misses {res['FN']} positives", flush=True)

    ct = pd.crosstab(sp.bla_class.astype(str), y, margins=True)
    ct.columns = [*map(str, ct.columns[:-1]), "All"]
    ct["pct_positive"] = (100 * ct["1"] / ct["All"]).round(1)
    ct.to_csv(RES / "crosstab_class_by_label.tsv", sep="\t")

    nb = sp[(y == 1) & ~is_b]
    nb.fam2.astype(str).value_counts().rename("n").to_frame().to_csv(
        RES / "nonB_positives_by_family.tsv", sep="\t")
    print(f"  the {len(nb)} non-class-B positives span "
          f"{nb.fam2.astype(str).nunique()} families", flush=True)

    # ---- how the curated set was selected
    fi = sp.functional_info.astype(str).str.strip()
    has_ann = (~sp.functional_info.isna()) & (fi != "") & (fi.str.lower() != "nan")
    has_lab = sp.label_func.notna()
    cur = sp[has_lab]
    flow = pd.DataFrame([
        dict(step="All sequences in the source release", n=int(len(sp))),
        dict(step="Carrying a BLDB functional-annotation string", n=int(has_ann.sum())),
        dict(step="Annotation maps to carbapenemase or non-carbapenemase (curated set)",
             n=int(has_lab.sum())),
        dict(step="  of which carbapenemase", n=int(cur.label_func.sum())),
        dict(step="  of which non-carbapenemase", n=int((cur.label_func == 0).sum())),
        dict(step="Excluded: no functional annotation", n=int((~has_ann).sum())),
        dict(step="Excluded: annotation present but not mappable",
             n=int((has_ann & ~has_lab).sum())),
    ])
    flow.to_csv(RES / "curated_selection_flow.tsv", sep="\t", index=False)

    comp = pd.crosstab(sp.bla_class.astype(str), np.where(has_lab, "curated", "excluded"))
    comp["pct_of_class_curated"] = (100 * comp["curated"] / comp.sum(axis=1)).round(1)
    comp.to_csv(RES / "curated_vs_excluded_by_class.tsv", sep="\t")
    print("  curated-set coverage by class:",
          comp.pct_of_class_curated.to_dict(), flush=True)
    print("done")


if __name__ == "__main__":
    main()
