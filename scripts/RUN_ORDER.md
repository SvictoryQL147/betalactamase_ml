# Revision pipeline — run in this order

The numbered scripts replace the ad-hoc ones and produce every number the
revised manuscript needs. Nothing in the revised draft should be typed from
memory; each figure quotes a file in `results/`.

```bash
# optional but strongly preferred — real identity clustering
conda install -c bioconda mmseqs2 -y

python scripts/00_audit_columns.py          # can the labels be grounded in function?
python scripts/01_label_carbapenemase_v2.py # corrected labels + audit trail
python scripts/02_build_splits.py           # random / cluster / family splits
python scripts/03_benchmark.py              # baselines, PR-AUC, bootstrap CIs
python scripts/04_shap_reported_model.py    # SHAP from the model actually reported
```

## What each output settles

| Output | Manuscript claim it settles |
|---|---|
| `results/audit_columns.txt` | whether labels can come from measured hydrolysis instead of family names |
| `results/label_diff_vs_v1.txt` | the exact number of labels that changed, for Methods |
| `results/splits.parquet` | that near-duplicates were not split across train/test |
| `results/benchmark.tsv` | whether ESM-2 beats a k-mer baseline, and by how much |
| `results/benchmark_report.txt` | the three-split comparison that replaces the single 0.994 |
| `results/shap_values_top50.tsv` | the real top dimensions and mean \|SHAP\| values |

## The decision point

After `03_benchmark.py`, look at `split_family` and `split_cluster`:

- **Performance holds up.** You have a much stronger paper than the current
  draft. Lead with the family-held-out result, because that is the one that
  supports "detects divergent variants".
- **Performance collapses.** That is still publishable and still interesting,
  but it is a different paper: ESM-2 embeddings recover β-lactamase family
  identity, and carbapenemase prediction on a random split is largely a
  restatement of family membership. Say that. It is an honest negative
  result and it is more useful to the field than an inflated 0.994.

Either way the revised draft is written so that the numbers slot in and the
claims already match whichever outcome you get.

## Things no script can fix

- The affiliation and ORCID placeholders.
- Reference [12] carries an invented DOI (`10.1101/2026.05.23.123456`).
  Remove it or replace it with the real identifier once the preprint is
  actually posted. Do not submit anything with a fabricated DOI in it.
- References [13]–[25] are not cited anywhere in the text.
- The dataset's own paper (González Arias, Segovia & Garciarrubio, UNAM,
  Zenodo 10.5281/zenodo.14743325) is not cited at all, only the Zenodo DOI
  and the original BLDB paper. The ESM-2 embeddings you use are their work
  and their paper covers adjacent ground, so it needs citing and
  distinguishing.
