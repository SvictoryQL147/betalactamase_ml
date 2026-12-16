# Carbapenemase prediction from protein language model embeddings

Code and results for *"Family membership, not function: what carbapenemase
prediction from protein language model embeddings actually measures."*

Chukwukaidibia Onyekwere · Independent Researcher, Lagos, Nigeria ·
ORCID [0009-0004-4364-9405](https://orcid.org/0009-0004-4364-9405)

## What this study does

It asks what reported accuracies for carbapenemase prediction actually measure,
by separating prediction of carbapenem-hydrolysing **function** from recognition
of the **families** in which that function is common.

Five pretrained protein language model representations are compared against raw
3-mer composition, which uses no pretrained model, under four evaluation
regimes: random cross-validation, whole families held out, within the four
families where activity varies between members, and — for OXA — whole
90%-identity clusters held out.

## Layout

| Directory | Contents |
| --- | --- |
| `figures/` | Eight figures, 300 dpi PNG and vector PDF |
| `tables/` | Thirteen tables, UTF-8 CSV |
| `results/` | Every intermediate result the manuscript cites |
| `scripts/` | Analysis scripts; `scripts/RUN_ORDER.md` gives the order |

The manuscript itself is not in this repository. Large inputs (`data/`) and the
superseded first analysis (`archive_withdrawn_2026-06/`) are kept locally and
excluded by `.gitignore`.

## Data

Not redistributed here. Download from Zenodo
[10.5281/zenodo.14743325](https://doi.org/10.5281/zenodo.14743325)
(González Arias, Segovia & Garciarrubio, CC BY 4.0) and place
`bldb_dset.parquet` in `data/`.

## Reproducing

`scripts/RUN_ORDER.md` is the authoritative order and states which script
settles which claim in the manuscript. In outline:

```bash
python scripts/10_export_slim.py              # slim export, column inventory
python scripts/12_export_all_embeddings.py    # five representations + metadata
python scripts/stage1_label.py                # both label sets
python scripts/stage1b_family.py              # family column; self-checks its own output
python scripts/stage2_splits.py               # 70% identity clusters, splits
python scripts/stage10_withinfam_clusters.py  # within-family 90% clusters
python scripts/stage11_canonical.py <rep>     # canonical benchmark, per representation
python scripts/stage8_bj.py                   # Bush-Jacoby label cross-check
python scripts/stage9_concordance.py          # label-robustness sensitivity
python scripts/shap_curated.py                # SHAP on the canonical model
python scripts/oxa_partition_sensitivity.py   # 20 cluster-to-fold partitions
for s in split_random split_cluster split_family; do
  python scripts/full_split_benchmark.py $s   # full-dataset comparison
done
python scripts/make_tables.py                 # all tables
python scripts/make_figures.py                # all figures
```

Representations for `stage11_canonical.py`: `none_3mer`, `esm2_650m`, `esm1b`,
`esm2_3b`, `carp`, `t5xlu50`.

`scripts/rerun_pipeline.py` runs the whole curated-label analysis end to end in
one resumable process and asserts that the family-membership rule reproduces the
published counts before continuing. `scripts/claims_ledger.py` extracts every
number the manuscript quotes from the result files by named column, into
`results/claims_ledger.json`, so each figure in the text is traceable to the file
and column it came from.

Scripts resolve paths from the repository root. Set `BLML_ROOT` to override.

## Configuration

Every curated-label figure comes from one configuration: random forest with 500
trees, `class_weight="balanced"`, `random_state=42`; 5-fold cross-validation;
2,000 bootstrap resamples. Three analyses depart from it — the concordance check
(300 trees), SHAP (200 trees, single 80/20 split) and the full-dataset comparison
(100 trees, 500 resamples, single partition) — each declared in the Methods and
in `scripts/RUN_ORDER.md`.

## Note on the curated set

The curated set holds 2,204 sequences. An earlier version of this analysis had
2,183: BLDB's web export appends link text to some functional annotations
("Carbapenemase view"), and 21 entries were discarded as unreadable, among them
IMP-1, KPC-2, NDM-1, OXA-48 and VIM-2. Stripping the suffix recovers them. All
results here are from the corrected set; `tables/tableS2_label_provenance.csv`
carries both the raw and the normalised annotation for every sequence.

## Licence

Code MIT. The dataset is CC BY 4.0 and belongs to its authors; cite them.
