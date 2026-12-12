# Carbapenemase prediction from protein language model embeddings

Code and results for *"Family membership, not function: what carbapenemase
prediction from protein language model embeddings actually measures."*

## What this study does

It asks what reported accuracies for carbapenemase prediction actually measure,
by separating prediction of carbapenem-hydrolysing **function** from recognition
of the **families** in which that function is common.

## Layout

| Directory | Contents |
| --- | --- |
| `manuscript/` | The manuscript, as Markdown, Word and PDF |
| `figures/` | Seven figures, 300 dpi PNG and vector PDF |
| `tables/` | Thirteen tables, UTF-8 CSV |
| `results/` | Every intermediate result the manuscript cites |
| `scripts/` | Numbered scripts, in execution order |
| `archive_withdrawn_2026-06/` | Superseded first analysis, kept for provenance — **do not reuse** |

## Data

Not redistributed here. Download from Zenodo
[10.5281/zenodo.14743325](https://doi.org/10.5281/zenodo.14743325)
(González Arias, Segovia & Garciarrubio, CC BY 4.0) and place
`bldb_dset.parquet` in `data/`.

## Reproducing

```bash
python scripts/10_export_slim.py          # slim export, column inventory
python scripts/12_export_all_embeddings.py # five representations + metadata
python scripts/stage1_label.py             # both label sets
python scripts/stage2_splits.py            # 70% identity clusters, splits
python scripts/stage10_withinfam_clusters.py  # within-family 90% clusters
python scripts/stage11_canonical.py <rep>  # canonical benchmark, per representation
python scripts/stage8_bj.py                # Bush-Jacoby label cross-check
python scripts/stage9_concordance.py       # label-robustness sensitivity
python scripts/shap_curated.py             # SHAP on the canonical model
python scripts/make_figures.py             # all figures
python scripts/make_tables.py              # all tables
```

Representations for `stage11_canonical.py`: `none_3mer`, `esm2_650m`, `esm1b`,
`esm2_3b`, `carp`, `t5xlu50`.

## Configuration

Every curated-label figure comes from one configuration: random forest with 500
trees, `class_weight="balanced"`, `random_state=42`; 5-fold cross-validation;
2,000 bootstrap resamples. The full-dataset comparison in §3.8 uses 100 trees and
500 resamples, declared in the Methods.

## Licence

Code MIT. The dataset is CC BY 4.0 and belongs to its authors; cite them.
