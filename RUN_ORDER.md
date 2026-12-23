# Reproduction order

Every number, table and figure in the manuscript comes from the scripts below,
run in this order. Each writes to `results/`; `make_tables.py` and
`make_figures.py` read only from there.

The source dataset is not in this repository. Download it from
doi:10.5281/zenodo.14743325 (CC BY 4.0) and place `bldb_dset.parquet` under
`data/`. It is ~1.2 GB; the embedding matrices exported in step 2 add ~0.7 GB.

## Pipeline

```bash
python scripts/10_export_slim.py           # 82 columns -> data/slim_for_analysis.parquet
python scripts/12_export_all_embeddings.py # per-model embedding matrices -> data/emb_*.npy

python scripts/stage1_label.py             # both label sets      -> labels.parquet, X.npy
python scripts/stage1b_family.py           # family column fam2   -> labels.parquet (in place)
python scripts/stage2_splits.py            # 70% clusters, splits -> splits.parquet
python scripts/stage5_curated.py           # curated descriptors  -> curated_meta.json
python scripts/stage8_bj.py                # Bush-Jacoby labels   -> labels.parquet, bj_stats.json
python scripts/stage9_concordance.py       # label robustness     -> concordance_sensitivity.tsv
python scripts/stage10_withinfam_clusters.py  # 90% clusters      -> curated_wf.parquet
python scripts/stage11_canonical.py        # the benchmark        -> canonical.tsv, canonical_detail_*.tsv
python scripts/shap_curated.py             # SHAP                 -> shap_curated_stats.json

for s in split_random split_cluster split_family; do
  python scripts/full_split_benchmark.py $s  # full dataset    -> benchmark_full.tsv
done

python scripts/oxa_partition_sensitivity.py   # 20 cluster-to-fold partitions
                                           #   -> oxa_partition_sensitivity.tsv / .json

python scripts/make_tables.py              # tables 1-8 and S1-S6 (superseded: see below)
python scripts/make_figures.py             # figures/*.png and *.pdf (superseded: see below)
python scripts/make_figure2.py             # Figure 2, from the six-decimal fold metrics
python scripts/make_supplementary_tables.py # tables S7-S16, from results/
python build_documents.py                  # manuscript + supplement, .docx and .pdf
```

`scripts/rerun_pipeline.py` reruns the whole curated-label analysis end to end in
one process (`labels | clusters | splits | canonical <repr> | concordance | shap |
table7`), resuming from whatever it already wrote. It is the script that produced
the corrected results in `results/`, and it asserts that the family-membership
rule reproduces the published counts on the full dataset before going further.
`scripts/claims_ledger.py` extracts every number the manuscript quotes from those
result files by named column, into `results/claims_ledger.json`, so each figure in
the text can be traced to the file and column it came from.

`stage1b_family.py` self-checks its output against the published curated set
and exits non-zero if the family rule does not reproduce it.

## Which script settles which claim

| Manuscript | Source file | Script |
|---|---|---|
| §3.1 label agreement, 71.7% | `stats_labels.json` | `rerun_pipeline.py labels` |
| §3.1 label-set composition | `stats_labels.json` | `rerun_pipeline.py labels` |
| §3.2 Table 2, mixed families | `labels.parquet` | `stage1b_family.py` |
| §3.3 clustering, 94.3% leakage | `stage2_stats.json` | `stage2_splits.py` |
| §3.4 Table 3, Figure 2 | `canonical.tsv` | `stage11_canonical.py` |
| §3.5 Table 4, Figure 3 | `canonical_detail_*_within_mixed_*.tsv` | `stage11_canonical.py`, `make_detail_and_tables.py` |
| §3.6 Table 5, Figure 4 | `canonical_detail_*_oxa_cluster_heldout_*.tsv` | `stage11_canonical.py`, `make_detail_and_tables.py` |
| §3.6 Figure S4, partition sensitivity | `oxa_partition_sensitivity.tsv` | `oxa_partition_sensitivity.py` |
| §3.6 within-family clusters | `wf_cluster_stats.json` | `stage10_withinfam_clusters.py` |
| §3.7 Table 6, Table S5 | `concordance_sensitivity.tsv`, `concordance_stats.json` | `stage9_concordance.py` |
| §3.7 Bush-Jacoby counts | `stats_labels.json`, `concordance_stats.json` | `stage8_bj.py`, `rerun_pipeline.py concordance` |
| §3.8 Table 7 | `benchmark_full.tsv` | `full_split_benchmark.py` |
| §3.9 Figure S3, Table S6 | `shap_curated_stats.json`, `shap_curated_top50.tsv` | `shap_curated.py` |

## Configurations

`stage11_canonical.py` is the reference configuration for the curated-label
analyses: random forest with 500 trees, logistic regression with
`max_iter=5000`, both `class_weight="balanced"`, five-fold cross-validation,
2,000 bootstrap resamples, `random_state=42` throughout.

Three analyses depart from it, as §2.4 of the manuscript states:

- `stage9_concordance.py` (Table 6) uses 300 trees.
- `shap_curated.py` (§3.9) uses 200 trees on a single stratified 80/20 split.
- `full_split_benchmark.py` (§3.8) uses 100 trees, 500 bootstrap resamples
  and a single train/validation/test partition, with `min_df=3` for the 3-mer
  baseline.

## Review-response analyses

These were added in response to peer review and produce the results in §3.3,
§3.4, §3.6 and §3.8 of the current manuscript. Run them after `rerun_pipeline.py`,
which writes `results/splits.parquet` and the out-of-fold prediction files they
read. Each takes `BLML_ROOT` to point at a repository checkout.

| Script | Produces | External requirement |
|---|---|---|
| `mmseqs_clustering.py` | `threshold_sensitivity.tsv`, `clustering_validation.json`, `oxa_clustering_validation.json`, cluster labels under `results/mmseqs/` | MMseqs2 20.ae60e (`conda install -c bioconda mmseqs2`) |
| `mmseqs_cluster_cv.py` | `mmseqs_cluster_cv.tsv` — the cluster-held-out benchmark on MMseqs2 clusters. Differs from `curated_cluster_cv.py` only in which cluster vector it reads | MMseqs2 output above |
| `alignment_baseline.py` | `alignment_baseline.tsv`, `alignment_baseline_folds.tsv`, `alignment_within_family.tsv` | BLAST+ 2.17.0+ and DIAMOND 2.2.9 (`conda install -c bioconda blast diamond`) |
| `pairwise_multiplicity.py` | `pairwise_multiplicity.tsv` — paired cluster-level bootstrap with Benjamini-Hochberg and Holm adjustment | none |
| `classB_and_selection.py` | `classB_direct_baseline.json`, `crosstab_class_by_label.tsv`, `nonB_positives_by_family.tsv`, `curated_selection_flow.tsv`, `curated_vs_excluded_by_class.tsv` | none |
| `threshold_and_calibration.py` | `oxa_threshold_sweep.tsv`, `calibration.tsv`, `pooled_oof.tsv` | none |
| `make_figure2.py` | `figures/fig2_representations_by_regime.{png,pdf}` | none |
| `nonB_recovery.py` | `nonB_recovery.tsv`, `nonB_recovery_by_family.tsv` — how many of the 393 non-class-B positives each Table 8 configuration recovers, by split. Reproduces Table 8's average precision as a check | none |
| `make_supplementary_tables.py` | `tables/tableS7`–`tableS17` from the files in `results/`. Run it after the scripts above, since it only copies and reshapes what they write | none |

To rebuild every figure, table and document from `results/` in one command, without
re-running any analysis:

```bash
bash scripts/reproduce_outputs.sh
```

`canonical_fold_metrics_precise.tsv` recomputes every fold mean and standard
deviation from the stored out-of-fold predictions at six decimal places.
Table 3 and Figure 2 are both generated from it. This is not cosmetic: the
four-decimal values in `canonical_with_baselines.tsv` round a second time when
formatted to three places, and three published cells were one digit wrong
before this file existed. Any new table or figure should read from it.

## Superseded scripts

`00_audit_columns.py`, `01_label_carbapenemase_v2.py`, `02_build_splits.py`,
`03_benchmark.py`, `04_shap_reported_model.py` and `stage7_all_embeddings.py`
belong to earlier iterations and produce none of the reported numbers. They are
kept for provenance. Do not run them to reproduce the paper.

`make_tables.py` and `make_figures.py` are also superseded: they predate the
three no-pretraining baselines, the cluster-held-out regimes and the alignment
comparator, and they still label the 3-mer TF-IDF vectoriser "3-mer
composition". Both now exit with a notice rather than overwrite current output;
set `BLML_ALLOW_SUPERSEDED=1` to run them anyway. Figures 1, 3 and 4 are
unchanged from `make_figures.py` and can still be produced that way; Figure 2
comes from `make_figure2.py`.

Figures were generated on Linux. Matplotlib's text metrics differ across
platforms, so regenerating them elsewhere can change label placement even
though the underlying numbers are identical.
