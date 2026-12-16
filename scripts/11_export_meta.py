"""
11_export_meta.py
-----------------
Dump the scalar metadata columns the first export missed. Small and fast:
no embeddings are touched, so this takes seconds.

Two column groups turned out to matter and were not in slim_for_analysis:

  phenotype          Bush-Jacoby functional group (2f, 3a, 2df = carbapenemase)
  is_clust_rep_*     the source paper's own clustering at 30/60/90% identity,
                     which removes the need for our k-mer clustering proxy

Run:  python scripts/11_export_meta.py
Out:  data/meta_extra.csv.gz
"""

from pathlib import Path
import pyarrow.parquet as pq

WANT = [
    "seq_id", "#name", "seq", "length",
    "phenotype", "functional_info", "uniprotDescription",
    "bla_class", "bla_subclass", "ambler_class", "superfamily",
    "protein_family", "protein_family_filename", "top_fam",
    "subfamily", "protein_name", "alternative_protein_name",
    "pass_the_filter", "is_clust_rep_30", "is_clust_rep_60", "is_clust_rep_90",
    "source", "pubmed_id", "gene", "Genus", "Species",
]

pf = pq.ParquetFile("data/bldb_dset.parquet")
have = [c for c in WANT if c in pf.schema_arrow.names]
missing = [c for c in WANT if c not in have]
print(f"exporting {len(have)} columns")
if missing:
    print("not present:", missing)

df = pf.read(columns=have).to_pandas()
out = Path("data/meta_extra.csv.gz")
df.to_csv(out, index=False, compression="gzip")
print(f"\nWrote {out}  ({out.stat().st_size/1e6:.1f} MB)")

# Quick look at the two columns that decide the labelling strategy.
for c in ("functional_info", "phenotype"):
    if c in df.columns:
        print(f"\n--- {c} ---")
        print(df[c].astype("string").value_counts(dropna=False).head(30).to_string())

if "is_clust_rep_90" in df.columns:
    print("\n--- cluster representatives ---")
    for c in ("is_clust_rep_30", "is_clust_rep_60", "is_clust_rep_90"):
        if c in df.columns:
            print(f"{c}: {(df[c].astype('string')=='yes').sum()} representatives")
print("\nDone. Tell Claude.")
