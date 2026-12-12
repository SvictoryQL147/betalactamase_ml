"""
12_export_all_embeddings.py
---------------------------
Export (a) the scalar metadata columns needed for the Bush-Jacoby label
cross-check and (b) each of the four remaining language-model embedding sets,
one .npy file at a time so peak memory stays manageable.

Row order is identical to data/slim_for_analysis.parquet and to the source
parquet, so the arrays line up with the labels already computed.

Run:  python scripts/12_export_all_embeddings.py
Out:  data/meta_extra.csv.gz        (~4 MB)
      data/emb_esm1b.npy           (~151 MB)
      data/emb_esm2_3b.npy         (~302 MB)
      data/emb_carp.npy            (~151 MB)
      data/emb_t5xlu50.npy         (~121 MB)
"""

import gc
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SRC = Path("data/bldb_dset.parquet")
OUTD = Path("data"); OUTD.mkdir(exist_ok=True)

pf = pq.ParquetFile(SRC)
names = set(pf.schema_arrow.names)
print(f"{pf.metadata.num_rows} rows\n")

# ---------- (a) metadata for the Bush-Jacoby cross-check ----------
META = ["seq_id", "protein_name", "phenotype", "functional_info",
        "pass_the_filter", "is_clust_rep_30", "is_clust_rep_60", "is_clust_rep_90",
        "top_fam", "protein_family_filename", "superfamily", "ambler_class",
        "bla_subclass", "bla_class", "length", "gene", "subfamily",
        "alternative_protein_name", "source", "pubmed_id"]
keep = [c for c in META if c in names]
out = OUTD / "meta_extra.csv.gz"
if out.exists():
    print(f"skip {out.name} (exists)")
else:
    df = pf.read(columns=keep).to_pandas()
    df.to_csv(out, index=False, compression="gzip")
    print(f"wrote {out.name}  ({out.stat().st_size/1e6:.1f} MB)  cols={len(keep)}")
    if "phenotype" in df.columns:
        print("\nphenotype value counts (Bush-Jacoby groups):")
        print(df["phenotype"].astype("string").value_counts(dropna=False).head(28).to_string())
    del df; gc.collect()

# ---------- (b) the other embedding sets, one at a time ----------
for col in ["esm1b", "esm2_3b", "carp", "t5xlu50"]:
    if col not in names:
        print(f"\n{col}: not in this file, skipping")
        continue
    dest = OUTD / f"emb_{col}.npy"
    if dest.exists():
        print(f"\nskip {dest.name} (exists)")
        continue
    print(f"\nreading {col} ...", flush=True)
    s = pf.read(columns=[col]).to_pandas()[col]
    X = np.stack(s.values).astype(np.float32)
    np.save(dest, X)
    print(f"  {dest.name}: {X.shape} float32  ({dest.stat().st_size/1e6:.0f} MB)")
    del s, X; gc.collect()

print("\nDone. Tell Claude, and paste the phenotype value counts above.")
