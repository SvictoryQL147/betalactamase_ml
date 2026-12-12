"""
10_export_slim.py  (v2 - robust)
--------------------------------
Export a slimmed copy of the dataset so the analysis can run off-machine,
plus a column inventory.

v2 fixes: column types are now classified from the Arrow schema rather than
inferred from values, so list/array columns (the other language models'
embeddings, secondary-structure annotations) are skipped instead of crashing
value_counts. Every profiling step is also individually guarded.

Run:  python scripts/10_export_slim.py
Out:  data/slim_for_analysis.parquet
      results/audit_columns.txt
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SRC = Path("data/bldb_dset.parquet")
OUT = Path("data/slim_for_analysis.parquet")
AUDIT = Path("results/audit_columns.txt")
AUDIT.parent.mkdir(parents=True, exist_ok=True)
OUT.parent.mkdir(parents=True, exist_ok=True)

pf = pq.ParquetFile(SRC)
schema = pf.schema_arrow
names = list(schema.names)
print(f"{pf.metadata.num_rows} rows, {len(names)} columns\n")


def is_arraylike(t):
    return (pa.types.is_list(t) or pa.types.is_large_list(t)
            or pa.types.is_fixed_size_list(t) or pa.types.is_struct(t)
            or pa.types.is_map(t))


scalar_cols, array_cols = [], []
print("=== COLUMN TYPES ===")
for n in names:
    t = schema.field(n).type
    tag = "ARRAY " if is_arraylike(t) else "scalar"
    print(f"  [{tag}] {n} :: {t}")
    (array_cols if is_arraylike(t) else scalar_cols).append(n)
print(f"\n{len(scalar_cols)} scalar, {len(array_cols)} array-valued\n")

lines = [f"rows: {pf.metadata.num_rows}", f"columns: {len(names)}", "",
         "=== ALL COLUMNS (name :: arrow type :: kind) ==="]
for n in names:
    t = schema.field(n).type
    lines.append(f"{n} :: {t} :: {'array' if is_arraylike(t) else 'scalar'}")

# ------------------------------------------------- profile scalar columns only
print("Reading scalar columns for the inventory ...")
meta = pf.read(columns=scalar_cols).to_pandas()

CARBA_RX = re.compile(r"imipenem|meropenem|ertapenem|doripenem|carbapenem", re.I)
carba_cols = []

lines += ["", "=== VALUE PROFILES (scalar columns, top 20 each) ==="]
print("\n=== SCALAR COLUMN PROFILES ===")
for n in scalar_cols:
    s = meta[n]
    lines.append("")
    lines.append(f"--- {n} ---")
    try:
        nn = int(s.notna().sum())
    except Exception:
        nn = -1
    try:
        nu = int(s.nunique(dropna=True))
    except Exception:
        nu = -1
    lines.append(f"dtype={s.dtype}  non-null={nn}  unique={nu}")
    print(f"\n--- {n} (dtype={s.dtype}, non-null={nn}, unique={nu}) ---")
    try:
        ss = s.astype("string")
    except Exception as exc:
        lines.append(f"    (not convertible to string: {exc})")
        continue
    try:
        vc = ss.value_counts(dropna=True).head(20)
        for k, v in vc.items():
            ks = str(k)
            txt = f"    {v:>7}  {ks[:120] + '...' if len(ks) > 120 else ks}"
            lines.append(txt)
            if nu <= 60:
                print(txt)
        if nu > 60:
            print(f"    (top 5) " + " | ".join(f"{str(k)[:40]}={v}" for k, v in vc.head(5).items()))
    except Exception as exc:
        lines.append(f"    (not tabulatable: {exc})")
    try:
        hits = int(ss.str.contains(CARBA_RX, na=False).sum())
    except Exception:
        hits = 0
    if hits:
        carba_cols.append(n)

lines += ["", "=== SCALAR COLUMNS MENTIONING A CARBAPENEM ==="]
print("\n=== COLUMNS MENTIONING A CARBAPENEM ===")
if carba_cols:
    for n in carba_cols:
        ss = meta[n].astype("string")
        m = ss.str.contains(CARBA_RX, na=False)
        lines.append(f"  {n}: {int(m.sum())} rows")
        print(f"  {n}: {int(m.sum())} rows")
        for e in ss[m].head(3):
            lines.append(f"      e.g. {str(e)[:220]}")
            print(f"      e.g. {str(e)[:160]}")
else:
    lines.append("  none")
    print("  none  <- labels cannot be grounded in measured hydrolysis from this release")

AUDIT.write_text("\n".join(lines), encoding="utf-8")
print(f"\nWrote {AUDIT}")

# ----------------------------------------------------------------- export
WANT = ["seq", "sequence", "bla_class", "class", "protein_family", "family",
        "subfamily", "protein_name", "name", "organism", "gtdb_taxonomy", "taxonomy"]
keep_meta = [c for c in dict.fromkeys(WANT + carba_cols)
             if c in scalar_cols]

emb = ([n for n in array_cols if re.search(r"esm.?2.*650|esm2_650", n, re.I)]
       or [n for n in array_cols if re.search(r"esm.?2", n, re.I)]
       or [n for n in array_cols if re.search(r"esm", n, re.I)])
if not emb:
    raise SystemExit(f"No ESM embedding column found among: {array_cols}")
EMB = emb[0]
print(f"\nEmbedding column: {EMB}")
print(f"Metadata kept:    {keep_meta}")

out = meta[keep_meta].copy()

print("Reading embeddings ...")
e = pf.read(columns=[EMB]).to_pandas()[EMB]
X = np.stack(e.values).astype(np.float32)
print(f"  {X.shape} {X.dtype}  ({X.nbytes / 1e6:.0f} MB in memory)")

tbl = pa.Table.from_pandas(out, preserve_index=False)
tbl = tbl.append_column(
    "esm2_650m",
    pa.FixedSizeListArray.from_arrays(
        pa.array(X.reshape(-1), type=pa.float32()), X.shape[1]),
)
pq.write_table(tbl, OUT, compression="zstd", compression_level=3)

mb = OUT.stat().st_size / 1e6
print(f"\nWrote {OUT}  ({mb:.0f} MB)")
if mb > 390:
    print("!! Over the 400 MB cap - tell Claude the size and we will split it.")
print("\nDone. Tell Claude the file is ready, and paste the COLUMN TYPES block above.")
