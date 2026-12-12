"""
00_audit_columns.py
-------------------
Inventory every column in the BLDB-derived dataset and find the ones that
could ground the carbapenemase label in MEASURED FUNCTION rather than in
family-name string matching.

Why this matters: the current pipeline labels a sequence positive if its
family name contains one of ~24 strings. The manuscript then claims the
labels come from experimental annotation. Those are not the same thing,
and a reviewer will check. The Zenodo record (10.5281/zenodo.14743325)
ships 82 columns including BLDB functional annotations -- if any of them
carry hydrolysis or substrate-profile information, the label should come
from there.

Run:  python scripts/00_audit_columns.py
Out:  results/audit_columns.txt
"""

import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

DATA = Path("data/bldb_dset.parquet")
OUT = Path("results/audit_columns.txt")
OUT.parent.mkdir(parents=True, exist_ok=True)

pf = pq.ParquetFile(DATA)
schema = pf.schema_arrow
names = list(schema.names)

lines = []
lines.append(f"rows: {pf.metadata.num_rows}")
lines.append(f"columns: {len(names)}")
lines.append("")
lines.append("=== ALL COLUMNS (name :: arrow type) ===")
for n in names:
    lines.append(f"{n} :: {schema.field(n).type}")

# Columns that might encode measured activity / substrate profile.
PATTERNS = [
    "activ", "hydrol", "substrat", "pheno", "mic", "carbapen", "imipen",
    "meropen", "ertapen", "doripen", "kcat", "km", "kinetic", "profile",
    "function", "annotation", "bush", "jacoby", "group", "class", "family",
    "subfamily", "name", "ec_", "go_",
]
candidates = [n for n in names if any(p in n.lower() for p in PATTERNS)]

lines.append("")
lines.append("=== CANDIDATE LABEL / GROUPING COLUMNS ===")
for n in candidates:
    lines.append(f"  {n}")

# Read only the small (non-embedding) candidate columns and profile them.
embedding_like = re.compile(r"esm|carp|prot(t|_)|embed", re.I)
small = [n for n in candidates if not embedding_like.search(n)]

if small:
    df = pf.read(columns=small).to_pandas()
    lines.append("")
    lines.append("=== VALUE PROFILES (top 25 per candidate column) ===")
    for n in small:
        s = df[n]
        lines.append("")
        lines.append(f"--- {n} ---")
        lines.append(f"dtype={s.dtype}  non-null={s.notna().sum()}  "
                     f"null={s.isna().sum()}  unique={s.nunique(dropna=True)}")
        try:
            vc = s.astype("string").value_counts(dropna=True).head(25)
            for k, v in vc.items():
                k_short = (k[:110] + "...") if isinstance(k, str) and len(k) > 110 else k
                lines.append(f"    {v:>7}  {k_short}")
        except Exception as exc:  # unhashable / nested types
            lines.append(f"    (could not tabulate: {exc})")

    # Explicitly hunt for any free-text column mentioning a carbapenem.
    lines.append("")
    lines.append("=== FREE-TEXT COLUMNS MENTIONING A CARBAPENEM ===")
    carba_rx = re.compile(r"imipenem|meropenem|ertapenem|doripenem|carbapenem", re.I)
    for n in small:
        s = df[n]
        if s.dtype == object or str(s.dtype) == "string":
            try:
                hits = s.astype("string").str.contains(carba_rx, na=False).sum()
            except Exception:
                continue
            if hits:
                lines.append(f"  {n}: {hits} rows mention a carbapenem")
                ex = s.astype("string")[s.astype("string").str.contains(carba_rx, na=False)].head(3)
                for e in ex:
                    lines.append(f"      e.g. {str(e)[:200]}")

OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {OUT}")
print("\nNEXT: if any column carries measured carbapenem hydrolysis, relabel from it")
print("      (01_label_carbapenemase_v2.py, LABEL_MODE='function') instead of family names.")
