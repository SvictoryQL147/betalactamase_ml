"""
01_label_carbapenemase_v2.py
----------------------------
Corrected labelling, replacing scripts/label_carbapenemase.py.

Three defects fixed:

1. SUBSTRING COLLISIONS. The old rule used `if cf in fam` on lowercased text.
   'oxa-24' also matches OXA-240 / OXA-247; 'ges', 'sme', 'aim', 'imi' match
   any family string that happens to contain those three letters. Now matched
   with word/number boundaries so OXA-24 does not swallow OXA-247.

2. GES LABELLED WHOLESALE. GES-1 is an ESBL that spares carbapenems; only the
   position-170 variants (G170S/G170N: GES-2, -4, -5, -6, -11, -14, -18, -20)
   show appreciable carbapenemase activity. Labelling every GES positive
   injects known-wrong positives. GES is now variant-specific.

3. OXA-51 TREATED AS A FULL CARBAPENEMASE. OXA-51 is intrinsic in
   A. baumannii with weak carbapenemase activity; whether it belongs in the
   positive class is a judgement call, so it is now a switch
   (INCLUDE_WEAK_OXA) you set deliberately and report, not a silent default.

Also emits a diff against the old labels so the manuscript can state exactly
how many sequences changed class and why.

Run:  python scripts/01_label_carbapenemase_v2.py
Out:  data/bldb_labelled.parquet          (label column: carbapenemase)
      results/label_audit.tsv             (per-sequence label provenance)
      results/label_diff_vs_v1.txt        (what changed and why)
"""

import re
from pathlib import Path

import pandas as pd

DATA = Path("data/bldb_dset.parquet")
OUT_PARQUET = Path("data/bldb_labelled.parquet")
Path("results").mkdir(parents=True, exist_ok=True)

# Set deliberately; whichever you choose, state it in Methods.
INCLUDE_WEAK_OXA = False   # OXA-51-like: weak/intrinsic carbapenemase activity

# Families where essentially all characterised members hydrolyse a carbapenem.
STRONG_FAMILIES = [
    # class A
    "KPC", "SME", "NMC", "NMC-A", "IMI", "FRI", "BKC",
    # class B (also caught by the class-B rule below)
    "NDM", "VIM", "IMP", "GIM", "SPM", "AIM", "DIM", "SIM", "TMB", "KHM",
    # class D, OXA-48-like and the acquired A. baumannii carbapenemases
    "OXA-48", "OXA-181", "OXA-232", "OXA-204", "OXA-244", "OXA-245",
    "OXA-23", "OXA-24", "OXA-40", "OXA-58", "OXA-143", "OXA-235",
    "OXA-239", "OXA-372", "OXA-427",
]

# Variant-level positives inside families that are otherwise not carbapenemases.
VARIANT_POSITIVES = [
    "GES-2", "GES-4", "GES-5", "GES-6", "GES-11", "GES-14", "GES-18", "GES-20",
]

WEAK_OXA = ["OXA-51", "OXA-66", "OXA-64", "OXA-65", "OXA-69", "OXA-71"]

POSITIVE_TERMS = list(STRONG_FAMILIES) + list(VARIANT_POSITIVES)
if INCLUDE_WEAK_OXA:
    POSITIVE_TERMS += WEAK_OXA


def make_matcher(terms):
    """Match a family/variant name without bleeding into longer numbers.

    OXA-24 must not match OXA-247; KPC must still match 'KPC-2' and
    'KPC beta-lactamase'.
    """
    pats = []
    for t in sorted(set(terms), key=len, reverse=True):
        esc = re.escape(t)
        # No digit may follow a term that already ends in a digit.
        tail = r"(?!\d)" if t[-1].isdigit() else r""
        pats.append(rf"(?<![A-Za-z0-9]){esc}{tail}")
    return re.compile("|".join(pats), re.IGNORECASE)


MATCH_POS = make_matcher(POSITIVE_TERMS)
MATCH_WEAK = make_matcher(WEAK_OXA)

df = pd.read_parquet(DATA)

NAME_COLS = [c for c in ("protein_family", "subfamily", "protein_name") if c in df.columns]
if not NAME_COLS:
    raise SystemExit(f"No name columns found. Available: {list(df.columns)[:40]}")

CLASS_COL = "bla_class" if "bla_class" in df.columns else None


def joined_names(row):
    return " | ".join(str(row.get(c, "")) for c in NAME_COLS)


def classify(row):
    """Return (label, reason)."""
    if CLASS_COL and str(row.get(CLASS_COL, "")).strip().lower() in {"class_b", "b", "class b"}:
        return 1, "class_B_metallo"
    names = joined_names(row)
    m = MATCH_POS.search(names)
    if m:
        return 1, f"family_match:{m.group(0).upper()}"
    if MATCH_WEAK.search(names):
        return 0, "weak_OXA_excluded"
    return 0, "negative"


res = df.apply(classify, axis=1, result_type="expand")
df["carbapenemase"] = res[0].astype(int)
df["label_reason"] = res[1]

# ---------- audit trail ----------
audit_cols = [c for c in NAME_COLS + ([CLASS_COL] if CLASS_COL else [])
              + ["carbapenemase", "label_reason"] if c in df.columns]
df[audit_cols].to_csv("results/label_audit.tsv", sep="\t", index=False)

n = len(df)
pos = int(df["carbapenemase"].sum())
print(f"Dataset size: {n}")
print(f"Positive: {pos} ({100 * pos / n:.2f}%)   Negative: {n - pos}")
print("\nLabel provenance:")
print(df["label_reason"].value_counts().to_string())

# ---------- diff against the original rule ----------
OLD = {
    'kpc', 'ges', 'sme', 'nmc', 'imi', 'ndm', 'vim', 'imp', 'gim', 'spm', 'aim',
    'oxa-48', 'oxa-181', 'oxa-232', 'oxa-23', 'oxa-24', 'oxa-51', 'oxa-58',
    'oxa-143', 'oxa-239', 'oxa-235', 'oxa-372', 'oxa-427', 'oxa-535',
}


def old_label(row):
    if CLASS_COL and str(row.get(CLASS_COL, "")).lower() == "class_b":
        return 1
    blob = joined_names(row).lower()
    return 1 if any(cf in blob for cf in OLD) else 0


df["carbapenemase_v1"] = df.apply(old_label, axis=1)
changed = df[df["carbapenemase"] != df["carbapenemase_v1"]]

lines = [
    f"v1 positives: {int(df['carbapenemase_v1'].sum())}",
    f"v2 positives: {pos}",
    f"changed labels: {len(changed)}",
    "",
    "positive -> negative (removed, with reason):",
]
drop = changed[changed["carbapenemase"] == 0]
for reason, grp in drop.groupby("label_reason"):
    lines.append(f"  {reason}: {len(grp)}")
    for name in grp[NAME_COLS[0]].astype(str).value_counts().head(15).index:
        lines.append(f"      {name}")
lines.append("")
lines.append("negative -> positive (added):")
add = changed[changed["carbapenemase"] == 1]
for name in add[NAME_COLS[0]].astype(str).value_counts().head(25).items():
    lines.append(f"  {name[1]:>5}  {name[0]}")

Path("results/label_diff_vs_v1.txt").write_text("\n".join(lines), encoding="utf-8")
print("\nWrote results/label_diff_vs_v1.txt and results/label_audit.tsv")

df = df.drop(columns=["carbapenemase_v1"])
df.to_parquet(OUT_PARQUET, index=False)
print(f"Wrote {OUT_PARQUET}")
