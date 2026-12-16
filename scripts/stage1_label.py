"""Stage 1: load slim export, apply corrected labelling, report counts."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "slim_for_analysis.parquet")
W = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results"
W.mkdir(parents=True, exist_ok=True)

pf = pq.ParquetFile(SRC)
print("columns:", pf.schema_arrow.names)
print("rows:", pf.metadata.num_rows)
df = pf.read().to_pandas()
print(df.dtypes.to_string())

NAME_COLS = [c for c in ("protein_family", "subfamily", "protein_name") if c in df.columns]
CLASS_COL = "bla_class" if "bla_class" in df.columns else None
print("name cols:", NAME_COLS, "class col:", CLASS_COL)
for c in NAME_COLS + ([CLASS_COL] if CLASS_COL else []):
    print(f"\n--- {c} top 15 ---")
    print(df[c].astype("string").value_counts().head(15).to_string())

STRONG = ["KPC","SME","NMC","NMC-A","IMI","FRI","BKC","NDM","VIM","IMP","GIM","SPM",
          "AIM","DIM","SIM","TMB","KHM","OXA-48","OXA-181","OXA-232","OXA-204","OXA-244",
          "OXA-245","OXA-23","OXA-24","OXA-40","OXA-58","OXA-143","OXA-235","OXA-239",
          "OXA-372","OXA-427"]
GES_POS = ["GES-2","GES-4","GES-5","GES-6","GES-11","GES-14","GES-18","GES-20"]
WEAK_OXA = ["OXA-51","OXA-66","OXA-64","OXA-65","OXA-69","OXA-71"]

def matcher(terms):
    pats = []
    for t in sorted(set(terms), key=len, reverse=True):
        tail = r"(?!\d)" if t[-1].isdigit() else r""
        pats.append(rf"(?<![A-Za-z0-9]){re.escape(t)}{tail}")
    return re.compile("|".join(pats), re.IGNORECASE)

M_POS, M_WEAK = matcher(STRONG + GES_POS), matcher(WEAK_OXA)
names = (df[NAME_COLS].astype("object").fillna("").astype(str)
         .agg(" | ".join, axis=1))
# bla_class is class_a / class_b1 / class_b2 / class_b3 / class_c / class_d / other.
# There is no literal "class_b" -- the original equality test never fired.
_cl = df[CLASS_COL].astype(str).str.strip().str.lower() if CLASS_COL else None
is_classB = (_cl.str.match(r"^class[_ ]?b\d?$") if _cl is not None
             else pd.Series(False, index=df.index))
if "superfamily" in df.columns:
    mbl = df["superfamily"].astype(str).str.strip().str.upper() == "MBL"
    print(f"class B by bla_class: {int(is_classB.sum())}, by superfamily==MBL: {int(mbl.sum())}, "
          f"disagree: {int((is_classB ^ mbl).sum())}")
    is_classB = is_classB | mbl
fam_hit = names.str.contains(M_POS)
weak_hit = names.str.contains(M_WEAK)

df["label_v2"] = ((is_classB | fam_hit) & ~(weak_hit & ~is_classB & ~fam_hit)).astype(int)
df["label_v2_oxa51pos"] = (is_classB | fam_hit | weak_hit).astype(int)

OLD = {'kpc','ges','sme','nmc','imi','ndm','vim','imp','gim','spm','aim','oxa-48','oxa-181',
       'oxa-232','oxa-23','oxa-24','oxa-51','oxa-58','oxa-143','oxa-239','oxa-235','oxa-372',
       'oxa-427','oxa-535'}
low = names.str.lower()
df["label_v1"] = (is_classB | low.apply(lambda b: any(c in b for c in OLD))).astype(int)

n = len(df)
stats = {
  "n_sequences": int(n),
  "v1_positives": int(df.label_v1.sum()),
  "v2_positives": int(df.label_v2.sum()),
  "v2_positives_pct": round(100*float(df.label_v2.mean()), 2),
  "v2_oxa51pos_positives": int(df.label_v2_oxa51pos.sum()),
  "classB_positives": int(is_classB.sum()),
  "family_match_positives": int(fam_hit.sum()),
  "both_conditions": int((is_classB & fam_hit).sum()),
  "family_only": int((fam_hit & ~is_classB).sum()),
  "weak_oxa_excluded": int((weak_hit & ~is_classB & ~fam_hit).sum()),
  "labels_changed_v1_to_v2": int((df.label_v1 != df.label_v2).sum()),
  "removed_vs_v1": int(((df.label_v1==1)&(df.label_v2==0)).sum()),
  "added_vs_v1": int(((df.label_v1==0)&(df.label_v2==1)).sum()),
}
print("\n=== LABEL STATS ===")
print(json.dumps(stats, indent=2))

rm = df[(df.label_v1==1)&(df.label_v2==0)]
print("\nRemoved vs v1, by family (top 20):")
print(rm[NAME_COLS[0]].astype("string").value_counts().head(20).to_string())
ad = df[(df.label_v1==0)&(df.label_v2==1)]
print("\nAdded vs v1, by family (top 20):")
print(ad[NAME_COLS[0]].astype("string").value_counts().head(20).to_string())

fam_col = "protein_family" if "protein_family" in df.columns else NAME_COLS[0]
df["family"] = df[fam_col].astype(str).str.strip().str.upper()
print(f"\nfamilies: {df.family.nunique()}")
print("positives by family (top 20):")
print(df[df.label_v2==1].family.value_counts().head(20).to_string())
print("\nnegatives by family (top 10):")
print(df[df.label_v2==0].family.value_counts().head(10).to_string())

if "seq" in df.columns:
    L = df.seq.astype(str).str.len()
    print(f"\nlength: median={L.median():.0f} "
          f"pos_median={L[df.label_v2==1].median():.0f} neg_median={L[df.label_v2==0].median():.0f}")

keep = [c for c in ["seq","family","label_v1","label_v2","label_v2_oxa51pos"] if c in df.columns]
df[keep].to_parquet(W/"labels.parquet", index=False)
np.save(W/"X.npy", np.stack(df["esm2_650m"].values).astype(np.float32))
(W/"stage1_stats.json").write_text(json.dumps(stats, indent=2))
print("\nSaved labels.parquet, X.npy, stage1_stats.json")

# ---------------------------------------------------------------------------
# Phenotype-grounded labels (added after discovering functional_info/phenotype)
# ---------------------------------------------------------------------------
print("\n" + "="*70)
print("PHENOTYPE-GROUNDED LABELLING")
print("="*70)

pheno = {}

if "functional_info" in df.columns:
    fi = (df["functional_info"].astype(str).str.strip()
          .str.replace(r"\s+view$", "", regex=True).str.lower())
    print("\nfunctional_info (normalised):")
    print(fi.value_counts().head(20).to_string())
    CARBA = {"carbapenemase"}
    NONCARBA = {"esbl", "broad spectrum", "narrow spectrum", "narrow",
                "esbl + irt", "broad spectrum + caz"}
    lab_fi = pd.Series(np.nan, index=df.index, dtype="float64")
    lab_fi[fi.isin(CARBA)] = 1.0
    lab_fi[fi.isin(NONCARBA)] = 0.0
    df["label_func"] = lab_fi
    n_lab = int(lab_fi.notna().sum())
    pheno["functional_info"] = {
        "labelled": n_lab,
        "carbapenemase": int((lab_fi == 1).sum()),
        "non_carbapenemase": int((lab_fi == 0).sum()),
        "prevalence": round(float(lab_fi.mean()), 4) if n_lab else None,
        "unlabelled": int(lab_fi.isna().sum()),
    }
    print("\nfunctional_info label set:", json.dumps(pheno["functional_info"], indent=2))

if "phenotype" in df.columns:
    ph = df["phenotype"].astype(str).str.strip().str.lower()
    # Bush-Jacoby: 2f serine carbapenemases, 2df OXA carbapenemases,
    # 3 / 3a / 3b metallo-carbapenemases. 2be ESBL, 1/1e cephalosporinase, etc.
    BJ_CARBA = {"2f", "2df", "2def", "3", "3a", "3b"}
    BJ_NON = {"2be", "2b", "2br", "2ber", "2d", "2de", "2c", "2e", "2a", "1",
              "1 and 1e", "1e", "2b + caz"}
    lab_bj = pd.Series(np.nan, index=df.index, dtype="float64")
    lab_bj[ph.isin(BJ_CARBA)] = 1.0
    lab_bj[ph.isin(BJ_NON)] = 0.0
    df["label_bj"] = lab_bj
    pheno["bush_jacoby"] = {
        "labelled": int(lab_bj.notna().sum()),
        "carbapenemase": int((lab_bj == 1).sum()),
        "non_carbapenemase": int((lab_bj == 0).sum()),
        "unlabelled": int(lab_bj.isna().sum()),
    }
    print("\nBush-Jacoby label set:", json.dumps(pheno["bush_jacoby"], indent=2))

# Do the two curated sources agree with each other, and with the family rule?
if "label_func" in df.columns and "label_bj" in df.columns:
    both = df[df.label_func.notna() & df.label_bj.notna()]
    if len(both):
        agree = int((both.label_func == both.label_bj).sum())
        pheno["func_vs_bj"] = {"overlap": len(both), "agree": agree,
                               "pct": round(100*agree/len(both), 1)}
        print(f"\nfunctional_info vs Bush-Jacoby: {agree}/{len(both)} agree "
              f"({100*agree/len(both):.1f}%)")
        dis = both[both.label_func != both.label_bj]
        if len(dis):
            print("disagreements (first 15):")
            print(dis[[c for c in ("protein_name","functional_info","phenotype")
                       if c in dis.columns]].head(15).to_string())

if "label_func" in df.columns:
    m = df.label_func.notna()
    agree = int((df.loc[m, "label_func"] == df.loc[m, "label_v2"]).sum())
    pheno["family_rule_vs_curated"] = {
        "n": int(m.sum()), "agree": agree, "pct": round(100*agree/max(1,int(m.sum())), 1)}
    print(f"\nFamily rule vs curated function: {agree}/{int(m.sum())} agree "
          f"({100*agree/max(1,int(m.sum())):.1f}%)")
    print("  -> this number is how good the family-name rule actually is.")
    fp = df[m & (df.label_v2 == 1) & (df.label_func == 0)]
    fn = df[m & (df.label_v2 == 0) & (df.label_func == 1)]
    print(f"  family rule says carbapenemase, curation says not: {len(fp)}")
    if len(fp):
        print(fp[[c for c in ("protein_name","functional_info") if c in fp.columns]]
              .head(15).to_string())
    print(f"  family rule says not, curation says carbapenemase: {len(fn)}")
    if len(fn):
        print(fn[[c for c in ("protein_name","functional_info") if c in fn.columns]]
              .head(15).to_string())

(W / "pheno_stats.json").write_text(json.dumps(pheno, indent=2))

keep2 = [c for c in ["seq","family","label_v1","label_v2","label_v2_oxa51pos",
                     "label_func","label_bj","functional_info","phenotype",
                     "protein_name","bla_class"] if c in df.columns]
df[keep2].to_parquet(W / "labels.parquet", index=False)
print("\nRe-saved labels.parquet with phenotype-grounded labels")
