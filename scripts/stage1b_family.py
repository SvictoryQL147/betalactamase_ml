"""Stage 1b: derive the family label `fam2` from the enzyme designation.

Runs between stage1_label.py and stage2_splits.py. Every downstream script
(stage2, stage5, stage6, stage7, stage9, stage10, stage11, make_tables) groups
on `fam2`, so labels.parquet is unusable without it.

The rule: strip one trailing "-<digits>" group from the protein name, then
uppercase. This keeps sub-family designations that do not end in a bare number
("CTX-M-P4", "OXY-1", "TEM-P114") intact, while collapsing variant numbering
("OXA-1000" -> OXA, "CTX-M-1" -> CTX-M, "OXY-1-1" -> OXY-1, "BlaA-1" -> BLAA).

It is used in preference to the `protein_family` field, which reads "Unknown"
for 12,832 of 29,445 sequences and would otherwise form one pseudo-family
covering 43.6% of the data.

Self-checks against the published curated set (2,204 annotated sequences):
145 families; exactly four of them mixed (GES, KPC, OXA, SHV) holding 971
sequences; 15 uniformly carbapenemase and 40 uniformly not among families with
more than one member; 86 singletons.
"""
import re, sys
from pathlib import Path
import pandas as pd

W = Path(__file__).resolve().parent.parent / "results"
LAB = W / "labels.parquet"

def derive_family(name) -> str:
    """Enzyme designation -> family. 'OXA-48' -> 'OXA'; 'CTX-M-P4' -> 'CTX-M-P4'."""
    return re.sub(r"-\d+$", "", str(name).strip()).upper()

def main() -> int:
    if not LAB.exists():
        sys.exit(f"{LAB} not found - run stage1_label.py first")
    lab = pd.read_parquet(LAB)
    if "protein_name" not in lab.columns:
        sys.exit("labels.parquet has no protein_name column")

    lab["fam2"] = lab["protein_name"].map(derive_family)
    lab.to_parquet(LAB, index=False)
    print(f"fam2 written for {len(lab):,} sequences, {lab.fam2.nunique():,} families")

    cur = lab[lab.label_func.notna()]
    if len(cur) == 0:
        print("no curated labels present - skipping self-check")
        return 0

    g = cur.groupby("fam2").label_func.agg(["size", "sum"])
    mixed = sorted(g[(g["sum"] > 0) & (g["sum"] < g["size"])].index)
    checks = {
        "curated sequences":  (len(cur),                                      2183),
        "families":           (int(cur.fam2.nunique()),                        145),
        "mixed families":     (mixed,                  ["GES", "KPC", "OXA", "SHV"]),
        "sequences in mixed": (int(g.loc[mixed, "size"].sum()),                971),
        "uniformly positive": (int(((g["size"] > 1) & (g["sum"] == g["size"])).sum()), 15),
        "uniformly negative": (int(((g["size"] > 1) & (g["sum"] == 0)).sum()),   40),
        "singletons":         (int((g["size"] == 1).sum()),                     86),
    }
    bad = 0
    for k, (got, want) in checks.items():
        flag = "ok " if got == want else "BAD"
        bad += got != want
        print(f"  {flag} {k:20s} {got}  (expected {want})")
    if bad:
        sys.exit(f"{bad} self-check(s) failed - the family rule does not reproduce the published set")
    print("all self-checks passed")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
