"""Bush-Jacoby cross-check: is the curated functional label corroborated?"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
W=(_ROOT / "results"); U=(_ROOT / "data")
meta=pd.read_csv(U/"meta_extra.csv.gz")
print("meta cols:", list(meta.columns)); print("rows:", len(meta))
lab=pd.read_parquet(W/"labels.parquet")
assert len(meta)==len(lab), f"row mismatch {len(meta)} vs {len(lab)}"
lab=lab.reset_index(drop=True); meta=meta.reset_index(drop=True)

ph=meta["phenotype"].astype(str).str.strip().str.lower()
print("\nphenotype counts:"); print(ph.value_counts().head(30).to_string())
CARBA={"2f","2df","2def","3","3a","3b"}
NON={"2be","2b","2br","2ber","2d","2de","2c","2e","2a","1","1 and 1e","1e","2b + caz"}
bj=pd.Series(np.nan,index=lab.index)
bj[ph.isin(CARBA)]=1.0; bj[ph.isin(NON)]=0.0
lab["label_bj"]=bj
print(f"\nBush-Jacoby labelled: {int(bj.notna().sum())}  "
      f"carbapenemase={int((bj==1).sum())}  non={int((bj==0).sum())}")

both=lab[lab.label_func.notna()&lab.label_bj.notna()]
print(f"\noverlap with functional_info: {len(both)}")
if len(both):
    agree=int((both.label_func==both.label_bj).sum())
    print(f"agreement: {agree}/{len(both)} = {100*agree/len(both):.1f}%")
    dis=both[both.label_func!=both.label_bj]
    print(f"disagreements: {len(dis)}")
    if len(dis):
        d=dis.copy(); d["phenotype"]=ph[dis.index]
        print(d[["protein_name","functional_info","phenotype","label_func","label_bj"]]
              .head(30).to_string(index=False))
# rule vs BJ
mm=lab.label_bj.notna()
print(f"\nfamily rule vs Bush-Jacoby: "
      f"{int((lab.loc[mm,'label_v2']==lab.loc[mm,'label_bj']).sum())}/{int(mm.sum())} "
      f"= {100*(lab.loc[mm,'label_v2']==lab.loc[mm,'label_bj']).mean():.1f}%")
for c in ("is_clust_rep_30","is_clust_rep_60","is_clust_rep_90","pass_the_filter"):
    if c in meta.columns:
        print(f"{c}: {(meta[c].astype(str)=='yes').sum()} yes")
lab.to_parquet(W/"labels.parquet",index=False)
out={"bj_labelled":int(bj.notna().sum()),"bj_carba":int((bj==1).sum()),
     "bj_non":int((bj==0).sum()),"overlap":int(len(both)),
     "agreement_pct":round(100*float((both.label_func==both.label_bj).mean()),1) if len(both) else None}
(W/"bj_stats.json").write_text(json.dumps(out,indent=2))
print("\n"+json.dumps(out,indent=2))
