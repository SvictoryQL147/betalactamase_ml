"""Generate every figure and table for the manuscript from the canonical results."""
# --- SUPERSEDED ---------------------------------------------------------
# This script predates the three no-pretraining baselines (3-mer frequency,
# 20-D amino-acid composition), the cluster-held-out regimes, the alignment
# comparator and the multiplicity-adjusted comparisons. Run as-is it produces
# the six-representation figures of the first submission, which the current
# manuscript does not use, and it still carries the old "3-mer composition"
# label for what is a 3-mer TF-IDF vectoriser.
#
# Current figures come from: make_figure2.py for Figure 2; Figures 1, 3 and 4 are unchanged from this
#   script and can be produced with BLML_ALLOW_SUPERSEDED=1.
# It is kept for provenance. To run it anyway: BLML_ALLOW_SUPERSEDED=1
import os as _os, sys as _sys
if not _os.environ.get("BLML_ALLOW_SUPERSEDED"):
    _sys.exit(__doc__.strip().splitlines()[0] +
              "\n[superseded] see the note at the top of this file; "
              "set BLML_ALLOW_SUPERSEDED=1 to run it anyway.")
# ------------------------------------------------------------------------
import json, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os as _os
_ROOT = Path(_os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))

W=(_ROOT / "results"); FIG=W/"figures"; TAB=W/"tables"
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)

# validated categorical palette, fixed slot order
PAL = {"none_3mer":"#0072B2","esm1b":"#D55E00","esm2_650m":"#009E73",
       "esm2_3b":"#E69F00","t5xlu50":"#CC79A7","carp":"#56B4E9"}
MARK = {"none_3mer":"s","esm1b":"o","esm2_650m":"o","esm2_3b":"o","t5xlu50":"o","carp":"o"}
NAME = {"none_3mer":"3-mer composition\n(no pretraining)","esm1b":"ESM-1b",
        "esm2_650m":"ESM-2 650M","esm2_3b":"ESM-2 3B",
        "t5xlu50":"ProtT5-XL-U50","carp":"CARP-640M"}
SHORT = {"none_3mer":"3-mer","esm1b":"ESM-1b","esm2_650m":"ESM-2 650M",
         "esm2_3b":"ESM-2 3B","t5xlu50":"ProtT5-XL","carp":"CARP-640M"}
ORDER = ["none_3mer","carp","esm1b","esm2_3b","t5xlu50","esm2_650m"]
INK="#1a1a1a"; MUTED="#6b6b6b"; GRID="#e3e3e3"

plt.rcParams.update({
 "figure.dpi":110,"savefig.dpi":300,"font.size":8.5,
 "font.family":"DejaVu Sans","axes.edgecolor":MUTED,"axes.linewidth":0.6,
 "axes.labelcolor":INK,"text.color":INK,"xtick.color":MUTED,"ytick.color":MUTED,
 "xtick.labelsize":8,"ytick.labelsize":8,"axes.titlesize":9,
 "axes.spines.top":False,"axes.spines.right":False,
 "legend.frameon":False,"legend.fontsize":8,"savefig.bbox":"tight",
 "grid.color":GRID,"grid.linewidth":0.5,"axes.grid":False})

def save(fig,name):
    for ext in ("png","pdf"):
        fig.savefig(FIG/f"{name}.{ext}")
    plt.close(fig); print(f"  {name}.png / .pdf")

can=pd.read_csv("canonical.tsv",sep="\t")
rf=can[can.model=="randomforest"]
lab=pd.read_parquet("labels.parquet")
wf=pd.read_parquet("curated_wf.parquet")
s2=json.load(open("stage2_stats.json")); wfs=json.load(open("wf_cluster_stats.json"))
shapst=json.load(open("shap_curated_stats.json"))

# ---------------------------------------------------------------- FIGURE 1
print("Figure 1: label agreement")
cur=lab[lab.label_func.notna()]
rule=cur.label_v2.to_numpy().astype(int); func=cur.label_func.to_numpy().astype(int)
M=np.array([[int(((rule==0)&(func==0)).sum()), int(((rule==0)&(func==1)).sum())],
            [int(((rule==1)&(func==0)).sum()), int(((rule==1)&(func==1)).sum())]])
fig,ax=plt.subplots(figsize=(4.0,3.4))
ax.imshow(np.ones_like(M,dtype=float),cmap="Greys",vmin=0,vmax=6)
for i in range(2):
    for j in range(2):
        agree = (i==j)
        ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,
            facecolor="#eef4f8" if agree else "#fdeee6",
            edgecolor="white",linewidth=2,zorder=1))
        ax.text(j,i-0.07,f"{M[i,j]:,}",ha="center",va="center",fontsize=15,
                color=INK if agree else "#b24a12",zorder=3,
                fontweight="semibold" if not agree else "normal")
        ax.text(j,i+0.22,"agree" if agree else "disagree",ha="center",va="center",
                fontsize=7.5,color=MUTED,zorder=3)
ax.set_xticks([0,1]); ax.set_xticklabels(["non-carbapenemase","carbapenemase"])
ax.set_yticks([0,1]); ax.set_yticklabels(["non-carbapenemase","carbapenemase"])
ax.set_xlabel("BLDB curated functional annotation",labelpad=7)
ax.set_ylabel("Family-membership rule",labelpad=7)
ax.set_xlim(-.5,1.5); ax.set_ylim(1.5,-.5)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
agree=M[0,0]+M[1,1]
ax.set_title(f"{agree:,} of {M.sum():,} agree ({100*agree/M.sum():.1f}%)",pad=10,loc="left")
save(fig,"fig1_label_agreement")

# ---------------------------------------------------------------- FIGURE 2
print("Figure 2: representation x regime")
fig,axes=plt.subplots(1,2,figsize=(7.6,3.3))
ys=np.arange(len(ORDER))[::-1]

ax=axes[0]
d=rf[rf.regime=="random_cv"].set_index("representation")
for y,r in zip(ys,ORDER):
    row=d.loc[r]
    ax.plot([row.ap_lo_cluster,row.ap_hi_cluster],[y,y],color=PAL[r],lw=1.5,
            solid_capstyle="round",alpha=.5,zorder=2)
    ax.plot([row.ap_lo,row.ap_hi],[y,y],color=PAL[r],lw=3.0,
            solid_capstyle="round",zorder=3)
    ax.plot([row.ap],[y],marker=MARK[r],ms=7,color=PAL[r],mec="white",mew=1.4,zorder=4)
    ax.annotate(f"{row.ap:.4f}",(row.ap,y),textcoords="offset points",
                xytext=(0,9),ha="center",fontsize=7.2,color=INK)
ax.set_xlim(0.9930,0.99985)
ax.set_xticks([0.994,0.996,0.998])
ax.set_title("Random cross-validation",loc="left",pad=8)
ax.set_xlabel("Average precision (pooled out-of-fold)")

ax=axes[1]
d=rf[rf.regime=="family_heldout"].set_index("representation")
for y,r in zip(ys,ORDER):
    row=d.loc[r]
    m,sd=row.ap_fold_mean,row.ap_fold_sd
    hi=min(m+sd,1.0)                      # average precision cannot exceed 1
    ax.plot([m-sd,hi],[y,y],color=PAL[r],lw=3.0,solid_capstyle="round",zorder=3)
    if m+sd>1.0:
        ax.plot([1.0],[y],marker="|",ms=9,mew=1.4,color=PAL[r],zorder=5)
    ax.plot([m],[y],marker=MARK[r],ms=7,color=PAL[r],mec="white",mew=1.4,zorder=4)
    ax.annotate(f"{m:.3f} ± {sd:.3f}",(m,y),textcoords="offset points",
                xytext=(0,9),ha="center",fontsize=7.2,color=INK)
ax.set_xlim(0.63,1.055)
ax.set_xticks([0.7,0.8,0.9,1.0])
ax.set_title("Whole families held out",loc="left",pad=8)
ax.set_xlabel("Average precision (mean ± SD across folds)")

for ax in axes:
    ax.set_yticks(ys); ax.set_yticklabels([SHORT[r] for r in ORDER])
    ax.xaxis.grid(True,zorder=0); ax.set_axisbelow(True)
    ax.set_ylim(-0.75,len(ORDER)-0.15)
    ax.tick_params(axis="y",length=0)

h=[Line2D([],[],color=MUTED,lw=3.0,label="sequence-level 95% CI (left) · ±1 SD across folds (right)"),
   Line2D([],[],color=MUTED,lw=1.5,alpha=.5,label="cluster-level 95% CI (left panel only)"),
   Line2D([],[],color=MUTED,lw=0,marker="|",ms=9,mew=1.4,label="SD truncated at the ceiling of 1.0")]
fig.legend(handles=h,loc="lower center",ncol=1,bbox_to_anchor=(0.5,-0.16),
           handletextpad=.6)
fig.suptitle("Pretrained representations versus amino-acid composition",
             x=0.005,ha="left",y=1.05,fontsize=10)
save(fig,"fig2_representations_by_regime")

# ---------------------------------------------------------------- FIGURE 3
print("Figure 3: within mixed families")
det=pd.concat([pd.read_csv(f,sep="\t") for f in
               glob.glob("canonical_detail_*_within_mixed_randomforest.tsv")],ignore_index=True)
fams=["OXA","KPC","GES","SHV"]
fig,axes=plt.subplots(1,4,figsize=(7.6,3.0),sharey=True)
for ax,f in zip(axes,fams):
    d=det[det.family==f].set_index("representation")
    xs=np.arange(len(ORDER))
    for x,r in zip(xs,ORDER):
        if r not in d.index: continue
        row=d.loc[r]
        ax.plot([x,x],[row.roc_lo,row.roc_hi],color=PAL[r],lw=1.5,
                solid_capstyle="round",alpha=.75,zorder=3)
        ax.plot([x],[row.roc],marker=MARK[r],ms=6,color=PAL[r],mec="white",
                mew=1.2,zorder=4)
    ax.axhline(0.5,color=MUTED,lw=0.8,ls=(0,(3,3)),zorder=1)
    n=int(det[det.family==f].iloc[0]["n"]); npos=int(det[det.family==f].iloc[0]["n_pos"])
    ax.set_title(f"{f}\n$n$={n}, pos={npos}",loc="left",pad=6,fontsize=8.5)
    ax.set_xticks([]); ax.set_xlim(-.8,len(ORDER)-.2)
    ax.yaxis.grid(True,zorder=0); ax.set_axisbelow(True)
axes[0].set_ylim(0,1.04); axes[0].set_ylabel("ROC-AUC")
axes[0].text(-.6,0.52,"chance",fontsize=7,color=MUTED)
h=[Line2D([],[],color=PAL[r],marker=MARK[r],ms=6,lw=0,mec="white",mew=1.2,
          label=SHORT[r]) for r in ORDER]
fig.legend(handles=h,loc="lower center",ncol=6,bbox_to_anchor=(0.5,-0.10),
           columnspacing=1.3,handletextpad=.3)
fig.suptitle("Discrimination within families where activity varies between members",
             x=0.005,ha="left",y=1.03,fontsize=10)
save(fig,"fig3_within_family")

# ---------------------------------------------------------------- FIGURE 4
print("Figure 4: OXA cluster-held-out")
oxa=pd.concat([pd.read_csv(f,sep="\t") for f in
               glob.glob("canonical_detail_*_oxa_cluster_heldout_randomforest.tsv")],
              ignore_index=True).set_index("representation")
wm=det[det.family=="OXA"].set_index("representation")
fig,axes=plt.subplots(1,2,figsize=(7.2,3.2))
ax=axes[0]
for r in ORDER:
    if r not in oxa.index or r not in wm.index: continue
    y0,y1=wm.loc[r,"roc"],oxa.loc[r,"roc"]
    ax.plot([0,1],[y0,y1],color=PAL[r],lw=1.6,alpha=.8,zorder=2)
    ax.plot([0],[y0],marker=MARK[r],ms=6,color=PAL[r],mec="white",mew=1.2,zorder=3)
    ax.plot([1],[y1],marker=MARK[r],ms=6,color=PAL[r],mec="white",mew=1.2,zorder=3)
    LBL_DY={"carp":0,"esm1b":5,"esm2_3b":0,"t5xlu50":0,"esm2_650m":-6,"none_3mer":0}
    ax.annotate(SHORT[r],(1,y1),textcoords="offset points",
                xytext=(9,LBL_DY.get(r,0)),va="center",fontsize=7.2,color=PAL[r])
ax.set_xticks([0,1]); ax.set_xticklabels(["random\nwithin-family folds","whole 90%-identity\nclusters held out"])
ax.set_ylabel("ROC-AUC, OXA"); ax.set_xlim(-.15,1.9); ax.set_ylim(0.955,1.002)
ax.yaxis.grid(True,zorder=0); ax.set_axisbelow(True)
ax.set_title("Ranking discrimination survives",loc="left",pad=8)
ax=axes[1]
xs=np.arange(len(ORDER))
maj=float(oxa.iloc[0]["majority_acc"])
for x,r in zip(xs,ORDER):
    if r not in oxa.index: continue
    ax.plot([x],[oxa.loc[r,"accuracy"]],marker=MARK[r],ms=7,color=PAL[r],
            mec="white",mew=1.3,zorder=4)
ax.axhline(maj,color=INK,lw=1.0,ls=(0,(4,2)),zorder=2)
ax.annotate(f"majority-class baseline  {maj:.3f}",(0,maj),
            textcoords="offset points",xytext=(-6,9),ha="left",fontsize=7.5,color=INK)
ax.set_xticks(xs); ax.set_xticklabels([SHORT[r] for r in ORDER],rotation=38,ha="right")
ax.set_ylabel("Accuracy, OXA, clusters held out")
accs_=[float(oxa.loc[r,"accuracy"]) for r in ORDER if r in oxa.index]
lo_,hi_=min(accs_+[maj]),max(accs_+[maj])
pad_=max((hi_-lo_)*0.18,0.002)
ax.set_ylim(lo_-pad_,hi_+pad_)
ax.yaxis.grid(True,zorder=0); ax.set_axisbelow(True)
ax.set_title("Classification accuracy barely clears it",loc="left",pad=8)
save(fig,"fig4_oxa_cluster_check")

# ---------------------------------------------------------------- FIGURE S1
print("Figure S1: length distribution")
cl=lab[lab.label_func.notna()].copy(); cl["L"]=cl.seq.astype(str).str.len()
fig,ax=plt.subplots(figsize=(4.6,2.9))
bins=np.linspace(cl.L.quantile(.002),cl.L.quantile(.998),46)
for v,c,nm in ((1,"#D55E00","carbapenemase"),(0,"#0072B2","non-carbapenemase")):
    s=cl[cl.label_func==v].L
    ax.hist(s,bins=bins,color=c,alpha=.55,label=f"{nm} ($n$={len(s)})",
            edgecolor="white",linewidth=.4)
ax.set_xlabel("Sequence length (residues)"); ax.set_ylabel("Sequences")
ax.legend(loc="upper right"); ax.yaxis.grid(True,zorder=0); ax.set_axisbelow(True)
ax.set_title("Length does not separate the curated classes",loc="left",pad=8)
save(fig,"figS1_length_distribution")

# ---------------------------------------------------------------- FIGURE S2
print("Figure S2: cluster sizes")
fig,axes=plt.subplots(1,2,figsize=(7.0,2.9))
sp=pd.read_parquet("splits.parquet")
sz=sp.cluster_id.value_counts().to_numpy()
ax=axes[0]
ax.hist(sz,bins=np.logspace(0,np.log10(sz.max()),34),color="#0072B2",
        alpha=.75,edgecolor="white",linewidth=.4)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Cluster size (sequences)"); ax.set_ylabel("Clusters")
ax.set_title(f"Whole dataset, 70% identity\n{len(sz):,} clusters from 29,445 sequences",
             loc="left",pad=6,fontsize=8.5)
ax=axes[1]
rows=[r for r in wfs["families"] if r.get("clusters_containing_both_classes") is not None]
names=[r["family"] for r in rows]; nc=[r["clusters"] for r in rows]; nn=[r["n"] for r in rows]
y=np.arange(len(names))[::-1]
ax.barh(y,nn,color=GRID,height=.55,label="sequences in family")
ax.barh(y,nc,color="#D55E00",height=.3,label="90%-identity clusters")
for yy,c,n in zip(y,nc,nn):
    ax.annotate(f"{c}",(c,yy),textcoords="offset points",xytext=(5,0),
                va="center",fontsize=7.5,color="#b24a12")
ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xscale("log")
ax.set_xlabel("Count (log scale)"); ax.legend(loc="lower right")
ax.set_title("Within mixed families, 90% identity\nKPC, SHV and GES form one cluster each",
             loc="left",pad=6,fontsize=8.5)
ax.tick_params(axis="y",length=0)
save(fig,"figS2_cluster_sizes")

# ---------------------------------------------------------------- FIGURE S3
print("Figure S3: SHAP concentration")
top=pd.read_csv("shap_curated_top50.tsv",sep="\t")
fig,ax=plt.subplots(figsize=(4.6,2.9))
n50=shapst["n_dims_for_50pct"]; n90=shapst["n_dims_for_90pct"]
pts=[(5,shapst["top5_share_pct"]),(20,shapst["top20_share_pct"]),
     (100,shapst["top100_share_pct"])]
ax.plot([p[0] for p in pts],[p[1] for p in pts],marker="o",ms=6,
        color="#009E73",lw=1.8,mec="white",mew=1.2,zorder=3)
for x,v in pts:
    ax.annotate(f"top {x}: {v:.1f}%",(x,v),textcoords="offset points",
                xytext=(7,-3),fontsize=7.5,color=INK)
ax.axhline(50,color=MUTED,lw=.8,ls=(0,(3,3)))
ax.axhline(90,color=MUTED,lw=.8,ls=(0,(3,3)))
ax.annotate(f"50% needs {n50} of 1,280 dimensions",(1,51),fontsize=7.2,color=MUTED)
ax.annotate(f"90% needs {n90} of 1,280 dimensions",(1,91),fontsize=7.2,color=MUTED)
ax.set_xscale("log"); ax.set_xlim(3,1400); ax.set_ylim(0,100)
ax.set_xlabel("Number of ESM-2 dimensions (ranked by mean |SHAP|)")
ax.set_ylabel("Share of total importance (%)")
ax.yaxis.grid(True,zorder=0); ax.set_axisbelow(True)
ax.set_title("Importance is diffuse, not concentrated",loc="left",pad=8)
save(fig,"figS3_shap_concentration")
print("\nfigures done")

# ---------------------------------------------------------------- FIGURE S4
# Partition sensitivity of the OXA cluster-held-out regime.
# Produced by scripts/oxa_partition_sensitivity.py, which writes
# results/oxa_partition_sensitivity.tsv; this block only draws it.
_sens = W / "oxa_partition_sensitivity.tsv"
if _sens.exists():
    print("Figure S4: partition sensitivity")
    sens = pd.read_csv(_sens, sep="\t")
    _ord = ["none_3mer", "esm2_650m"]
    _lbl = [SHORT[r] for r in _ord]
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.1), sharex=True)
    rng = np.random.default_rng(42)
    for ax, col, ylab in ((axes[0], "roc", "ROC-AUC"),
                          (axes[1], "bacc", "Balanced accuracy")):
        vals = [sens.loc[sens.representation == r, col].to_numpy() for r in _ord]
        for x, (r, v) in enumerate(zip(_ord, vals)):
            ax.plot(x + rng.uniform(-0.12, 0.12, len(v)), v, marker="o", ls="none",
                    ms=4, color=PAL[r], alpha=.6, mec="none", zorder=3)
            ax.plot([x - 0.28, x + 0.28], [np.median(v)] * 2, color=INK, lw=2.0, zorder=4)
        ax.set_ylabel(ylab)
        lo, hi = min(v.min() for v in vals), max(v.max() for v in vals)
        pad = max((hi - lo) * 0.25, 0.01)
        if col == "bacc":
            ax.axhline(0.5, ls="--", lw=0.8, color=MUTED, zorder=0)
            lo = min(lo, 0.5)
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
    axes[1].set_xticks(range(len(_ord))); axes[1].set_xticklabels(_lbl)
    axes[0].set_title("Ranking is stable across partitions", loc="left", pad=8)
    axes[1].set_title("The operating point is not", loc="left", pad=8)
    save(fig, "figS4_partition_sensitivity")
else:
    print("Figure S4: skipped - results/oxa_partition_sensitivity.tsv not present")
