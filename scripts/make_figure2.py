"""Figure 2: average precision by representation under three partitions.

Supersedes the Figure 2 produced by make_figures.py, which predates the three
no-pretraining baselines, the cluster-held-out regime and the alignment
comparator.

Fold means and standard deviations are read from canonical_fold_metrics_precise.tsv,
which recomputes them from the stored out-of-fold predictions at six decimal
places. This matters: the 4-decimal values in canonical_with_baselines.tsv round
a second time when formatted to three places, and three cells of Table 3 came
out one digit wrong that way. Figure and table must be generated from the same
precise source or they will disagree.

Writes figures/fig2_representations_by_regime.{png,pdf}.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

_ROOT = Path(os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
RES = _ROOT / "results"
FIG = _ROOT / "figures"
FIG.mkdir(exist_ok=True)

PAL = {"aa20": "#767676", "freq_3mer": "#2F2F2F", "none_3mer": "#0072B2",
       "esm1b": "#D55E00", "esm2_650m": "#009E73", "esm2_3b": "#E69F00",
       "t5xlu50": "#CC79A7", "carp": "#56B4E9", "BLASTP": "#1a1a1a", "DIAMOND": "#6b6b6b"}
MARK = {"aa20": "^", "freq_3mer": "D", "none_3mer": "s", "esm1b": "o", "esm2_650m": "o",
        "esm2_3b": "o", "t5xlu50": "o", "carp": "o", "BLASTP": "*", "DIAMOND": "X"}
SHORT = {"aa20": "20-D composition", "freq_3mer": "3-mer frequency",
         "none_3mer": "3-mer TF-IDF", "esm1b": "ESM-1b", "esm2_650m": "ESM-2 650M",
         "esm2_3b": "ESM-2 3B", "t5xlu50": "ProtT5-XL", "carp": "CARP-640M",
         "BLASTP": "BLASTP", "DIAMOND": "DIAMOND"}
ORDER = ["aa20", "freq_3mer", "none_3mer", "carp", "esm1b", "esm2_3b", "t5xlu50", "esm2_650m"]
ALIGN = ["BLASTP", "DIAMOND"]
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e3e3e3"
GAP = 1.6


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "font.size": 8.0,
        "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.titlesize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 7.5, "savefig.bbox": "tight",
        "grid.color": GRID, "grid.linewidth": 0.5, "axes.grid": False})


def main():
    style()
    rnd = pd.read_csv(RES / "canonical_with_baselines.tsv", sep="\t")
    rnd = rnd[(rnd.model == "randomforest") & (rnd.regime == "random_cv")].set_index("representation")
    P = pd.read_csv(RES / "canonical_fold_metrics_precise.tsv", sep="\t")
    inv = {v: k for k, v in SHORT.items() if k in ORDER}
    fam = P[P.regime == "family_heldout"].assign(k=lambda d: d.representation.map(inv)).set_index("k")
    clu = P[P.regime == "curated_cluster_heldout"].assign(k=lambda d: d.representation.map(inv)).set_index("k")
    AL = pd.read_csv(RES / "alignment_baseline_folds.tsv", sep="\t").set_index(["tool", "regime"])

    y_rep = (np.arange(len(ORDER))[::-1] + len(ALIGN) + GAP).astype(float)
    y_aln = np.arange(len(ALIGN))[::-1].astype(float)
    ys = list(y_rep) + list(y_aln)
    labs = [SHORT[r] for r in ORDER] + [SHORT[a] for a in ALIGN]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.9))
    texts = []
    regimes = [("random_cv", "Random folds"), ("family_heldout", "Families held out"),
               ("curated_cluster_heldout", "70%-identity clusters held out")]

    for ax, (regime, title) in zip(axes, regimes):
        if regime == "random_cv":
            for y, r in zip(y_rep, ORDER):
                row = rnd.loc[r]
                ax.plot([row.ap_lo_cluster, row.ap_hi_cluster], [y, y], color=PAL[r],
                        lw=1.4, alpha=.5, solid_capstyle="round", zorder=2)
                ax.plot([row.ap_lo, row.ap_hi], [y, y], color=PAL[r], lw=2.8,
                        solid_capstyle="round", zorder=3)
                ax.plot([row.ap], [y], marker=MARK[r], ms=6, color=PAL[r],
                        mec="white", mew=1.2, zorder=4)
                texts.append(ax.annotate(f"{row.ap:.4f}", (row.ap, y), textcoords="offset points",
                                         xytext=(0, 7.5), ha="center", fontsize=6.6, color=INK))
            ax.set_xlim(0.905, 1.003)
            ax.set_xticks([0.92, 0.96, 1.00])
        else:
            d = fam if regime == "family_heldout" else clu
            for y, r in zip(y_rep, ORDER):
                m, sd = d.loc[r].ap_fold_mean, d.loc[r].ap_fold_sd
                ax.plot([m - sd, min(m + sd, 1.0)], [y, y], color=PAL[r], lw=2.8,
                        solid_capstyle="round", zorder=3)
                if m + sd > 1.0:
                    ax.plot([1.0], [y], marker="|", ms=7, mew=1.2, color=PAL[r], zorder=5)
                ax.plot([m], [y], marker=MARK[r], ms=6, color=PAL[r], mec="white", mew=1.2, zorder=4)
                texts.append(ax.annotate(f"{m:.3f}", (m, y), textcoords="offset points",
                                         xytext=(0, 7.5), ha="center", fontsize=6.6, color=INK))
            ax.set_xlim(0.60, 1.09)
            ax.set_xticks([0.7, 0.8, 0.9, 1.0])
        for y, a in zip(y_aln, ALIGN):
            row = AL.loc[(a, regime)]
            m, sd = row.ap_fold_mean, row.ap_fold_sd
            ax.plot([m - sd, min(m + sd, 1.0)], [y, y], color=PAL[a], lw=3.2,
                    solid_capstyle="round", zorder=3)
            if m + sd > 1.0:
                ax.plot([1.0], [y], marker="|", ms=7, mew=1.2, color=PAL[a], zorder=5)
            ax.plot([m], [y], marker=MARK[a], ms=9 if a == "BLASTP" else 6.5,
                    color=PAL[a], mec="white", mew=1.0, zorder=4)
            fmt = f"{m:.4f}" if regime == "random_cv" else f"{m:.3f}"
            texts.append(ax.annotate(fmt, (m - sd, y), textcoords="offset points",
                                     xytext=(-7, -2.4), ha="right", fontsize=6.6, color=INK))
        ax.axhline(len(ALIGN) - 1 + GAP / 2, color=MUTED, lw=0.6, ls=(0, (3, 3)), zorder=1)
        ax.set_title(title, loc="left", pad=7)
        ax.set_xlabel("Average precision")

    for i, ax in enumerate(axes):
        ax.set_yticks(ys)
        ax.set_yticklabels(labs if i == 0 else [])
        if i == 0:
            for lab in ax.get_yticklabels()[-len(ALIGN):]:
                lab.set_style("italic")
        ax.xaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.9, max(ys) + 0.95)
        ax.tick_params(axis="y", length=0)

    handles = [
        Line2D([], [], color=MUTED, lw=2.8,
               label="sequence-level 95% CI (left) · ±1 SD across folds (centre, right)"),
        Line2D([], [], color=MUTED, lw=1.4, alpha=.5, label="cluster-level 95% CI (left panel only)"),
        Line2D([], [], color=INK, lw=0, marker="*", ms=8,
               label="alignment comparator: ±1 SD across folds in every panel"),
        Line2D([], [], color=MUTED, lw=0, marker="|", ms=7, mew=1.2,
               label="SD truncated at the ceiling of 1.0")]
    fig.legend(handles=handles, loc="lower center", ncol=1,
               bbox_to_anchor=(0.5, -0.20), handletextpad=.6)
    fig.suptitle("No representation leads under every partition, and an alignment search beats them all",
                 x=0.005, ha="left", y=1.04, fontsize=9.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig2_representations_by_regime.{ext}")

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(rend)) for t in texts]
    clash = [(a[0], b[0]) for i, a in enumerate(boxes) for b in boxes[i + 1:]
             if a[1].overlaps(b[1])]
    plt.close(fig)
    im = Image.open(FIG / "fig2_representations_by_regime.png")
    dpi = im.info.get("dpi", (300,))[0]
    print(f"  width {im.size[0] / dpi:.2f} in (target <= 7.2)")
    print(f"  overlapping value labels: {clash if clash else 'none'}")


if __name__ == "__main__":
    main()
