"""Alignment-search comparator: BLASTP and DIAMOND on the identical folds.

Reviewer concern 7 of the third review. A central motivation for learned
representations is the divergent sequence with no close reference, so the
reference point has to be an alignment search, not a 3-mer nearest neighbour.

For each fold a protein database is built from that fold's training sequences
alone and the test fold is searched against it. No external database is
consulted: the comparator sees exactly the same training sequences and labels as
every model. The single best hit by bitscore supplies the predicted label; a
query with no hit is assigned the negative class and counted. For ranking
metrics each query is scored by (best bitscore to a training positive) minus
(best bitscore to a training negative).

This is nearest-neighbour label transfer by alignment. It is NOT a curated
reference tool such as CARD, ResFinder or AMRFinderPlus, and no claim about
those tools follows from it.

blastp and diamond must be on PATH (conda install -c bioconda blast diamond).
Versions used for the published numbers: BLAST+ 2.17.0+, DIAMOND 2.2.9.

Writes, under results/:
  alignment_baseline.tsv         pooled metrics per tool and regime
  alignment_baseline_folds.tsv   fold-mean metrics per tool and regime
  alignment_within_family.tsv    BLASTP within OXA, KPC, GES and OXA 90% clusters
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             balanced_accuracy_score, accuracy_score, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GroupKFold

_ROOT = Path(os.environ.get("BLML_ROOT", Path(__file__).resolve().parent.parent))
RES = _ROOT / "results"
B = RES / "blast"
B.mkdir(parents=True, exist_ok=True)
SEED = 42
COLS = ["q", "s", "pident", "length", "qlen", "slen", "bits", "evalue"]
FMT = "6 qseqid sseqid pident length qlen slen bitscore evalue"


def log(*a):
    print(*a, flush=True)


def need(*tools):
    missing = [t for t in tools if shutil.which(t) is None]
    if missing:
        raise SystemExit(
            f"not found on PATH: {', '.join(missing)}\n"
            "  conda install -c bioconda blast diamond\n"
            "Published numbers used BLAST+ 2.17.0+ and DIAMOND 2.2.9.")


def write_folds(tag, folds, y, seqs):
    for k, (tr, te) in enumerate(folds):
        with open(B / f"{tag}_f{k}_train.fasta", "w") as f:
            for i in tr:
                f.write(f">tr{i}_{y[i]}\n{seqs[i]}\n")
        with open(B / f"{tag}_f{k}_test.fasta", "w") as f:
            for i in te:
                f.write(f">te{i}\n{seqs[i]}\n")


def search(tag, k, tool):
    """Run one fold's search; returns the hit table path."""
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    tr = B / f"{tag}_f{k}_train.fasta"
    te = B / f"{tag}_f{k}_test.fasta"
    pre = "bp" if tool == "BLASTP" else "dm"
    out = B / f"{pre}_{tag}_f{k}.tsv"
    if out.exists():
        return out
    db = tmp / f"db_{pre}_{tag}_{k}"
    if tool == "BLASTP":
        subprocess.run(["makeblastdb", "-in", str(tr), "-dbtype", "prot",
                        "-out", str(db), "-logfile", os.devnull], check=True)
        with open(out, "w") as fh:
            subprocess.run(["blastp", "-query", str(te), "-db", str(db), "-outfmt", FMT,
                            "-max_target_seqs", "25", "-evalue", "10",
                            "-num_threads", "2"], check=True, stdout=fh)
    else:
        subprocess.run(["diamond", "makedb", "--in", str(tr), "-d", str(db), "--quiet"],
                       check=True)
        with open(out, "w") as fh:
            subprocess.run(["diamond", "blastp", "-q", str(te), "-d", str(db),
                            "--outfmt", "6", "qseqid", "sseqid", "pident", "length",
                            "qlen", "slen", "bitscore", "evalue",
                            "--max-target-seqs", "25", "--evalue", "10",
                            "--threads", "2", "--quiet"], check=True, stdout=fh)
    for p in tmp.glob(f"db_{pre}_{tag}_{k}*"):
        p.unlink(missing_ok=True)
    return out


def score_fold(path, te):
    """Top-hit label and a positive-minus-negative bitscore, per held-out query."""
    h = pd.read_csv(path, sep="\t", header=None, names=COLS)
    if not len(h):
        return {}, {}
    h["slab"] = h.s.str.rsplit("_", n=1).str[1].astype(int)
    h["qi"] = h.q.str.slice(2).astype(int)
    best = h.loc[h.groupby("qi").bits.idxmax()]
    lab = dict(zip(best.qi, best.slab))
    bp = h[h.slab == 1].groupby("qi").bits.max()
    bn = h[h.slab == 0].groupby("qi").bits.max()
    pred, sc = {}, {}
    for i in te:
        if i in lab:
            pred[i] = int(lab[i])
            sc[i] = float(bp.get(i, 0.0)) - float(bn.get(i, 0.0))
        else:
            pred[i] = 0
            sc[i] = 0.0
    return pred, sc


def metrics(yy, pr, sc):
    tn, fp, fn, tp = confusion_matrix(yy, pr, labels=[0, 1]).ravel()
    return dict(sensitivity=round(tp / max(tp + fn, 1), 4),
                specificity=round(tn / max(tn + fp, 1), 4),
                precision=round(tp / max(tp + fp, 1), 4),
                balanced_accuracy=round(balanced_accuracy_score(yy, pr), 4),
                accuracy=round(accuracy_score(yy, pr), 4),
                AP=round(average_precision_score(yy, sc), 4),
                ROC_AUC=round(roc_auc_score(yy, sc), 4),
                TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn))


def main():
    need("blastp", "makeblastdb", "diamond")
    sp = pd.read_parquet(RES / "splits.parquet")
    m = sp.label_func.notna().to_numpy()
    cur = sp[m].reset_index(drop=True)
    y = cur.label_func.to_numpy().astype(int)
    seqs = cur.seq.astype(str).to_numpy()
    fam = cur.fam2.astype(str).to_numpy()
    clu = cur.cluster_id.to_numpy()
    mm = np.load(RES / "mmseqs" / "mmseqs_labels.npy")[m, 2]
    z = np.zeros(len(y))

    REG = {
        "random_cv": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(z, y)),
        "family_heldout": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                               .split(z, y, groups=fam)),
        "curated_cluster_heldout": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                                        .split(z, y, groups=clu)),
        "mmseqs_cluster_heldout": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                                       .split(z, y, groups=mm)),
    }
    pooled, folded = [], []
    for rg, folds in REG.items():
        write_folds(rg, folds, y, seqs)
        for tool in ("BLASTP", "DIAMOND"):
            pred = np.full(len(y), -1)
            sc = np.zeros(len(y))
            nohit = 0
            per = []
            for k, (tr, te) in enumerate(folds):
                hits = search(rg, k, tool)
                p, s = score_fold(hits, te)
                for i in te:
                    pred[i], sc[i] = p[i], s[i]
                h = pd.read_csv(hits, sep="\t", header=None, names=COLS)
                seen = set(h.q.str.slice(2).astype(int)) if len(h) else set()
                nohit += sum(1 for i in te if i not in seen)
                if 0 < y[te].sum() < len(te):
                    per.append((average_precision_score(y[te], sc[te]),
                                roc_auc_score(y[te], sc[te]),
                                balanced_accuracy_score(y[te], pred[te])))
            per = np.array(per)
            pooled.append(dict(tool=tool, regime=rg, no_hit=int(nohit), **metrics(y, pred, sc)))
            folded.append(dict(tool=tool, regime=rg,
                               ap_fold_mean=round(per[:, 0].mean(), 4),
                               ap_fold_sd=round(per[:, 0].std(ddof=1), 4),
                               roc_fold_mean=round(per[:, 1].mean(), 4),
                               bacc_fold_mean=round(per[:, 2].mean(), 4),
                               n_folds=len(per)))
            log(f"  {tool} {rg}: AP {folded[-1]['ap_fold_mean']} "
                f"± {folded[-1]['ap_fold_sd']}, bacc {folded[-1]['bacc_fold_mean']}")
    pd.DataFrame(pooled).to_csv(RES / "alignment_baseline.tsv", sep="\t", index=False)
    pd.DataFrame(folded).to_csv(RES / "alignment_baseline_folds.tsv", sep="\t", index=False)

    # ---- within the mixed families, and within OXA with 90% clusters held out
    famU = cur.fam2.astype(str).str.upper().to_numpy()
    allidx = np.arange(len(y))
    wfc = pd.read_parquet(RES / "curated_wf.parquet").wf_cluster.to_numpy()
    WF = {}
    for f in ("OXA", "KPC", "SHV", "GES"):
        idx = np.flatnonzero(famU == f)
        yy = y[idx]
        if min(int(yy.sum()), int((yy == 0).sum())) < 5:
            log(f"  {f}: too few of one class for 5-fold, skipped")
            continue
        WF[f] = [(idx[tr], idx[te]) for tr, te in
                 StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(idx)), yy)]
    oxa = np.flatnonzero(famU == "OXA")
    WF["OXA_clust"] = [(oxa[tr], oxa[te]) for tr, te in
                       GroupKFold(5).split(np.zeros(len(oxa)), y[oxa], groups=wfc[oxa])]

    rows = []
    for name, folds in WF.items():
        # training is the whole curated set minus the held-out members
        fl = [(np.setdiff1d(allidx, te), te) for _, te in folds]
        write_folds(f"wf{name}", fl, y, seqs)
        pred, sc = {}, {}
        for k, (tr, te) in enumerate(fl):
            p, s = score_fold(search(f"wf{name}", k, "BLASTP"), te)
            pred.update(p)
            sc.update(s)
        idx = np.array(sorted(pred))
        yy = y[idx]
        pr = np.array([pred[i] for i in idx])
        ss = np.array([sc[i] for i in idx])
        mt = metrics(yy, pr, ss)
        rows.append(dict(regime=name, n=len(idx), pos=int(yy.sum()), neg=int((yy == 0).sum()),
                         majority_acc=round(float(max(yy.mean(), 1 - yy.mean())), 4),
                         negatives_found=mt["TN"], negatives_total=int((yy == 0).sum()), **mt))
        log(f"  BLASTP within {name}: ROC-AUC {mt['ROC_AUC']}, specificity {mt['specificity']}")
    pd.DataFrame(rows).to_csv(RES / "alignment_within_family.tsv", sep="\t", index=False)
    log("done")


if __name__ == "__main__":
    main()
