"""
90_archive_superseded.py
------------------------
Move files from the withdrawn analysis out of the working tree into
archive_withdrawn_2026-06/, preserving them for provenance but keeping them
out of the repository that the manuscript's Data Availability statement
points a reviewer at.

NOTHING IS DELETED. Everything is moved, and a manifest records where each
file went and why. Run with --dry-run first.

Why this matters: the Data Availability statement invites reviewers into this
repository. Several files there contradict the manuscript's Methods, and the
figures correspond to an analysis the manuscript withdraws.

Run:  python scripts/90_archive_superseded.py --dry-run
      python scripts/90_archive_superseded.py
"""

import argparse, json, shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(".").resolve()
ARCHIVE = ROOT / "archive_withdrawn_2026-06"

# (path, reason) -- figures and tables from the withdrawn analysis
FIGURES = [
    ("results/figure1_dataset_composition.png", "shows 1,168 positives; corrected count is 3,861"),
    ("results/figure1_dataset_composition.pdf", "shows 1,168 positives; corrected count is 3,861"),
    ("results/figure2_roc_curve.png", "ROC curve for the withdrawn 0.994 result on circular labels"),
    ("results/figure2_roc_curve.pdf", "ROC curve for the withdrawn 0.994 result on circular labels"),
    ("results/figure3_confusion_matrix.png", "confusion matrix from circular labels"),
    ("results/figure3_confusion_matrix.pdf", "confusion matrix from circular labels"),
    ("results/confusion_matrix.png", "duplicate of figure3, same withdrawn analysis"),
    ("results/confusion_matrix.pdf", "duplicate of figure3, same withdrawn analysis"),
    ("results/roc_curve_exact.png", "superseded ROC curve, circular labels"),
    ("results/roc_curve_exact.pdf", "superseded ROC curve, circular labels"),
    ("results/shap_importance.png", "FROM THE 10-TREE DEPTH-6 MODEL that was never evaluated"),
    ("results/shap_importance.pdf", "FROM THE 10-TREE DEPTH-6 MODEL that was never evaluated"),
    ("results/shap_beeswarm.png", "SHAP on circular labels; superseded by shap_curated_*"),
    ("results/shap_beeswarm.pdf", "SHAP on circular labels; superseded by shap_curated_*"),
    ("results/length_distribution.png", "computed under the withdrawn label set"),
    ("results/length_distribution.pdf", "computed under the withdrawn label set"),
    ("results/supplementary_table_s1.tsv", "old family list (all GES, OXA-51) and UTF-8 mojibake; regenerate"),
]

# scripts whose logic the Methods section now contradicts
SCRIPTS = [
    ("scripts/label_carbapenemase.py", "class_b test never fires; GES labelled wholesale; substring matching"),
    ("scripts/shap_analysis.py", "trains a 10-tree depth-6 forest; produced the withdrawn SHAP figure"),
    ("scripts/train_classifier.py", "trains on the withdrawn label set"),
    ("scripts/train_and_save_model.py", "produced rf_model.joblib on the withdrawn label set"),
    ("scripts/figure_shap_beeswarm.py", "superseded by shap_curated.py"),
    ("scripts/figure_roc_exact.py", "superseded"),
    ("scripts/figure_length_distribution.py", "superseded"),
    ("scripts/final_figures.py", "superseded"),
    ("scripts/generate_figures.py", "superseded"),
    ("scripts/generate_table_s1.py", "regenerates the old family list"),
    ("scripts/debug_shap.py", "scratch file"),
    ("scripts/inspect_bldb.py", "scratch file"),
]

# models and derived data built on the withdrawn labels
ARTEFACTS = [
    ("rf_model.joblib", "random forest trained on the withdrawn label set"),
    ("data/bldb_labelled.parquet", "1.2 GB, carries the withdrawn labels; regenerate if needed"),
]

# the previous manuscript draft
DRAFTS = [
    ("manuscript/carbapenemase_ml.md", "reports accuracy 1.00 and the withdrawn SHAP values"),
]

# superseded intermediate results from the revision itself
INTERMEDIATE = [
    ("results/all_embeddings_benchmark.tsv", "300-tree run, superseded by canonical.tsv"),
    ("results/curated_benchmark.tsv", "superseded by canonical.tsv"),
    ("results/mixed_family_detail.tsv", "superseded by canonical_detail_*"),
    ("results/family_heldout_per_fold.tsv", "superseded by canonical.tsv"),
    ("results/concordance_sensitivity.tsv", "300-tree run, superseded by the 500-tree rerun"),
    ("results/curated_mixed_family_breakdown.tsv", "superseded by canonical_detail_*"),
    ("results/stage6_stats.json", "superseded by canonical.tsv"),
]

GROUPS = [("figures", FIGURES), ("scripts", SCRIPTS), ("artefacts", ARTEFACTS),
          ("drafts", DRAFTS), ("intermediate", INTERMEDIATE)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    manifest = {"archived_utc": datetime.now(timezone.utc).isoformat(),
                "note": "Files from the withdrawn family-label analysis. Nothing deleted.",
                "groups": {}}
    moved = missing = 0

    for group, items in GROUPS:
        dest_dir = ARCHIVE / group
        entries = []
        for rel, reason in items:
            src = ROOT / rel
            if not src.exists():
                print(f"  (absent) {rel}")
                missing += 1
                continue
            dest = dest_dir / Path(rel).name
            print(f"  {'would move' if args.dry_run else 'moving'}: {rel}\n      -> {dest.relative_to(ROOT)}\n      reason: {reason}")
            if not args.dry_run:
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dest))
            entries.append({"original_path": rel, "reason": reason})
            moved += 1
        manifest["groups"][group] = entries

    print(f"\n{'would move' if args.dry_run else 'moved'}: {moved} files;  absent: {missing}")

    if not args.dry_run and moved:
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        (ARCHIVE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (ARCHIVE / "README.md").write_text(
            "# Withdrawn analysis, archived\n\n"
            "These files belong to the first version of this study, in which\n"
            "carbapenemase labels were assigned by matching family names. That\n"
            "analysis is withdrawn: see the Methods and Discussion of the current\n"
            "manuscript for why.\n\n"
            "They are kept for provenance. **Do not cite, reuse, or submit any\n"
            "figure or table from this directory.** In particular,\n"
            "`shap_importance.png` was generated by a ten-tree, depth-six forest\n"
            "that was never evaluated, and does not correspond to any reported model.\n\n"
            "`MANIFEST.json` records each file's original path and the reason it was\n"
            "archived.\n", encoding="utf-8")
        print(f"wrote {ARCHIVE.name}/MANIFEST.json and README.md")
        print("\nAdd to .gitignore so the archive does not ship with the repo:")
        print("  archive_withdrawn_2026-06/")

    print("\nStill to regenerate for the manuscript:")
    print("  - Supplementary Table S1 (corrected family list, UTF-8)")
    print("  - Figure: dataset composition under both label sets")
    print("  - Figure: length distribution under curated labels")
    print("  - Figure: SHAP from the canonical model (shap_curated.py writes the data)")


if __name__ == "__main__":
    main()
