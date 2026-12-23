#!/usr/bin/env bash
# Regenerate every final figure, table and document from results/, in one command.
#
#     bash scripts/reproduce_outputs.sh
#
# This does not re-run the analyses: it rebuilds the presentation layer from the
# files already in results/. To regenerate those, see RUN_ORDER.md.
#
# Order matters in two places. make_figures.py also writes a superseded Figure 2,
# so make_figure2.py must run after it; and make_supplementary_tables.py must run
# after the analyses that write the results/ files it reads.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== tables 1-8 and S1-S6 =="
BLML_ALLOW_SUPERSEDED=1 python3 scripts/make_tables.py

echo "== figures 1, 3, 4 and S1-S4 =="
BLML_ALLOW_SUPERSEDED=1 python3 scripts/make_figures.py

echo "== figure 2, from the six-decimal fold metrics =="
python3 scripts/make_figure2.py

echo "== supplementary tables S7-S17 =="
python3 scripts/make_supplementary_tables.py

echo "== manuscript and supplement =="
python3 build_documents.py

echo
echo "done: figures/, tables/, and the .docx and .pdf documents are current."
