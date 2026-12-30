#!/usr/bin/env bash
# End-to-end reproduction script for:
# "Hidden in Plain Sight: Implicit Self-Admitted Technical Debt in AI-Agent Code"
# Run from: research/implicit_ai_satd/
set -euo pipefail

PYTHON="${PYTHON:-/home/antigravity/.venv_satd/bin/python}"
export RAW="${RAW:-data/raw/aidev_v4}"
export WORK="${WORK:-data/processed}"
export WORKERS="${WORKERS:-4}"

echo "=== [1/9] Mining AIDev v4 commits, diff context & unseeded control ==="
"$PYTHON" -u scripts/01_mine_aidev_extended.py

echo "=== [2/9] Computing clustered statistical models (M1-M6, prod-only, shortcuts) ==="
"$PYTHON" -u scripts/02_statistical_models.py

echo "=== [3/9] Running human code-reviewer blindness study ==="
"$PYTHON" -u scripts/03_reviewer_blindness.py

echo "=== [4/9] Auditing ~16-month post-merge survival at live GitHub HEAD ==="
"$PYTHON" -u scripts/04_postmerge_survival.py

echo "=== [5/9] Running 4-artifact Sutoyo SATDAUG paraphrase-leakage audit ==="
"$PYTHON" -u scripts/05_leakage_audit.py

echo "=== [6/9] Running MIDE counterfactual marker-dropout & calibration pipeline ==="
"$PYTHON" -u scripts/06_marker_invariant_pipeline.py --stage all

echo "=== [7/9] Running taxonomy, Monroe Fightin' Words & building blind rater kit ==="
"$PYTHON" -u scripts/07_taxonomy_and_lexical.py
"$PYTHON" -u human_validation/build_rater_kit.py
"$PYTHON" -u human_validation/score_human_labels.py --selftest

echo "=== [8/9] Running unseeded discovery & MIDE + diff-context fusion ==="
"$PYTHON" -u scripts/08_diff_context_and_unseeded.py

echo "=== [9/9] Generating publication figures & compiling IEEEtran PDF ==="
"$PYTHON" -u scripts/09_make_figures.py
(
  cd paper
  pdflatex -interaction=nonstopmode main.tex
  bibtex main
  pdflatex -interaction=nonstopmode main.tex
  pdflatex -interaction=nonstopmode main.tex
)
echo "=== DONE: paper/main.pdf compiled cleanly ==="
