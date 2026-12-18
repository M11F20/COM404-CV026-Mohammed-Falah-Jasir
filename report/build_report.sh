#!/usr/bin/env bash
# Build report/report.pdf (needs pdflatex). Run AFTER `python src/evaluate.py`.
set -euo pipefail
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error report.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error report.tex >/dev/null
pages=$(pdfinfo report.pdf 2>/dev/null | awk '/^Pages:/ {print $2}')
echo "report/report.pdf built: ${pages:-?} page(s) (limit: 2)"
grep -c "REPLACE_WITH" report.tex >/dev/null && echo "Reminder: replace every [REPLACE_WITH_...] placeholder in report.tex, then rebuild."
