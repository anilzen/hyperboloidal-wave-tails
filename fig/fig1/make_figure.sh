#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python scripts/generate_penrose_data.py
env LC_ALL=C LANG=C latexmk -pdf -interaction=nonstopmode -outdir=plots stationary.tex
env LC_ALL=C LANG=C latexmk -pdf -interaction=nonstopmode -outdir=plots homothetic.tex
if command -v sips >/dev/null 2>&1; then
  sips -s format png plots/stationary.pdf --out plots/stationary.png >/dev/null
  sips -s format png plots/homothetic.pdf --out plots/homothetic.png >/dev/null
fi
rm -f plots/*.aux plots/*.fdb_latexmk plots/*.fls plots/*.log
