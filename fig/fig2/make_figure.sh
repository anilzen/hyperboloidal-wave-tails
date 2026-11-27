#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python scripts/plot_convergence.py \
  --input data/convergence_tests_r0_sigma0p1_A100 \
  --output-dir plots
