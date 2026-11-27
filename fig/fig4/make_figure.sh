#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python scripts/decay_rate_homogeneity_curves.py \
  --stationary-case-dir data/decay_rate_homogeneity_sigma0p5_tau1040_scri_cluster20_nr96/hyperboloid \
  --homothetic-case-dir data/decay_rate_homogeneity_sigma0p5_tau8p1_homothetic_nr48_scri_cluster20/homothetic \
  --output-prefix plots/decay_rate_homogeneity_curves
