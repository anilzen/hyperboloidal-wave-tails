#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../../.."

/usr/bin/time -p python fig/fig4/scripts/decay_rate_homogeneity.py \
  --output runs/decay_rate_homogeneity_sigma0p5_tau1040_scri_cluster20_nr96 \
  --nr 96 \
  --ntheta 4 \
  --nphi 4 \
  --amplitude 1.0 \
  --r0 0.0 \
  --sigma 0.5 \
  --rho-min 0.9 \
  --rho-max 1.0 \
  --num-radii 20 \
  --radii-mode scri-geometric \
  --scri-cluster-alpha 5.0 \
  --stationary-t-end 1040.0 \
  --stationary-dt 0.01 \
  --stationary-diag-every 200 \
  --stationary-summary-min 500.0 \
  --stationary-summary-max 1040.0 \
  --homothetic-t-end 7.0 \
  --homothetic-dt 0.01 \
  --homothetic-diag-every 5 \
  --homothetic-summary-min 4.0 \
  --homothetic-summary-max 7.0 \
  --coordinates hyperboloid \
  --smooth-window 9 \
  --spread-rho-min 0.9 \
  --spread-rho-max 1.0 \
  --summary-interior-rho 0.9 \
  --solver-ncc-cutoff 1e-15 \
  --solver-entry-cutoff 1e-15 \
  --no-use-cache
