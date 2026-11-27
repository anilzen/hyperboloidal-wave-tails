#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python scripts/plot_energy_balance_diagnostics.py \
  --data-dir data/energy_balance_regular_dt0001 \
  --output-prefix plots/energy_balance_diagnostics
