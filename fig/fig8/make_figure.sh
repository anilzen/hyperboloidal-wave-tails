#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
python fig/fig8/scripts/p3_counterexample_generic_vs_tuned.py
