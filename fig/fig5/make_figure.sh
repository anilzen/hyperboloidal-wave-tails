#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
python fig/fig5/scripts/tail_efficiency_benchmark.py
