#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
python fig/fig6/scripts/noncompact_scri_tail_survey_by_ell.py
