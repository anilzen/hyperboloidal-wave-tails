# Figure 6: Non-Compact Data at Scri

This directory contains the material for the non-compact-at-scri tail
survey figure.

- `data/`: processed Dedalus diagnostics for the nonlinear, p=7, and
  source-free linear runs.
- `../../code/homothetic_tail_survey.py`: evolution driver. The run commands
  are in the respective `metadata.json` files.
- `scripts/noncompact_scri_tail_survey_by_ell.py`: production plotting
  script used for the paper figure.
- `plots/noncompact_scri_tail_survey_by_ell_sigma0p75_nr64_A10_tau8p1_dt002.pdf`:
  figure included in the paper.

Activate the Dedalus environment to regenerate the plot.

```bash
./make_figure.sh
```
