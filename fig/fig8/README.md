# Figure 7: Non-Generic Cubic Monopole Cancellation

This directory contains the material for the generic versus tuned cubic
monopole comparison.

- `data/generic_lambda_1/`: generic comparison run.
- `data/tuned_bisection/`: tuned run used in the paper figure.
- `data/tuning_archive/`: auxiliary bisection/tuning data used for
  provenance plots.
- `../../code/axisym_p3_bisect.py`: evolution and bisection driver.
- `scripts/p3_counterexample_generic_vs_tuned.py`: production plotting
  script used for the paper figure.
- `plots/p3_counterexample_signal.pdf` and
  `plots/p3_counterexample_decay_rate.pdf`: panels included in the paper.

This directory retains its original name, `fig8`.

To regenerate the plots from the stored data, run:

```bash
./make_figure.sh
```
