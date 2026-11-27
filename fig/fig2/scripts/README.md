# Figure 2 Convergence Scripts

This directory contains the scripts used for the convergence figure in the
paper.

The data packaged in `../data/convergence_tests_r0_sigma0p1_A100` are the
authoritative record for the published plot.  They use

- stationary and homothetic evolutions,
- `p=0`, `p=3`, and `p=5`,
- `r0=0`, `sigma=0.1`, `A=100`,
- `Ntheta=16`, `Nphi=4`,
- `Nr=16,24,32,40,48,56,64,80,96`,
- reference resolution `Nr=128`.

To regenerate the plot from the included data, run from `fig/fig2`:

```bash
./make_figure.sh
```

From the repository root, run the paper's convergence cases with:

```sh
python fig/fig2/scripts/run_convergence.py \
  --output runs/convergence_tests_r0_sigma0p1_A100 \
  --sigma 0.1 --amplitude 0=100 --amplitude 3=100 --amplitude 5=100
```

The full command and parameters are recorded in
`../data/convergence_tests_r0_sigma0p1_A100/metadata.json`.
