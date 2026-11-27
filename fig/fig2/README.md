# Figure 2: Convergence Tests

Paper label: `fig:convergence`.

Final plots and table:

- `plots/convergence_matrix.pdf`
- `plots/convergence_matrix.png`
- `plots/convergence_table.tex`

Included data:

- `data/convergence_tests_r0_sigma0p1_A100`

Included scripts:

- `scripts/run_convergence.py`
- `scripts/plot_convergence.py`
- `scripts/README.md`

Regenerate the plot from included data:

```bash
./make_figure.sh
```

The included data correspond to the production command stored in
`data/convergence_tests_r0_sigma0p1_A100/metadata.json`: \(r_0=0\),
\(\sigma=0.1\), \(A=100\) for \(p=0,3,5\), \(N_r=16,\ldots,96\),
and reference \(N_r=128\).
