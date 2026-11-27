# Figure 3: Energy Balance Diagnostics

Paper label: `fig:energy-balance-diagnostics`.

Final plots and table:

- `plots/energy_balance_diagnostics.pdf`
- `plots/energy_balance_diagnostics.png`
- `plots/energy_balance_diagnostics.csv`

Included data:

- `data/energy_balance_regular_dt0001`

Included scripts:

- `scripts/energy_balance_diagnostics.py`
- `scripts/plot_energy_balance_diagnostics.py`
- `scripts/simulation_helpers.py`

Regenerate the plot from included data:

```bash
./make_figure.sh
```

From the repository root, rerun the linear test with:

```sh
python fig/fig3/scripts/energy_balance_diagnostics.py \
  --output runs/energy_balance_regular_dt0001 --no-use-cache
```

The figure script uses its own snapshot of the simulation helper.
