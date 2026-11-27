# Figure 4: Decay-Rate Homogeneity

Paper label: `fig:decay-rate-homogeneity`.

Final plots and table:

- `plots/decay_rate_homogeneity_curves.pdf`
- `plots/decay_rate_homogeneity_curves.png`
- `plots/decay_rate_homogeneity_curves.csv`

Included data:

- `data/decay_rate_homogeneity_sigma0p5_tau1040_scri_cluster20_nr96`
- `data/decay_rate_homogeneity_sigma0p5_tau8p1_homothetic_nr48_scri_cluster20`

Included scripts:

- `scripts/decay_rate_homogeneity.py`
- `scripts/decay_rate_homogeneity_curves.py`
- `scripts/plot_local_decay_rates.py`
- `scripts/plot_radial_profiles.py`
- `scripts/simulation_helpers.py`

Regenerate the plot from included data:

```bash
./make_figure.sh
```

The `run_stationary.sh` and `run_homothetic.sh` scripts in the data
directories run the paper's cases and write to `runs/`. This figure uses
its own snapshot of the simulation helper.
