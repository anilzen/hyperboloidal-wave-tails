Decay-rate homogeneity data for the cubic monopole experiment.

From the repository root, with the Dedalus environment active:
  bash fig/fig4/data/decay_rate_homogeneity_sigma0p5_tau8p1_homothetic_nr48_scri_cluster20/run_homothetic.sh

Plot with:
  bash fig/fig4/make_figure.sh

Each coordinate-system directory contains:
  config.json          Dedalus simulation configuration
  manifest.json        cache key, including radii and post-processing settings
  raw_ylm_l0.npz       raw extracted l=0, m=0 coefficient a00(t, rho)
  processed_rates.npz  local rate grid and radial spread statistics
  summary.json         late-window quantitative summary

The top-level metadata.json records package versions, git state, and paths.
