Decay-rate homogeneity data for the cubic monopole experiment.

These are the inputs to the Figure 5 accuracy benchmark.
To fit the signals from the repository root, run:
  python code/tail_efficiency_benchmark.py --output-dir runs/tail_efficiency_benchmark

Each coordinate-system directory contains:
  config.json          Dedalus simulation configuration
  manifest.json        cache key, including radii and post-processing settings
  raw_ylm_l0.npz       raw extracted l=0, m=0 coefficient a00(t, rho)
  processed_rates.npz  local rate grid and radial spread statistics
  summary.json         late-window quantitative summary

The top-level metadata.json records package versions, git state, and paths.
