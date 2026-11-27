# Figure 5: Tail Efficiency Benchmark

This directory contains the material for the computational-efficiency
benchmark figure.

- `data/tail_efficiency_benchmark/`: CSV/JSON benchmark data.
- `scripts/tail_efficiency_benchmark.py`: plotting script.
- `plots/tail_efficiency_benchmark.pdf`: figure included in the paper.

Activate the Dedalus environment to regenerate the plot.

```bash
./make_figure.sh
```

Refit the saved stationary and homothetic signals from the repository root:

```sh
python code/tail_efficiency_benchmark.py --output-dir runs/tail_efficiency_benchmark
```
