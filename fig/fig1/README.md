# Figure 1: Penrose Diagrams

Paper label: `fig:penrose_diagrams`.

Final plots:

- `plots/stationary.pdf`
- `plots/homothetic.pdf`

Sources:

- `stationary.tex`
- `homothetic.tex`
- `half_labels.tex`
- `scripts/generate_penrose_data.py`
- `data/stationary.csv`
- `data/homothetic.csv`

The stationary data uses offsets obtained from uniformly spaced intersection
points on `\scri^+`, `t_0=tan(pi(s-1/2))`. The family is shifted so that one
slice has `s=1/2`, hence `t_0=0`, while keeping the visible intersections
roughly uniform along null infinity.

The homothetic source data contains 21 generated slices; `homothetic.tex` plots
the first 20 of them.

Regenerate from this directory:

```bash
./make_figure.sh
```
