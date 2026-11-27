# hyperboloidal-wave-tails

Dedalus simulations and figure data for Anıl Zenginoğlu, Sebastiano Bernuzzi,
and Andrea Nützi, “Semilinear wave equations in homothetic hyperboloidal
coordinates and tail decay,” [Physical Review D](https://doi.org/10.1103/1pfg-5v66).

Install [Dedalus v3](https://dedalus-project.readthedocs.io/en/latest/pages/installation.html)
in a conda environment, then activate it. The Dedalus instructions cover MPI,
FFTW, and Apple Silicon. The runs used Python 3.12 and Dedalus 3.0.4. The plotting
scripts use NumPy, SciPy, and Matplotlib. Figure 1 also uses LaTeX with TikZ and
`latexmk`.

## A short run

Activate the Dedalus environment and run the following from the repository root.

```sh
export OMP_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
cd code
python - <<'PYTHON'
from simulation_helpers import SimulationConfig, run_simulation

cfg = SimulationConfig(
    Nr=16, Ntheta=8, Nphi=4,
    ell_init=0, m_init=0, r0=0, sigma=0.5,
    diag_lmax=0, nonlinear_power=3, dt_sim=0.005, t_end=0.02,
)
sol = run_simulation(cfg, coordinate_system="homothetic", diagnostics=True)
print(sol["time"], sol["diagnostics"]["ylm"]["alm"][-1, 0, 0])
PYTHON
```

Use `coordinate_system="hyperboloid"` for stationary coordinates.
The code's `r` is the compactified radius ρ, with null infinity at `r=1`.
The evolved field `u` is the paper's conformal field ψ and time is τ. Both
formulations use `R=1`. Choose angular diagnostic modes that the extraction grid
resolves. For example, four azimuthal points suffice for the monopole run above.

## Figures and data

Run `bash fig/fig2/make_figure.sh` from the repository root to regenerate
Figure 2 from the saved data. The other figures have the same layout and
their own README files. Paper Figures 1–6 are in `fig/fig1` through `fig/fig6`.
Paper Figure 7 is in `fig/fig8`.

The figure directories hold the saved numerical signals or plot inputs, run
configurations, and plotting scripts. The noncompact survey and monopole tuning
drivers are in `code/`. Figure 5 includes the original signals and the script
that fits them. Historical run metadata records the commands and parameters
used to produce the data. Some command paths reflect the original layout.

`fig/table1.csv` records the rates printed in Table I. The underlying runs for
that table are outside this snapshot.

## License

Source code is available under the GNU General Public License, version 3
or any later version. See [LICENSE](LICENSE). The included numerical data
and generated figures are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Dedalus is installed separately under its own license.
