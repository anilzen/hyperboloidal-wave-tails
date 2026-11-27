from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import dedalus
import numpy as np
from scipy.integrate import cumulative_simpson

from simulation_helpers import SimulationConfig, run_simulation


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "runs/energy_balance_regular_dt0001"


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


def run_command(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, cls=NumpyEncoder, sort_keys=True)


def read_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def normalized_json(payload: dict) -> dict:
    return json.loads(json.dumps(payload, cls=NumpyEncoder, sort_keys=True))


def display_path(path: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def cumulative_flux_integral(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    if x.size < 3:
        out = np.zeros_like(x, dtype=float)
        if x.size > 1:
            out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
        return out
    return np.asarray(cumulative_simpson(y, x=x, initial=0.0), dtype=float)


def make_config(args: argparse.Namespace, coordinate_system: str) -> SimulationConfig:
    cfg = SimulationConfig(
        Nphi=args.nphi,
        Ntheta=args.ntheta,
        Nr=args.nr,
        init_type=args.init_type,
        amplitude=args.amplitude,
        ell_init=args.ell,
        m_init=args.m,
        r0=args.r0,
        sigma=args.sigma,
        t_end=args.t_end,
        dt_sim=args.dt,
        dealias=tuple(args.dealias),
        nonlinear_power=None,
        diag_scale=args.diag_scale,
        diag_extract_radii=(1.0,),
        diag_lmax=0,
        diag_extract_every=max(1, int(round(args.t_end / args.dt)) + 1),
        diag_energy_every=args.diag_every,
        solver_ncc_cutoff=args.solver_ncc_cutoff,
        solver_entry_cutoff=args.solver_entry_cutoff,
        solver_max_ncc_terms=None,
    )
    cfg.validate()
    return cfg


def manifest_for(args: argparse.Namespace, coordinate_system: str, cfg: SimulationConfig) -> dict:
    return {
        "script": "code/energy_balance_diagnostics.py",
        "coordinate_system": coordinate_system,
        "config": asdict(cfg),
        "postprocessing": {
            "balance_law": "E(t)-E(0)+int_0^t F(s) ds = 0",
            "energy_density_version": "linear_poincare_hyperboloid_and_homothetic_v4_inside_simulation_spectral_quadrature",
            "flux_quadrature": "cumulative Simpson in diagnostic time",
            "normalization": "relative to |E(0)|",
        },
    }


def cache_is_compatible(path: Path, manifest: dict) -> bool:
    if not path.exists():
        return False
    return read_json(path) == normalized_json(manifest)


def summarize(times: np.ndarray, energy: np.ndarray, flux: np.ndarray) -> dict:
    order = np.argsort(times)
    times = np.asarray(times[order], dtype=float)
    energy = np.asarray(energy[order], dtype=float)
    flux = np.asarray(flux[order], dtype=float)
    keep = np.r_[True, np.diff(times) > 1e-12]
    times = times[keep]
    energy = energy[keep]
    flux = flux[keep]
    flux_integral = cumulative_flux_integral(flux, times)
    residual = energy - energy[0] + flux_integral
    scale = max(abs(float(energy[0])), 1e-300)
    residual_rel = residual / scale
    return {
        "t_start": float(times[0]),
        "t_end": float(times[-1]),
        "num_samples": int(times.size),
        "energy_initial": float(energy[0]),
        "energy_final": float(energy[-1]),
        "energy_final_over_initial": float(energy[-1] / energy[0]),
        "flux_integral_final": float(flux_integral[-1]),
        "flux_integral_final_over_initial": float(flux_integral[-1] / energy[0]),
        "balance_final_relative": float(residual_rel[-1]),
        "balance_max_abs_relative": float(np.max(np.abs(residual_rel))),
        "balance_rms_relative": float(np.sqrt(np.mean(residual_rel**2))),
        "max_flux": float(np.max(flux)),
        "mean_flux": float(np.mean(flux)),
        "times": times,
        "energy": energy,
        "flux": flux,
        "flux_integral": flux_integral,
        "residual": residual,
        "residual_relative": residual_rel,
    }


def save_npz(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def load_npz(path: Path) -> dict:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def run_case(args: argparse.Namespace, coordinate_system: str) -> dict:
    outdir = Path(args.output).resolve()
    case_dir = outdir / coordinate_system
    case_dir.mkdir(parents=True, exist_ok=True)

    cfg = make_config(args, coordinate_system)
    manifest = manifest_for(args, coordinate_system, cfg)
    manifest_path = case_dir / "manifest.json"
    data_path = case_dir / "energy_balance.npz"
    summary_path = case_dir / "summary.json"

    if args.use_cache and data_path.exists() and cache_is_compatible(manifest_path, manifest):
        print(f"[cache] {coordinate_system}: {display_path(data_path)}", flush=True)
        data = load_npz(data_path)
        summary = {key: value for key, value in read_json(summary_path).items() if not key.startswith("_")}
        return {
            "coordinate_system": coordinate_system,
            "case_dir": case_dir,
            "data_path": data_path,
            "summary": summary,
            "data": data,
        }

    print(f"[run] {coordinate_system}", flush=True)
    write_json(manifest_path, manifest)
    write_json(case_dir / "config.json", asdict(cfg))
    sol = run_simulation(cfg, coordinate_system=coordinate_system, diagnostics=True)
    diag = sol["diagnostics"]
    summary_full = summarize(
        np.asarray(diag["energy_times"], dtype=float),
        np.asarray(diag["energy"], dtype=float),
        np.asarray(diag["flux"], dtype=float),
    )
    data = {
        "times": summary_full.pop("times"),
        "energy": summary_full.pop("energy"),
        "flux": summary_full.pop("flux"),
        "flux_integral": summary_full.pop("flux_integral"),
        "residual": summary_full.pop("residual"),
        "residual_relative": summary_full.pop("residual_relative"),
    }
    save_npz(data_path, data)
    summary = {
        "coordinate_system": coordinate_system,
        "data_path": display_path(data_path),
        "config_path": display_path(case_dir / "config.json"),
        **summary_full,
    }
    write_json(summary_path, summary)
    return {
        "coordinate_system": coordinate_system,
        "case_dir": case_dir,
        "data_path": data_path,
        "summary": summary,
        "data": data,
    }


def write_top_level(args: argparse.Namespace, cases: list[dict]) -> None:
    outdir = Path(args.output).resolve()
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "code/energy_balance_diagnostics.py",
        "command": sys.argv,
        "reproduce": [
            "conda run -n dedalus3 python code/energy_balance_diagnostics.py",
            "conda run -n dedalus3 python fig/energy_balance_diagnostics.py",
        ],
        "python": sys.version,
        "packages": {
            "numpy": np.__version__,
            "dedalus": getattr(dedalus, "__version__", ""),
        },
        "git_commit": run_command(["git", "rev-parse", "HEAD"]),
        "git_status_short": run_command(["git", "status", "--short"]),
        "output_dir": display_path(outdir),
        "cases": {
            case["coordinate_system"]: {
                "case_dir": display_path(case["case_dir"]),
                "data_path": display_path(case["data_path"]),
                "summary": case["summary"],
            }
            for case in cases
        },
    }
    write_json(outdir / "metadata.json", metadata)

    with (outdir / "summary.csv").open("w", newline="") as f:
        fields = [
            "coordinate_system",
            "t_end",
            "num_samples",
            "energy_initial",
            "energy_final_over_initial",
            "flux_integral_final_over_initial",
            "balance_final_relative",
            "balance_max_abs_relative",
            "balance_rms_relative",
            "data_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            row = {field: case["summary"].get(field, "") for field in fields}
            row["coordinate_system"] = case["coordinate_system"]
            writer.writerow(row)

    readme = """Linear energy-balance diagnostics for stationary and homothetic hyperboloidal evolutions.

Generated by:
  conda run -n dedalus3 python code/energy_balance_diagnostics.py

The runs use nonlinear_power=None, so the balance law is
  E(t) - E(0) + int_0^t F(s) ds = 0
with boundary flux F=int_{scri} psi_tau^2 d sigma.
The instantaneous energy density and scri flux are evaluated inside
run_simulation from the current Dedalus fields and spectral quadrature
weights; this script only integrates the recorded flux in time.

Each case directory contains:
  config.json          Simulation configuration
  manifest.json        Cache key
  energy_balance.npz   times, energy, flux, integrated flux, residual
  summary.json         Scalar residual diagnostics
"""
    (outdir / "README.txt").write_text(readme)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run short linear tests of the stationary and homothetic energy-balance laws."
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--nr", type=int, default=64)
    parser.add_argument("--ntheta", type=int, default=8)
    parser.add_argument("--nphi", type=int, default=12)
    parser.add_argument("--dt", type=float, default=0.0001)
    parser.add_argument("--t-end", type=float, default=2.0)
    parser.add_argument("--diag-every", type=int, default=2)
    parser.add_argument("--diag-scale", type=float, default=2.0)
    parser.add_argument("--dealias", nargs=3, type=float, default=[1.0, 1.0, 1.0])
    parser.add_argument("--init-type", choices=["lm", "gaussian"], default="lm")
    parser.add_argument("--ell", type=int, default=2)
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--r0", type=float, default=0.0)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--solver-ncc-cutoff", type=float, default=1e-18)
    parser.add_argument("--solver-entry-cutoff", type=float, default=1e-18)
    parser.add_argument(
        "--coordinates",
        nargs="+",
        choices=("hyperboloid", "homothetic"),
        default=("hyperboloid", "homothetic"),
    )
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    outdir = Path(args.output).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    cases = [run_case(args, coordinate_system) for coordinate_system in args.coordinates]
    write_top_level(args, cases)

    for case in cases:
        summary = case["summary"]
        print(
            "[summary] {coord}: final E/E0={ef:.8f}, intF/E0={ff:.8f}, "
            "max rel residual={res:.3e}".format(
                coord=case["coordinate_system"],
                ef=summary["energy_final_over_initial"],
                ff=summary["flux_integral_final_over_initial"],
                res=summary["balance_max_abs_relative"],
            ),
            flush=True,
        )
    print(display_path(outdir / "metadata.json"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
