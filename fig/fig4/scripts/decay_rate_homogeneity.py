from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import dedalus
import dedalus.public as d3
import numpy as np

from simulation_helpers import (
    SimulationConfig,
    local_exponential_rate,
    local_power_index,
    run_simulation,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "runs/decay_rate_homogeneity_lm00_p3"


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


def mode_index(mode_list, ell: int, m: int) -> int:
    target = (int(ell), int(m))
    for k, mode in enumerate(mode_list):
        if tuple(mode) == target:
            return k
    raise ValueError(f"mode {(ell, m)} not found")


def run_command(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, cls=NumpyEncoder, sort_keys=True)


def json_normalized(payload: dict) -> dict:
    return json.loads(json.dumps(payload, cls=NumpyEncoder, sort_keys=True))


def display_path(path: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def build_radii(args: argparse.Namespace) -> np.ndarray:
    if args.radii_mode == "uniform":
        radii = np.linspace(args.rho_min, args.rho_max, args.num_radii)
    elif args.radii_mode == "scri-geometric":
        if args.num_radii < 2:
            raise ValueError("--num-radii must be at least 2 for scri-geometric radii")
        if not args.rho_min < args.rho_max:
            raise ValueError("--rho-min must be smaller than --rho-max")
        x = np.linspace(0.0, 1.0, args.num_radii)
        alpha = float(args.scri_cluster_alpha)
        if alpha <= 0:
            raise ValueError("--scri-cluster-alpha must be positive")
        span = args.rho_max - args.rho_min
        distances_from_scri = span * np.expm1(alpha * x) / np.expm1(alpha)
        radii = args.rho_max - distances_from_scri
    else:
        raise ValueError(f"unknown radii mode {args.radii_mode!r}")
    if not np.any(np.isclose(radii, 1.0, rtol=1e-12, atol=1e-12)):
        radii = np.r_[radii, 1.0]
    radii = np.unique(np.round(radii, 14))
    radii.sort()
    return radii


def make_config(args: argparse.Namespace, coordinate_system: str, radii: np.ndarray) -> SimulationConfig:
    if coordinate_system == "homothetic":
        t_end = args.homothetic_t_end
        dt = args.homothetic_dt
        diag_every = args.homothetic_diag_every
    elif coordinate_system == "hyperboloid":
        t_end = args.stationary_t_end
        dt = args.stationary_dt
        diag_every = args.stationary_diag_every
    else:
        raise ValueError("coordinate_system must be homothetic or hyperboloid")

    cfg = SimulationConfig(
        Nphi=args.nphi,
        Ntheta=args.ntheta,
        Nr=args.nr,
        init_type="lm",
        amplitude=args.amplitude,
        ell_init=0,
        m_init=0,
        r0=args.r0,
        sigma=args.sigma,
        nonlinear_power=3,
        t_end=t_end,
        dt_sim=dt,
        dealias=(1, 1, 1),
        diag_extract_radii=tuple(float(r) for r in radii),
        diag_extract_every=diag_every,
        diag_energy_every=diag_every,
        diag_lmax=0,
        solver_ncc_cutoff=args.solver_ncc_cutoff,
        solver_entry_cutoff=args.solver_entry_cutoff,
        solver_max_ncc_terms=None,
    )
    cfg.validate()
    return cfg


def manifest_for(args: argparse.Namespace, coordinate_system: str, cfg: SimulationConfig, radii: np.ndarray) -> dict:
    return {
        "script": "code/decay_rate_homogeneity.py",
        "coordinate_system": coordinate_system,
        "config": asdict(cfg),
        "radii": radii.tolist(),
        "rate_processing": {
            "smooth_window": args.smooth_window,
            "eps": args.eps,
            "spread_rho_min": args.spread_rho_min,
            "spread_rho_max": args.spread_rho_max,
        },
    }


def cache_is_compatible(path: Path, manifest: dict) -> bool:
    if not path.exists():
        return False
    old = read_json(path)
    return old == json_normalized(manifest)


def extract_a00(sol: dict) -> dict[str, np.ndarray]:
    ylm = sol["diagnostics"]["ylm"]
    times = np.asarray(ylm["times"], dtype=float)
    radii = np.asarray(ylm["radii"], dtype=float)
    alm = np.asarray(ylm["alm"], dtype=float)
    k00 = mode_index(ylm["mode_list"], 0, 0)
    return {
        "times": times,
        "radii": radii,
        "a00": alm[:, :, k00],
        "alm": alm,
        "ell": np.asarray(ylm["ell"], dtype=int),
        "m": np.asarray(ylm["m"], dtype=int),
    }


def finite_nanpercentile(values: np.ndarray, percentile: float) -> np.ndarray:
    out = np.full(values.shape[0], np.nan, dtype=float)
    for i, row in enumerate(values):
        row = row[np.isfinite(row)]
        if row.size:
            out[i] = float(np.percentile(row, percentile))
    return out


def compute_rates(
    coordinate_system: str,
    times: np.ndarray,
    a00: np.ndarray,
    *,
    radii: np.ndarray,
    smooth_window: int,
    eps: float,
    spread_rho_min: float,
    spread_rho_max: float,
) -> dict[str, np.ndarray | str]:
    times = np.asarray(times, dtype=float)
    radii = np.asarray(radii, dtype=float)
    a00 = np.asarray(a00, dtype=float)
    if a00.shape != (times.size, radii.size):
        raise ValueError("a00 must have shape (ntimes, nradii)")

    q_local = np.full_like(a00, np.nan, dtype=float)
    if coordinate_system == "homothetic":
        rate_kind = "local_exponential_rate"
        if times.size >= 3:
            for j in range(radii.size):
                q_local[:, j] = local_exponential_rate(
                    times,
                    a00[:, j],
                    use_abs=True,
                    eps=eps,
                    smooth_window=smooth_window,
                )
    elif coordinate_system == "hyperboloid":
        rate_kind = "local_power_index"
        positive = times > 0
        idx = np.where(positive)[0]
        if idx.size >= 3:
            for j in range(radii.size):
                q_local[idx, j] = local_power_index(
                    times[idx],
                    a00[idx, j],
                    use_abs=True,
                    eps=eps,
                    smooth_window=smooth_window,
                )
    else:
        raise ValueError("coordinate_system must be homothetic or hyperboloid")

    rmask = (radii >= spread_rho_min) & (radii <= spread_rho_max)
    q_sub = q_local[:, rmask]
    q_p10 = finite_nanpercentile(q_sub, 10)
    q_p50 = finite_nanpercentile(q_sub, 50)
    q_p90 = finite_nanpercentile(q_sub, 90)

    q_min = np.full(times.size, np.nan, dtype=float)
    q_max = np.full(times.size, np.nan, dtype=float)
    for i, row in enumerate(q_sub):
        row = row[np.isfinite(row)]
        if row.size:
            q_min[i] = float(np.min(row))
            q_max[i] = float(np.max(row))

    return {
        "coordinate_system": coordinate_system,
        "rate_kind": rate_kind,
        "times": times,
        "radii": radii,
        "a00": a00,
        "q_local": q_local,
        "q_p10": q_p10,
        "q_p50": q_p50,
        "q_p90": q_p90,
        "spread_p90_p10": q_p90 - q_p10,
        "spread_max_min": q_max - q_min,
        "q_min": q_min,
        "q_max": q_max,
    }


def summarize_rates(args: argparse.Namespace, coordinate_system: str, rates: dict) -> dict:
    times = np.asarray(rates["times"], dtype=float)
    radii = np.asarray(rates["radii"], dtype=float)
    q = np.asarray(rates["q_local"], dtype=float)
    spread = np.asarray(rates["spread_p90_p10"], dtype=float)
    if coordinate_system == "homothetic":
        t_min = args.homothetic_summary_min
        t_max = args.homothetic_summary_max
    else:
        t_min = args.stationary_summary_min
        t_max = args.stationary_summary_max
    tmask = (times >= t_min) & (times <= t_max)
    scri_idx = int(np.argmin(np.abs(radii - 1.0)))
    interior_idx = int(np.argmin(np.abs(radii - args.summary_interior_rho)))
    return {
        "coordinate_system": coordinate_system,
        "rate_kind": rates["rate_kind"],
        "summary_window": [t_min, t_max],
        "interior_rho": float(radii[interior_idx]),
        "scri_rho": float(radii[scri_idx]),
        "median_spread_p90_p10": float(np.nanmedian(spread[tmask])),
        "mean_spread_p90_p10": float(np.nanmean(spread[tmask])),
        "median_spread_max_min": float(np.nanmedian(np.asarray(rates["spread_max_min"], dtype=float)[tmask])),
        "mean_spread_max_min": float(np.nanmean(np.asarray(rates["spread_max_min"], dtype=float)[tmask])),
        "median_rate_interior": float(np.nanmedian(q[tmask, interior_idx])),
        "median_rate_scri": float(np.nanmedian(q[tmask, scri_idx])),
        "median_rate_all_radii": float(np.nanmedian(q[tmask, :])),
    }


def save_npz(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def run_case(args: argparse.Namespace, coordinate_system: str, radii: np.ndarray) -> dict:
    outdir = Path(args.output).resolve()
    case_dir = outdir / coordinate_system
    case_dir.mkdir(parents=True, exist_ok=True)

    cfg = make_config(args, coordinate_system, radii)
    manifest = manifest_for(args, coordinate_system, cfg, radii)
    manifest_path = case_dir / "manifest.json"
    raw_path = case_dir / "raw_ylm_l0.npz"
    processed_path = case_dir / "processed_rates.npz"
    summary_path = case_dir / "summary.json"
    solution_path = case_dir / "solution.pkl"

    if (
        args.use_cache
        and raw_path.exists()
        and processed_path.exists()
        and cache_is_compatible(manifest_path, manifest)
    ):
        print(f"[cache] {coordinate_system}: {processed_path}", flush=True)
        rates = load_npz(processed_path)
        summary = summarize_rates(args, coordinate_system, rates)
        summary.update(
            {
                "raw_path": display_path(raw_path),
                "processed_path": display_path(processed_path),
            }
        )
        write_json(summary_path, summary)
        return {
            "coordinate_system": coordinate_system,
            "case_dir": case_dir,
            "raw_path": raw_path,
            "processed_path": processed_path,
            "summary": summary,
            "rates": rates,
        }

    print(f"[run] {coordinate_system}", flush=True)
    write_json(manifest_path, manifest)
    write_json(case_dir / "config.json", asdict(cfg))
    sol = run_simulation(cfg, coordinate_system=coordinate_system, diagnostics=True)
    raw = extract_a00(sol)
    save_npz(raw_path, raw)
    if args.save_solution:
        with solution_path.open("wb") as f:
            pickle.dump(sol, f, protocol=pickle.HIGHEST_PROTOCOL)

    rates = compute_rates(
        coordinate_system,
        raw["times"],
        raw["a00"],
        radii=raw["radii"],
        smooth_window=args.smooth_window,
        eps=args.eps,
        spread_rho_min=args.spread_rho_min,
        spread_rho_max=args.spread_rho_max,
    )
    save_npz(processed_path, rates)
    summary = summarize_rates(args, coordinate_system, rates)
    summary.update(
        {
            "raw_path": display_path(raw_path),
            "processed_path": display_path(processed_path),
        }
    )
    write_json(summary_path, summary)
    return {
        "coordinate_system": coordinate_system,
        "case_dir": case_dir,
        "raw_path": raw_path,
        "processed_path": processed_path,
        "summary": summary,
        "rates": rates,
    }


def write_top_level_metadata(args: argparse.Namespace, cases: list[dict]) -> None:
    outdir = Path(args.output).resolve()
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "reproduce": [
            "conda run -n dedalus3 python code/decay_rate_homogeneity.py",
            "conda run -n dedalus3 python fig/decay_rate_homogeneity_curves.py",
        ],
        "python": sys.version,
        "packages": {
            "numpy": np.__version__,
            "dedalus": getattr(dedalus, "__version__", ""),
            "dedalus_public": d3.__name__,
        },
        "git_commit": run_command(["git", "rev-parse", "HEAD"]),
        "git_status_short": run_command(["git", "status", "--short"]),
        "output": display_path(outdir),
        "cases": {
            case["coordinate_system"]: {
                "case_dir": display_path(case["case_dir"]),
                "raw_path": display_path(case["raw_path"]),
                "processed_path": display_path(case["processed_path"]),
                "summary": case["summary"],
            }
            for case in cases
        },
    }
    write_json(outdir / "metadata.json", metadata)

    readme = f"""Decay-rate homogeneity data for the cubic monopole experiment.

Generated by:
  conda run -n dedalus3 python code/decay_rate_homogeneity.py

Plot with:
  conda run -n dedalus3 python fig/decay_rate_homogeneity_curves.py

Each coordinate-system directory contains:
  config.json          Dedalus simulation configuration
  manifest.json        cache key, including radii and post-processing settings
  raw_ylm_l0.npz       raw extracted l=0, m=0 coefficient a00(t, rho)
  processed_rates.npz  local rate grid and radial spread statistics
  summary.json         late-window quantitative summary

The top-level metadata.json records package versions, git state, and paths.
"""
    (outdir / "README.txt").write_text(readme)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate cached data for the stationary-vs-homothetic decay-rate homogeneity figure."
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--nr", type=int, default=96)
    parser.add_argument("--ntheta", type=int, default=6)
    parser.add_argument("--nphi", type=int, default=8)
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--r0", type=float, default=0.3)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--rho-min", type=float, default=0.15)
    parser.add_argument("--rho-max", type=float, default=1.0)
    parser.add_argument("--num-radii", type=int, default=36)
    parser.add_argument(
        "--radii-mode",
        choices=("uniform", "scri-geometric"),
        default="uniform",
        help="Extraction radii: uniform, or geometrically clustered toward rho=rho_max.",
    )
    parser.add_argument(
        "--scri-cluster-alpha",
        type=float,
        default=5.0,
        help="Clustering strength for --radii-mode scri-geometric; larger means denser near scri.",
    )

    parser.add_argument("--stationary-t-end", type=float, default=80.0)
    parser.add_argument("--stationary-dt", type=float, default=0.02)
    parser.add_argument("--stationary-diag-every", type=int, default=10)
    parser.add_argument("--stationary-summary-min", type=float, default=40.0)
    parser.add_argument("--stationary-summary-max", type=float, default=80.0)

    parser.add_argument("--homothetic-t-end", type=float, default=7.0)
    parser.add_argument("--homothetic-dt", type=float, default=0.01)
    parser.add_argument("--homothetic-diag-every", type=int, default=5)
    parser.add_argument("--homothetic-summary-min", type=float, default=4.0)
    parser.add_argument("--homothetic-summary-max", type=float, default=7.0)

    parser.add_argument("--smooth-window", type=int, default=9)
    parser.add_argument("--eps", type=float, default=1e-300)
    parser.add_argument("--spread-rho-min", type=float, default=0.2)
    parser.add_argument("--spread-rho-max", type=float, default=1.0)
    parser.add_argument("--summary-interior-rho", type=float, default=0.35)
    parser.add_argument("--solver-ncc-cutoff", type=float, default=1e-18)
    parser.add_argument("--solver-entry-cutoff", type=float, default=1e-18)
    parser.add_argument("--save-solution", action="store_true")
    parser.add_argument("--coordinates", nargs="+", choices=("hyperboloid", "homothetic"), default=("hyperboloid", "homothetic"))
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    outdir = Path(args.output).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    radii = build_radii(args)
    cases = []
    for coordinate_system in args.coordinates:
        cases.append(run_case(args, coordinate_system, radii))
    write_top_level_metadata(args, cases)

    for case in cases:
        summary = case["summary"]
        print(
            "[summary] {coordinate_system}: median max-min spread={spread:.6g}, "
            "interior={interior:.6g}, scri={scri:.6g}".format(
                coordinate_system=summary["coordinate_system"],
                spread=summary["median_spread_max_min"],
                interior=summary["median_rate_interior"],
                scri=summary["median_rate_scri"],
            ),
            flush=True,
        )
    print(outdir / "metadata.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
