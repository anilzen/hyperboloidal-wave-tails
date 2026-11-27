#!/usr/bin/env python3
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))

from simulation_helpers import SimulationConfig, run_simulation


DEFAULT_OUTPUT = ROOT / "runs/convergence_tests"
COORDINATES = ("homothetic", "stationary")
POWERS = (0, 3, 5)
AMPLITUDE_DEFAULTS = {0: 10.0, 3: 10.0, 5: 10.0}


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


def display_path(path: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True, cls=NumpyEncoder)


def read_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def normalized_json(payload: dict) -> dict:
    return json.loads(json.dumps(payload, sort_keys=True, cls=NumpyEncoder))


def run_command(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def coordinate_to_solver(coordinate: str) -> str:
    if coordinate == "stationary":
        return "hyperboloid"
    if coordinate == "homothetic":
        return "homothetic"
    raise ValueError("coordinate must be homothetic or stationary")


def solver_power(p: int) -> int | None:
    return None if int(p) == 0 else int(p)


def case_name(coordinate: str, p: int) -> str:
    return f"{coordinate}/p{int(p)}"


def parse_amplitude(text: str) -> tuple[int, float]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("amplitudes must have the form p=value, e.g. 3=0.5")
    raw_p, raw_value = text.split("=", 1)
    p = int(raw_p.removeprefix("p"))
    if p not in POWERS:
        raise argparse.ArgumentTypeError("amplitude p must be one of 0, 3, or 5")
    value = float(raw_value)
    if value <= 0:
        raise argparse.ArgumentTypeError("amplitude must be positive")
    return p, value


def amplitude_for(args: argparse.Namespace, p: int) -> float:
    return float(args.amplitude_map.get(int(p), AMPLITUDE_DEFAULTS[int(p)]))


def make_config(args: argparse.Namespace, p: int, nr: int) -> SimulationConfig:
    cfg = SimulationConfig(
        Nphi=args.nphi,
        Ntheta=args.ntheta,
        Nr=int(nr),
        init_type="lm",
        amplitude=amplitude_for(args, p),
        ell_init=args.ell,
        m_init=args.m,
        r0=args.r0,
        sigma=args.sigma,
        nonlinear_power=solver_power(p),
        t_end=args.t_end,
        dt_sim=args.dt,
        dealias=(args.dealias_phi, args.dealias_theta, args.dealias_r),
        return_coefficients=True,
        output_scale=1.0,
        solver_ncc_cutoff=args.solver_ncc_cutoff,
        solver_entry_cutoff=args.solver_entry_cutoff,
        solver_max_ncc_terms=None,
        blowup_abs_threshold=args.blowup_abs_threshold,
        blowup_check_every=args.blowup_check_every,
    )
    cfg.validate()
    return cfg


def manifest_for(args: argparse.Namespace, coordinate: str, p: int, nr: int, cfg: SimulationConfig) -> dict:
    return {
        "script": "studies/convergence_tests/run_convergence.py",
        "coordinate_label": coordinate,
        "solver_coordinate_system": coordinate_to_solver(coordinate),
        "p_label": int(p),
        "solver_nonlinear_power": solver_power(p),
        "nr": int(nr),
        "config": asdict(cfg),
        "comparison": {
            "kind": "final coefficient-space self-convergence",
            "reference_nr": int(args.reference_nr),
            "truncate_to_common_coefficient_shape": True,
        },
    }


def cache_is_compatible(manifest_path: Path, manifest: dict) -> bool:
    if not manifest_path.exists():
        return False
    return read_json(manifest_path) == normalized_json(manifest)


def run_one(args: argparse.Namespace, coordinate: str, p: int, nr: int) -> dict:
    case_dir = Path(args.output).resolve() / coordinate / f"p{int(p)}"
    run_dir = case_dir / f"Nr{int(nr):04d}"
    coeff_path = run_dir / "final_coefficients.npz"
    manifest_path = run_dir / "manifest.json"
    config_path = run_dir / "config.json"
    summary_path = run_dir / "summary.json"

    cfg = make_config(args, p, nr)
    manifest = manifest_for(args, coordinate, p, nr, cfg)

    if args.use_cache and coeff_path.exists() and cache_is_compatible(manifest_path, manifest):
        summary = read_json(summary_path)
        print(f"[cache] {case_name(coordinate, p)} Nr={nr}", flush=True)
        return {
            "coordinate": coordinate,
            "p": int(p),
            "nr": int(nr),
            "coeff_path": coeff_path,
            "summary": summary,
        }

    print(
        f"[run] {case_name(coordinate, p)} Nr={nr} "
        f"dt={cfg.dt_sim} t_end={cfg.t_end} A={cfg.amplitude}",
        flush=True,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, manifest)
    write_json(config_path, asdict(cfg))

    sol = run_simulation(cfg, coordinate_system=coordinate_to_solver(coordinate))
    coeff = np.asarray(sol["u_coeff"], dtype=float)
    np.savez_compressed(
        coeff_path,
        coeff=coeff,
        final_time=float(sol["time"]),
        coordinate=coordinate,
        p=int(p),
        nr=int(nr),
    )
    summary = {
        "coordinate": coordinate,
        "solver_coordinate_system": coordinate_to_solver(coordinate),
        "p": int(p),
        "solver_nonlinear_power": solver_power(p),
        "nr": int(nr),
        "final_time": float(sol["time"]),
        "coefficient_shape": list(coeff.shape),
        "coefficient_l2": float(np.linalg.norm(coeff.ravel())),
        "coefficient_linf": float(np.max(np.abs(coeff))) if coeff.size else 0.0,
        "coeff_path": display_path(coeff_path),
        "config_path": display_path(config_path),
        "manifest_path": display_path(manifest_path),
    }
    write_json(summary_path, summary)
    return {
        "coordinate": coordinate,
        "p": int(p),
        "nr": int(nr),
        "coeff_path": coeff_path,
        "summary": summary,
    }


def load_coeff(path: Path) -> np.ndarray:
    with np.load(path) as data:
        return np.asarray(data["coeff"], dtype=float)


def common_slices(a: np.ndarray, b: np.ndarray) -> tuple[slice, ...]:
    if a.ndim != b.ndim:
        raise ValueError(f"cannot compare arrays with ndim {a.ndim} and {b.ndim}")
    return tuple(slice(0, min(sa, sb)) for sa, sb in zip(a.shape, b.shape))


def coefficient_error(coeff: np.ndarray, reference: np.ndarray) -> dict:
    sl = common_slices(coeff, reference)
    c = coeff[sl]
    r = reference[sl]
    diff = c - r
    abs_l2 = float(np.linalg.norm(diff.ravel()))
    rms_l2 = abs_l2 / np.sqrt(diff.size) if diff.size else 0.0
    abs_linf = float(np.max(np.abs(diff))) if diff.size else 0.0
    return {
        "common_shape": list(c.shape),
        "error_l2_abs": abs_l2,
        "error_l2_rms": rms_l2,
        "error_linf_abs": abs_linf,
    }


def exponential_fit(nr: np.ndarray, err: np.ndarray, *, floor: float, enabled: bool) -> dict:
    nr = np.asarray(nr, dtype=float)
    err = np.asarray(err, dtype=float)
    if not enabled:
        return {
            "fit_available": False,
            "fit_enabled": False,
            "fit_floor": float(floor),
            "fit_kappa": np.nan,
            "fit_intercept": np.nan,
            "fit_nr": [],
            "fit_curve": [],
            "fit_mask": [False for _ in err],
        }
    mask = np.isfinite(err) & (err > floor)
    if np.count_nonzero(mask) < 3:
        return {
            "fit_available": False,
            "fit_enabled": True,
            "fit_floor": float(floor),
            "fit_kappa": np.nan,
            "fit_intercept": np.nan,
            "fit_nr": [],
            "fit_curve": [],
            "fit_mask": mask.tolist(),
        }
    slope, intercept = np.polyfit(nr[mask], np.log(err[mask]), 1)
    fit_nr = np.linspace(float(np.min(nr[mask])), float(np.max(nr[mask])), 200)
    return {
        "fit_available": True,
        "fit_enabled": True,
        "fit_floor": float(floor),
        "fit_kappa": -float(slope),
        "fit_intercept": float(intercept),
        "fit_nr": fit_nr,
        "fit_curve": np.exp(intercept + slope * fit_nr),
        "fit_mask": mask.tolist(),
    }


def reduce_case(args: argparse.Namespace, coordinate: str, p: int, run_records: list[dict]) -> dict:
    case_dir = Path(args.output).resolve() / coordinate / f"p{int(p)}"
    reference_record = next(record for record in run_records if record["nr"] == args.reference_nr)
    reference = load_coeff(reference_record["coeff_path"])

    rows = []
    for record in sorted(run_records, key=lambda item: item["nr"]):
        coeff = load_coeff(record["coeff_path"])
        err = coefficient_error(coeff, reference)
        row = {
            "coordinate": coordinate,
            "p": int(p),
            "nr": int(record["nr"]),
            "reference_nr": int(args.reference_nr),
            "is_reference": int(record["nr"] == args.reference_nr),
            "coeff_path": display_path(record["coeff_path"]),
            **err,
        }
        rows.append(row)

    fit_rows = [row for row in rows if not row["is_reference"]]
    fit = exponential_fit(
        np.asarray([row["nr"] for row in fit_rows], dtype=float),
        np.asarray([row["error_l2_rms"] for row in fit_rows], dtype=float),
        floor=args.fit_floor,
        enabled=args.fit_exponential,
    )
    payload = {
        "coordinate": coordinate,
        "solver_coordinate_system": coordinate_to_solver(coordinate),
        "p": int(p),
        "solver_nonlinear_power": solver_power(p),
        "reference_nr": int(args.reference_nr),
        "nr_values": [int(row["nr"]) for row in rows],
        "errors": rows,
        "l2_rms_fit": fit,
        "minimum_l2_rms_error": float(np.nanmin([row["error_l2_rms"] for row in fit_rows])),
        "minimum_linf_abs_error": float(np.nanmin([row["error_linf_abs"] for row in fit_rows])),
    }
    write_json(case_dir / "convergence.json", payload)
    write_csv(case_dir / "convergence.csv", rows)
    return payload


def write_top_level(args: argparse.Namespace, case_payloads: list[dict]) -> None:
    outdir = Path(args.output).resolve()
    rows = []
    for payload in case_payloads:
        for row in payload["errors"]:
            rows.append(
                {
                    **row,
                    "fit_kappa_l2_rms": payload["l2_rms_fit"]["fit_kappa"],
                    "fit_available": payload["l2_rms_fit"]["fit_available"],
                }
            )
    write_csv(outdir / "summary.csv", rows)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "studies/convergence_tests/run_convergence.py",
        "command": sys.argv,
        "purpose": "coefficient-space self-convergence for stationary and homothetic evolutions at p=0,3,5",
        "python": sys.version,
        "packages": {
            "numpy": np.__version__,
            "dedalus": getattr(dedalus, "__version__", ""),
        },
        "git_commit": run_command(["git", "rev-parse", "HEAD"]),
        "git_status_short": run_command(["git", "status", "--short"]),
        "output": display_path(outdir),
        "coordinates": list(args.coordinates),
        "powers": [int(p) for p in args.powers],
        "nr_values": [int(nr) for nr in args.nr_values],
        "reference_nr": int(args.reference_nr),
        "case_summaries": [
            {
                "coordinate": payload["coordinate"],
                "p": payload["p"],
                "fit_kappa_l2_rms": payload["l2_rms_fit"]["fit_kappa"],
                "fit_available": payload["l2_rms_fit"]["fit_available"],
                "minimum_l2_rms_error": payload["minimum_l2_rms_error"],
                "minimum_linf_abs_error": payload["minimum_linf_abs_error"],
                "convergence_json": display_path(
                    outdir / payload["coordinate"] / f"p{payload['p']}" / "convergence.json"
                ),
            }
            for payload in case_payloads
        ],
    }
    write_json(outdir / "metadata.json", metadata)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run coefficient-space self-convergence tests for p=0,3,5."
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--coordinate", dest="coordinates", action="append", choices=COORDINATES)
    parser.add_argument("--power", dest="powers", action="append", type=int, choices=POWERS)
    parser.add_argument("--nr-values", type=int, nargs="+", default=[16, 24, 32, 40, 48, 56, 64, 80, 96])
    parser.add_argument("--reference-nr", type=int, default=128)
    parser.add_argument("--nphi", type=int, default=4)
    parser.add_argument("--ntheta", type=int, default=16)
    parser.add_argument("--ell", type=int, default=1)
    parser.add_argument("--m", type=int, default=0)
    parser.add_argument("--r0", type=float, default=0.0)
    parser.add_argument("--sigma", type=float, default=0.7)
    parser.add_argument("--amplitude", action="append", type=parse_amplitude, default=[])
    parser.add_argument("--t-end", type=float, default=2.0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--dealias-phi", type=float, default=1.0)
    parser.add_argument("--dealias-theta", type=float, default=1.0)
    parser.add_argument("--dealias-r", type=float, default=1.0)
    parser.add_argument("--solver-ncc-cutoff", type=float, default=1e-15)
    parser.add_argument("--solver-entry-cutoff", type=float, default=1e-15)
    parser.add_argument("--blowup-abs-threshold", type=float, default=1e6)
    parser.add_argument("--blowup-check-every", type=int, default=25)
    parser.add_argument("--fit-floor", type=float, default=1e-13)
    parser.add_argument("--fit-exponential", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if args.coordinates is None:
        args.coordinates = list(COORDINATES)
    if args.powers is None:
        args.powers = list(POWERS)
    args.nr_values = sorted(set(int(nr) for nr in args.nr_values))
    if args.reference_nr in args.nr_values:
        raise ValueError("--reference-nr should be larger than, and not included in, --nr-values")
    if args.reference_nr <= max(args.nr_values):
        raise ValueError("--reference-nr must be larger than all --nr-values")
    args.all_nr_values = args.nr_values + [int(args.reference_nr)]
    args.amplitude_map = dict(AMPLITUDE_DEFAULTS)
    for p, value in args.amplitude:
        args.amplitude_map[int(p)] = float(value)
    if abs(args.r0) > 0.0:
        print(
            "warning: nonzero --r0 in the lm profile is not regular at the "
            "Cartesian origin; use r0=0 for spectral convergence tests.",
            file=sys.stderr,
        )
    return args


def main() -> int:
    args = parse_args()
    outdir = Path(args.output).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    case_payloads = []
    for coordinate in args.coordinates:
        for p in args.powers:
            records = [run_one(args, coordinate, int(p), nr) for nr in args.all_nr_values]
            payload = reduce_case(args, coordinate, int(p), records)
            fit = payload["l2_rms_fit"]
            print(
                "[case-summary] {case}: kappa={kappa:.6g}, min_l2_rms={err:.3e}".format(
                    case=case_name(coordinate, int(p)),
                    kappa=fit["fit_kappa"] if fit["fit_available"] else np.nan,
                    err=payload["minimum_l2_rms_error"],
                ),
                flush=True,
            )
            case_payloads.append(payload)

    write_top_level(args, case_payloads)
    print(display_path(outdir / "metadata.json"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
