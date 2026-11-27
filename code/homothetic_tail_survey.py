from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import dedalus
import dedalus.public as d3
import numpy as np

from simulation_helpers import SimulationConfig, local_exponential_rate, run_simulation


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "runs/homothetic_tail_survey_clean_p3p5_l0_l3"
DEFAULT_CASES = ("p3_l0", "p3_l1", "p3_l2", "p3_l3", "p5_l0", "p5_l1", "p5_l2", "p5_l3")
DEFAULT_CASE_AMPLITUDES = (
    "p3_l0=50",
    "p3_l1=50",
    "p3_l2=200",
    "p3_l3=200",
    "p5_l0=50",
    "p5_l1=200",
    "p5_l2=1200",
    "p5_l3=1200",
)
DEFAULT_FIT_WINDOWS = (
    (3.0, 4.5),
    (3.5, 5.0),
    (4.0, 5.5),
    (4.5, 6.0),
    (5.0, 6.5),
    (5.5, 7.0),
)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True, cls=NumpyEncoder)


def read_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def save_npz(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def display_path(path: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def run_command(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def normalized_json(payload: dict) -> dict:
    return json.loads(json.dumps(payload, sort_keys=True, cls=NumpyEncoder))


def parse_case(case: str) -> tuple[int, int]:
    fields = case.lower().split("_")
    if len(fields) != 2 or not fields[0].startswith("p") or not fields[1].startswith("l"):
        raise argparse.ArgumentTypeError("cases must have the form p3_l1, p3_l2, p5_l1, ...")
    p = int(fields[0][1:])
    ell = int(fields[1][1:])
    if p not in (3, 5, 7):
        raise argparse.ArgumentTypeError("p must be one of 3, 5, 7")
    if ell < 0:
        raise argparse.ArgumentTypeError("ell must be non-negative")
    return p, ell


def case_name(p: int, ell: int) -> str:
    return f"p{int(p)}_l{int(ell)}"


def build_radii(args: argparse.Namespace) -> np.ndarray:
    radii = np.linspace(args.rho_min, args.rho_max, args.num_radii)
    extra = np.asarray(args.extra_radii, dtype=float)
    radii = np.r_[radii, extra, 1.0]
    radii = radii[(radii >= 0.0) & (radii <= 1.0)]
    radii = np.unique(np.round(radii, 14))
    radii.sort()
    return radii


def expected_scri_rate(p: int | None, ell: int) -> float:
    if p is None:
        return float(ell + 1)
    # This is the Rinne p>3 null-infinity formula, and its natural cubic
    # continuation used here as a plotting/summary reference.
    return float(max(p - 2, ell + 1))


def amplitude_for(args: argparse.Namespace, p: int, ell: int) -> float:
    case = case_name(p, ell)
    if case in args.case_amplitude_map:
        return float(args.case_amplitude_map[case])
    if p == 3:
        return float(args.amplitude_p3)
    if p == 5:
        return float(args.amplitude_p5)
    return float(args.amplitude_default)


def nonlinear_sign_value(raw: str) -> float:
    aliases = {
        "focusing": 1.0,
        "focus": 1.0,
        "+1": 1.0,
        "1": 1.0,
        "defocusing": -1.0,
        "defocus": -1.0,
        "-1": -1.0,
    }
    try:
        return aliases[raw.strip().lower()]
    except KeyError as exc:
        raise argparse.ArgumentTypeError(
            "--nonlinear-sign must be focusing/+1 or defocusing/-1"
        ) from exc


def make_config(args: argparse.Namespace, p: int, ell: int, radii: np.ndarray) -> SimulationConfig:
    cfg = SimulationConfig(
        Nphi=args.nphi,
        Ntheta=args.ntheta,
        Nr=args.nr,
        init_type=args.init_type,
        amplitude=amplitude_for(args, p, ell),
        ell_init=ell,
        m_init=args.m,
        r0=args.r0,
        sigma=args.sigma,
        scri_taper_power=args.scri_taper_power,
        nonlinear_power=None if args.linear else p,
        nonlinear_sign=args.nonlinear_sign,
        t_end=args.t_end,
        dt_sim=args.dt,
        dealias=(args.dealias_phi, args.dealias_theta, args.dealias_r),
        diag_scale=args.diag_scale,
        diag_extract_radii=tuple(float(r) for r in radii),
        diag_extract_every=args.diag_every,
        diag_energy_every=args.energy_every,
        diag_lmax=args.diag_lmax,
        solver_ncc_cutoff=args.solver_ncc_cutoff,
        solver_entry_cutoff=args.solver_entry_cutoff,
        solver_max_ncc_terms=None,
        blowup_abs_threshold=args.blowup_abs_threshold,
        blowup_check_every=args.blowup_check_every,
    )
    cfg.validate()
    return cfg


def manifest_for(args: argparse.Namespace, p: int, ell: int, cfg: SimulationConfig, radii: np.ndarray) -> dict:
    return {
        "script": "code/homothetic_tail_survey.py",
        "coordinate_system": "homothetic",
        "case": case_name(p, ell),
        "p": int(p),
        "linear": bool(args.linear),
        "requested_nonlinear_power": int(p),
        "active_nonlinear_power": cfg.nonlinear_power,
        "ell_init": int(ell),
        "m_init": int(args.m),
        "expected_scri_rate_reference": expected_scri_rate(cfg.nonlinear_power, ell),
        "config": asdict(cfg),
        "radii": radii.tolist(),
        "processing": {
            "smooth_window": args.smooth_window,
            "eps": args.eps,
            "fit_windows": [list(w) for w in args.fit_windows],
        },
    }


def cache_is_compatible(path: Path, manifest: dict) -> bool:
    if not path.exists():
        return False
    return read_json(path) == normalized_json(manifest)


def finite_nanpercentile(values: np.ndarray, percentile: float) -> np.ndarray:
    out = np.full(values.shape[0], np.nan, dtype=float)
    for i, row in enumerate(values):
        row = row[np.isfinite(row)]
        if row.size:
            out[i] = float(np.percentile(row, percentile))
    return out


def safe_smooth_window(n: int, requested: int) -> int:
    if requested <= 1:
        return 0
    if n < 3:
        return 0
    window = min(int(requested), int(n))
    if window % 2 == 0:
        window -= 1
    return window if window >= 3 else 0


def extract_raw(sol: dict) -> dict:
    ylm = sol["diagnostics"]["ylm"]
    mode_array = np.asarray(ylm["mode_list"], dtype=int)
    return {
        "times": np.asarray(ylm["times"], dtype=float),
        "radii": np.asarray(ylm["radii"], dtype=float),
        "alm": np.asarray(ylm["alm"], dtype=float),
        "Al": np.asarray(ylm["Al"], dtype=float),
        "mode_ell": mode_array[:, 0],
        "mode_m": mode_array[:, 1],
        "ell_values": np.asarray(ylm["ell"], dtype=int),
        "m_values": np.asarray(ylm["m"], dtype=int),
    }


def compute_local_rates(raw: dict, *, smooth_window: int, eps: float) -> dict:
    times = np.asarray(raw["times"], dtype=float)
    Al = np.asarray(raw["Al"], dtype=float)
    alm = np.asarray(raw["alm"], dtype=float)
    q_Al = np.full_like(Al, np.nan, dtype=float)
    q_alm = np.full_like(alm, np.nan, dtype=float)
    window = safe_smooth_window(times.size, smooth_window)

    for ir in range(Al.shape[1]):
        for ell in range(Al.shape[2]):
            q_Al[:, ir, ell] = local_exponential_rate(
                times,
                Al[:, ir, ell],
                use_abs=True,
                eps=eps,
                smooth_window=window,
            )
        for imode in range(alm.shape[2]):
            q_alm[:, ir, imode] = local_exponential_rate(
                times,
                alm[:, ir, imode],
                use_abs=True,
                eps=eps,
                smooth_window=window,
            )

    return {
        "times": times,
        "radii": np.asarray(raw["radii"], dtype=float),
        "q_Al": q_Al,
        "q_alm": q_alm,
        "mode_ell": np.asarray(raw["mode_ell"], dtype=int),
        "mode_m": np.asarray(raw["mode_m"], dtype=int),
    }


def fit_exponential(times: np.ndarray, values: np.ndarray, fit_min: float, fit_max: float) -> dict:
    values = np.asarray(values, dtype=float)
    times = np.asarray(times, dtype=float)
    mask = (
        np.isfinite(times)
        & np.isfinite(values)
        & (times >= fit_min)
        & (times <= fit_max)
        & (np.abs(values) > 1e-300)
    )
    if np.count_nonzero(mask) < 3:
        return {
            "q_fit": np.nan,
            "intercept": np.nan,
            "samples": int(np.count_nonzero(mask)),
            "signal_min_abs": np.nan,
            "signal_max_abs": np.nan,
        }
    slope, intercept = np.polyfit(times[mask], np.log(np.abs(values[mask])), 1)
    return {
        "q_fit": -float(slope),
        "intercept": float(intercept),
        "samples": int(np.count_nonzero(mask)),
        "signal_min_abs": float(np.min(np.abs(values[mask]))),
        "signal_max_abs": float(np.max(np.abs(values[mask]))),
    }


def fit_rows(
    raw: dict,
    processed: dict,
    *,
    p: int,
    ell: int,
    linear: bool,
    fit_windows: list[tuple[float, float]],
) -> list[dict]:
    times = np.asarray(raw["times"], dtype=float)
    radii = np.asarray(raw["radii"], dtype=float)
    Al = np.asarray(raw["Al"], dtype=float)
    q_Al = np.asarray(processed["q_Al"], dtype=float)
    expected = expected_scri_rate(None if linear else p, ell)
    rows: list[dict] = []
    for fit_min, fit_max in fit_windows:
        tmask = (times >= fit_min) & (times <= fit_max)
        for ir, rho in enumerate(radii):
            fit = fit_exponential(times, Al[:, ir, ell], fit_min, fit_max)
            rows.append(
                {
                    "case": case_name(p, ell),
                    "p": int(p),
                    "linear": bool(linear),
                    "active_nonlinear_power": "" if linear else int(p),
                    "ell": int(ell),
                    "rho": float(rho),
                    "fit_min": float(fit_min),
                    "fit_max": float(fit_max),
                    "q_expected_reference": expected,
                    "q_error_reference": abs(fit["q_fit"] - expected)
                    if np.isfinite(fit["q_fit"])
                    else np.nan,
                    "median_local_rate": float(np.nanmedian(q_Al[tmask, ir, ell]))
                    if np.any(tmask)
                    else np.nan,
                    **fit,
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def radius_label(radius: float) -> str:
    return f"rho_{radius:.6f}".replace(".", "p")


def write_target_timeseries(case_dir: Path, raw: dict, processed: dict, *, ell: int) -> None:
    times = np.asarray(raw["times"], dtype=float)
    radii = np.asarray(raw["radii"], dtype=float)
    Al = np.asarray(raw["Al"], dtype=float)
    q_Al = np.asarray(processed["q_Al"], dtype=float)
    fields = ["tau"]
    rows = []
    for radius in radii:
        label = radius_label(float(radius))
        fields.append(f"Al_l{ell}_{label}")
        fields.append(f"q_l{ell}_{label}")
    for it, tau in enumerate(times):
        row = {"tau": float(tau)}
        for ir, radius in enumerate(radii):
            label = radius_label(float(radius))
            row[f"Al_l{ell}_{label}"] = float(Al[it, ir, ell])
            row[f"q_l{ell}_{label}"] = float(q_Al[it, ir, ell])
        rows.append(row)
    write_csv(case_dir / f"ell{ell}_radii_timeseries.csv", rows, fields)


def summarize_case(raw: dict, processed: dict, *, p: int, ell: int, args: argparse.Namespace) -> dict:
    times = np.asarray(raw["times"], dtype=float)
    radii = np.asarray(raw["radii"], dtype=float)
    Al = np.asarray(raw["Al"], dtype=float)
    q_Al = np.asarray(processed["q_Al"], dtype=float)
    scri_idx = int(np.argmin(np.abs(radii - 1.0)))
    summary_min, summary_max = args.summary_window
    tmask = (times >= summary_min) & (times <= summary_max)
    rho_mask = (radii >= args.summary_rho_min) & (radii <= args.summary_rho_max)
    q_slice = q_Al[tmask][:, rho_mask, ell]
    q_p10 = finite_nanpercentile(q_slice.reshape(q_slice.shape[0], -1), 10) if q_slice.size else np.array([])
    q_p90 = finite_nanpercentile(q_slice.reshape(q_slice.shape[0], -1), 90) if q_slice.size else np.array([])
    return {
        "case": case_name(p, ell),
        "p": int(p),
        "ell": int(ell),
        "m": int(args.m),
        "linear": bool(args.linear),
        "requested_nonlinear_power": int(p),
        "active_nonlinear_power": None if args.linear else int(p),
        "expected_scri_rate_reference": expected_scri_rate(None if args.linear else p, ell),
        "amplitude": amplitude_for(args, p, ell),
        "nonlinear_sign": float(args.nonlinear_sign),
        "nonlinear_sign_label": "focusing" if float(args.nonlinear_sign) > 0 else "defocusing",
        "time_samples": int(times.size),
        "tau_start": float(times[0]),
        "tau_end": float(times[-1]),
        "radii_count": int(radii.size),
        "rho_min": float(np.min(radii)),
        "rho_max": float(np.max(radii)),
        "summary_window": [float(summary_min), float(summary_max)],
        "summary_rho_window": [float(args.summary_rho_min), float(args.summary_rho_max)],
        "median_q_target_all_summary_radii": float(np.nanmedian(q_slice)) if q_slice.size else np.nan,
        "median_q_target_scri": float(np.nanmedian(q_Al[tmask, scri_idx, ell])) if np.any(tmask) else np.nan,
        "median_abs_target_scri": float(np.nanmedian(np.abs(Al[tmask, scri_idx, ell]))) if np.any(tmask) else np.nan,
        "median_spread_p90_p10_summary_radii": float(np.nanmedian(q_p90 - q_p10)) if q_p10.size else np.nan,
    }


def run_case(args: argparse.Namespace, p: int, ell: int, radii: np.ndarray) -> dict:
    outdir = Path(args.output).resolve()
    case = case_name(p, ell)
    case_dir = outdir / case
    case_dir.mkdir(parents=True, exist_ok=True)

    cfg = make_config(args, p, ell, radii)
    manifest = manifest_for(args, p, ell, cfg, radii)
    manifest_path = case_dir / "manifest.json"
    raw_path = case_dir / "raw_ylm.npz"
    processed_path = case_dir / "processed_rates.npz"
    summary_path = case_dir / "summary.json"
    fit_path = case_dir / "fit_summary.csv"

    if args.use_cache and raw_path.exists() and processed_path.exists() and cache_is_compatible(manifest_path, manifest):
        print(f"[cache] {case}", flush=True)
        raw = load_npz(raw_path)
        processed = load_npz(processed_path)
    else:
        print(
            f"[run] {case}: Nr={cfg.Nr}, Ntheta={cfg.Ntheta}, Nphi={cfg.Nphi}, "
            f"dt={cfg.dt_sim}, tau_end={cfg.t_end}, amplitude={cfg.amplitude}, "
            f"linear={args.linear}",
            flush=True,
        )
        if args.linear:
            print(
                f"[linear] {case}: nonlinear source disabled; requested p={p} is used only as a case label.",
                flush=True,
            )
        write_json(manifest_path, manifest)
        write_json(case_dir / "config.json", asdict(cfg))
        try:
            sol = run_simulation(cfg, coordinate_system="homothetic", diagnostics=True)
            raw = extract_raw(sol)
            save_npz(raw_path, raw)
            processed = compute_local_rates(raw, smooth_window=args.smooth_window, eps=args.eps)
            save_npz(processed_path, processed)
        except Exception as exc:
            summary = {
                "case": case,
                "p": int(p),
                "ell": int(ell),
                "m": int(args.m),
                "status": "failed",
                "exception_type": type(exc).__name__,
                "exception": str(exc),
                "traceback": traceback.format_exc(),
                "case_dir": display_path(case_dir),
            }
            write_json(summary_path, summary)
            print(f"[failed] {case}: {type(exc).__name__}: {exc}", flush=True)
            return summary

    rows = fit_rows(raw, processed, p=p, ell=ell, linear=args.linear, fit_windows=args.fit_windows)
    write_csv(fit_path, rows)
    write_target_timeseries(case_dir, raw, processed, ell=ell)
    summary = summarize_case(raw, processed, p=p, ell=ell, args=args)
    summary.update(
        {
            "status": "stable",
            "case_dir": display_path(case_dir),
            "raw_path": display_path(raw_path),
            "processed_path": display_path(processed_path),
            "fit_summary_path": display_path(fit_path),
            "target_timeseries_path": display_path(case_dir / f"ell{ell}_radii_timeseries.csv"),
        }
    )
    write_json(summary_path, summary)
    print(
        "[summary] {case}: q_scri={q:.6g}, |Al_scri|={amp:.6g}, spread={spread:.6g}".format(
            case=case,
            q=summary["median_q_target_scri"],
            amp=summary["median_abs_target_scri"],
            spread=summary["median_spread_p90_p10_summary_radii"],
        ),
        flush=True,
    )
    return summary


def write_top_level_metadata(args: argparse.Namespace, summaries: list[dict]) -> None:
    outdir = Path(args.output).resolve()
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "code/homothetic_tail_survey.py",
        "command": sys.argv,
        "coordinate_system": "homothetic",
        "purpose": "tail decay rate survey for l=0,1,2,3 data in p=3 and p=5",
        "python": sys.version,
        "packages": {
            "numpy": np.__version__,
            "dedalus": getattr(dedalus, "__version__", ""),
            "dedalus_public": d3.__name__,
        },
        "git_commit": run_command(["git", "rev-parse", "HEAD"]),
        "git_status_short": run_command(["git", "status", "--short"]),
        "output": display_path(outdir),
        "summaries": summaries,
    }
    write_json(outdir / "metadata.json", metadata)
    readme = """Homothetic tail survey for higher powers and higher modes.

Generated by:
  conda run -n dedalus3 python code/homothetic_tail_survey.py

Each case directory contains:
  config.json                 Dedalus simulation configuration
  manifest.json               cache key and post-processing settings
  raw_ylm.npz                 raw Y_lm diagnostics at all extracted radii
  processed_rates.npz         local exponential rates for Al and individual alm
  fit_summary.csv             exponential fits by radius and fit window
  ell*_radii_timeseries.csv   target-ell amplitude and local rate by radius
  summary.json                compact late-window summary

The raw diagnostics store all extracted modes up to diag_lmax, so plots can
compare the target mode, generated modes, scri, and interior radii without
rerunning the simulations.
"""
    (outdir / "README.txt").write_text(readme)


def parse_window(text: str) -> tuple[float, float]:
    fields = text.replace(",", ":").split(":")
    if len(fields) != 2:
        raise argparse.ArgumentTypeError("windows must have the form min:max")
    a, b = float(fields[0]), float(fields[1])
    if not a < b:
        raise argparse.ArgumentTypeError("window minimum must be smaller than maximum")
    return a, b


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run homothetic tail survey cases for higher powers and modes.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--case", dest="cases", action="append", default=None, help="Case name such as p3_l1. May be repeated.")
    parser.add_argument("--nr", type=int, default=320)
    parser.add_argument("--ntheta", type=int, default=16)
    parser.add_argument("--nphi", type=int, default=8)
    parser.add_argument("--m", type=int, default=0)
    parser.add_argument(
        "--init-type",
        choices=("lm", "lm-scri-taper", "lm-compact-bump"),
        default="lm",
        help="Initial data family for spherical-harmonic runs.",
    )
    parser.add_argument("--scri-taper-power", type=int, default=4)
    parser.add_argument("--amplitude-p3", type=float, default=50.0)
    parser.add_argument("--amplitude-p5", type=float, default=1200.0)
    parser.add_argument("--amplitude-default", type=float, default=1.0)
    parser.add_argument(
        "--nonlinear-sign",
        type=nonlinear_sign_value,
        default=1.0,
        help="Nonlinear sign: focusing/+1 for Box(phi)+phi^p=0, defocusing/-1 for Box(phi)-phi^p=0.",
    )
    parser.add_argument(
        "--linear",
        action="store_true",
        help="Disable the semilinear source term and evolve the exact linear wave equation.",
    )
    parser.add_argument(
        "--case-amplitude",
        action="append",
        default=list(DEFAULT_CASE_AMPLITUDES),
        help="Override one case amplitude, e.g. p5_l2=1200. May be repeated.",
    )
    parser.add_argument("--r0", type=float, default=0.30)
    parser.add_argument("--sigma", type=float, default=0.105)
    parser.add_argument("--t-end", type=float, default=7.0)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--diag-every", type=int, default=10)
    parser.add_argument("--energy-every", type=int, default=100)
    parser.add_argument("--diag-lmax", type=int, default=12)
    parser.add_argument("--diag-scale", type=float, default=1.0)
    parser.add_argument("--rho-min", type=float, default=0.25)
    parser.add_argument("--rho-max", type=float, default=1.0)
    parser.add_argument("--num-radii", type=int, default=49)
    parser.add_argument("--extra-radii", type=float, nargs="*", default=[0.35, 0.5, 0.75, 0.9, 0.97, 1.0])
    parser.add_argument("--dealias-phi", type=float, default=1.0)
    parser.add_argument("--dealias-theta", type=float, default=1.0)
    parser.add_argument("--dealias-r", type=float, default=1.0)
    parser.add_argument("--solver-ncc-cutoff", type=float, default=1e-12)
    parser.add_argument("--solver-entry-cutoff", type=float, default=1e-14)
    parser.add_argument("--blowup-abs-threshold", type=float, default=1e6)
    parser.add_argument("--blowup-check-every", type=int, default=25)
    parser.add_argument("--smooth-window", type=int, default=17)
    parser.add_argument("--eps", type=float, default=1e-300)
    parser.add_argument("--fit-window", dest="fit_windows", type=parse_window, action="append", default=None)
    parser.add_argument("--summary-window", type=parse_window, default=(4.5, 7.0))
    parser.add_argument("--summary-rho-min", type=float, default=0.75)
    parser.add_argument("--summary-rho-max", type=float, default=1.0)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.cases is None:
        args.cases = list(DEFAULT_CASES)
    parsed_cases = []
    for raw_case in args.cases:
        p, ell = parse_case(raw_case)
        parsed_cases.append((p, ell))
    args.parsed_cases = parsed_cases
    args.case_amplitude_map = {}
    if args.case_amplitude:
        for item in args.case_amplitude:
            if "=" not in item:
                raise argparse.ArgumentTypeError("--case-amplitude entries must have the form case=value")
            raw_case, raw_value = item.split("=", 1)
            p, ell = parse_case(raw_case)
            args.case_amplitude_map[case_name(p, ell)] = float(raw_value)
    if args.fit_windows is None:
        args.fit_windows = list(DEFAULT_FIT_WINDOWS)
    return args


def main() -> int:
    args = parse_args()
    outdir = Path(args.output).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    radii = build_radii(args)
    summaries = []
    for p, ell in args.parsed_cases:
        summaries.append(run_case(args, p, ell, radii))
    write_top_level_metadata(args, summaries)
    print(outdir / "metadata.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
