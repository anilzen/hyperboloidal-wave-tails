from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "fig/fig5/data/decay_rate_homogeneity_lm00_p3_equal_dt"
DEFAULT_OUTPUT = ROOT / "runs/tail_efficiency_benchmark"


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


def read_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, cls=NumpyEncoder, sort_keys=True)


def display_path(path: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_case(input_dir: Path, case: str) -> dict:
    case_dir = input_dir / case
    raw_path = case_dir / "raw_ylm_l0.npz"
    config_path = case_dir / "config.json"
    summary_path = case_dir / "summary.json"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"missing {raw_path}; generate it with "
            "conda run -n dedalus3 python code/decay_rate_homogeneity.py"
        )
    with np.load(raw_path) as raw:
        payload = {key: raw[key] for key in raw.files}
    return {
        "case": case,
        "case_dir": case_dir,
        "raw_path": raw_path,
        "config": read_json(config_path),
        "summary": read_json(summary_path),
        "raw": payload,
    }


def scri_signal(case: dict) -> tuple[np.ndarray, np.ndarray, float]:
    times = np.asarray(case["raw"]["times"], dtype=float)
    radii = np.asarray(case["raw"]["radii"], dtype=float)
    a00 = np.asarray(case["raw"]["a00"], dtype=float)
    idx = int(np.argmin(np.abs(radii - 1.0)))
    return times, a00[:, idx], float(radii[idx])


def fit_power_law(times: np.ndarray, signal: np.ndarray, fit_min: float, fit_max: float) -> dict:
    mask = (
        (times >= fit_min)
        & (times <= fit_max)
        & (times > 0)
        & np.isfinite(signal)
        & (np.abs(signal) > 1e-300)
    )
    if np.count_nonzero(mask) < 3:
        raise ValueError(f"too few samples in stationary fit window [{fit_min}, {fit_max}]")
    slope, intercept = np.polyfit(np.log(times[mask]), np.log(np.abs(signal[mask])), 1)
    q_fit = -float(slope)
    return {
        "q_fit": q_fit,
        "intercept": float(intercept),
        "samples": int(np.count_nonzero(mask)),
        "signal_min_abs": float(np.min(np.abs(signal[mask]))),
        "signal_max_abs": float(np.max(np.abs(signal[mask]))),
    }


def fit_exponential(times: np.ndarray, signal: np.ndarray, fit_min: float, fit_max: float) -> dict:
    mask = (
        (times >= fit_min)
        & (times <= fit_max)
        & np.isfinite(signal)
        & (np.abs(signal) > 1e-300)
    )
    if np.count_nonzero(mask) < 3:
        raise ValueError(f"too few samples in homothetic fit window [{fit_min}, {fit_max}]")
    slope, intercept = np.polyfit(times[mask], np.log(np.abs(signal[mask])), 1)
    q_fit = -float(slope)
    return {
        "q_fit": q_fit,
        "intercept": float(intercept),
        "samples": int(np.count_nonzero(mask)),
        "signal_min_abs": float(np.min(np.abs(signal[mask]))),
        "signal_max_abs": float(np.max(np.abs(signal[mask]))),
    }


def integer_steps(final_time: float, dt: float) -> int:
    return int(round(final_time / dt))


def benchmark_rows(args: argparse.Namespace, stationary: dict, homothetic: dict) -> list[dict]:
    expected_q = float(args.expected_q)
    stat_t, stat_signal, stat_rho = scri_signal(stationary)
    hom_t, hom_signal, hom_rho = scri_signal(homothetic)
    dt_stat = float(stationary["config"]["dt_sim"])
    dt_hom = float(homothetic["config"]["dt_sim"])
    rows: list[dict] = []

    for fit_min, fit_max in args.stationary_windows:
        fit = fit_power_law(stat_t, stat_signal, fit_min, fit_max)
        u_max = float(fit_max)
        rows.append(
            {
                "coordinate_system": "stationary_hyperboloidal",
                "fit_model": "power_law",
                "fit_min": fit_min,
                "fit_max": fit_max,
                "u_min": fit_min,
                "u_max": u_max,
                "tau_min": np.log(fit_min),
                "tau_max": np.log(fit_max),
                "rho": stat_rho,
                "dt": dt_stat,
                "steps_to_u_max": integer_steps(u_max, dt_stat),
                "same_u_stationary_steps": integer_steps(u_max, dt_stat),
                "q_expected": expected_q,
                "q_error": abs(fit["q_fit"] - expected_q),
                **fit,
            }
        )

    for fit_min, fit_max in args.homothetic_windows:
        fit = fit_exponential(hom_t, hom_signal, fit_min, fit_max)
        u_min = float(np.exp(fit_min))
        u_max = float(np.exp(fit_max))
        rows.append(
            {
                "coordinate_system": "homothetic",
                "fit_model": "exponential",
                "fit_min": fit_min,
                "fit_max": fit_max,
                "u_min": u_min,
                "u_max": u_max,
                "tau_min": fit_min,
                "tau_max": fit_max,
                "rho": hom_rho,
                "dt": dt_hom,
                "steps_to_u_max": integer_steps(fit_max, dt_hom),
                "same_u_stationary_steps": integer_steps(u_max, dt_stat),
                "q_expected": expected_q,
                "q_error": abs(fit["q_fit"] - expected_q),
                **fit,
            }
        )

    for row in rows:
        row["stationary_to_actual_step_ratio"] = (
            row["same_u_stationary_steps"] / row["steps_to_u_max"]
            if row["steps_to_u_max"]
            else np.nan
        )
    return rows


def cost_scaling_rows(stationary: dict, homothetic: dict, *, u_min: float, u_max: float, samples: int) -> list[dict]:
    dt_stat = float(stationary["config"]["dt_sim"])
    dt_hom = float(homothetic["config"]["dt_sim"])
    u_values = np.geomspace(u_min, u_max, samples)
    rows = []
    for u in u_values:
        tau = float(np.log(u))
        steps_stat = u / dt_stat
        steps_hom = tau / dt_hom
        rows.append(
            {
                "u": float(u),
                "tau": tau,
                "stationary_steps": float(steps_stat),
                "homothetic_steps": float(steps_hom),
                "stationary_to_homothetic_step_ratio": float(steps_stat / steps_hom),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_window(text: str) -> tuple[float, float]:
    fields = text.replace(",", ":").split(":")
    if len(fields) != 2:
        raise argparse.ArgumentTypeError("windows must have the form min:max")
    a, b = float(fields[0]), float(fields[1])
    if not a < b:
        raise argparse.ArgumentTypeError("window minimum must be smaller than maximum")
    return a, b


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-process cached stationary and homothetic runs into a cost-versus-tail-accuracy benchmark."
    )
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--expected-q", type=float, default=1.0)
    parser.add_argument(
        "--stationary-window",
        dest="stationary_windows",
        type=parse_window,
        action="append",
        default=None,
        help="Stationary fit window in Killing time u, min:max. May be repeated.",
    )
    parser.add_argument(
        "--homothetic-window",
        dest="homothetic_windows",
        type=parse_window,
        action="append",
        default=None,
        help="Homothetic fit window in tau, min:max. May be repeated.",
    )
    parser.add_argument("--cost-u-min", type=float, default=10.0)
    parser.add_argument("--cost-u-max", type=float, default=float(np.exp(7.0)))
    parser.add_argument("--cost-samples", type=int, default=160)
    args = parser.parse_args()
    if args.stationary_windows is None:
        args.stationary_windows = [(10.0, 20.0), (20.0, 40.0), (40.0, 60.0), (60.0, 80.0)]
    if args.homothetic_windows is None:
        args.homothetic_windows = [(2.0, 3.0), (3.0, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 7.0)]
    return args


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stationary = load_case(input_dir, "hyperboloid")
    homothetic = load_case(input_dir, "homothetic")

    accuracy_rows = benchmark_rows(args, stationary, homothetic)
    scaling_rows = cost_scaling_rows(
        stationary,
        homothetic,
        u_min=args.cost_u_min,
        u_max=args.cost_u_max,
        samples=args.cost_samples,
    )

    accuracy_fields = [
        "coordinate_system",
        "fit_model",
        "rho",
        "fit_min",
        "fit_max",
        "u_min",
        "u_max",
        "tau_min",
        "tau_max",
        "dt",
        "steps_to_u_max",
        "same_u_stationary_steps",
        "stationary_to_actual_step_ratio",
        "q_expected",
        "q_fit",
        "q_error",
        "samples",
        "signal_min_abs",
        "signal_max_abs",
        "intercept",
    ]
    scaling_fields = [
        "u",
        "tau",
        "stationary_steps",
        "homothetic_steps",
        "stationary_to_homothetic_step_ratio",
    ]
    write_csv(output_dir / "accuracy_vs_cost.csv", accuracy_rows, accuracy_fields)
    write_csv(output_dir / "cost_scaling.csv", scaling_rows, scaling_fields)

    best_stationary = min(
        (row for row in accuracy_rows if row["coordinate_system"] == "stationary_hyperboloidal"),
        key=lambda row: row["q_error"],
    )
    best_homothetic = min(
        (row for row in accuracy_rows if row["coordinate_system"] == "homothetic"),
        key=lambda row: row["q_error"],
    )
    endpoint_u = float(np.exp(float(homothetic["config"]["t_end"])))
    endpoint_steps_hom = integer_steps(float(homothetic["config"]["t_end"]), float(homothetic["config"]["dt_sim"]))
    endpoint_steps_stat = integer_steps(endpoint_u, float(stationary["config"]["dt_sim"]))
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "code/tail_efficiency_benchmark.py",
        "command": sys.argv,
        "reproduce": [
            "conda run -n dedalus3 python code/decay_rate_homogeneity.py",
            "conda run -n dedalus3 python code/tail_efficiency_benchmark.py",
            "conda run -n dedalus3 python fig/tail_efficiency_benchmark.py",
        ],
        "git_commit": run_command(["git", "rev-parse", "HEAD"]),
        "git_status_short": run_command(["git", "status", "--short"]),
        "input_dir": display_path(input_dir),
        "output_dir": display_path(output_dir),
        "accuracy_csv": display_path(output_dir / "accuracy_vs_cost.csv"),
        "cost_scaling_csv": display_path(output_dir / "cost_scaling.csv"),
        "stationary_config": stationary["config"],
        "homothetic_config": homothetic["config"],
        "best_stationary_accuracy_row": best_stationary,
        "best_homothetic_accuracy_row": best_homothetic,
        "same_physical_time_cost_comparison_at_homothetic_endpoint": {
            "u": endpoint_u,
            "homothetic_steps": endpoint_steps_hom,
            "stationary_steps_at_same_dt": endpoint_steps_stat,
            "stationary_to_homothetic_step_ratio": endpoint_steps_stat / endpoint_steps_hom,
        },
    }
    write_json(output_dir / "summary.json", summary)

    readme = """Tail-efficiency benchmark for stationary and homothetic computations.

Generated by:
  conda run -n dedalus3 python code/tail_efficiency_benchmark.py

Input data:
  runs/decay_rate_homogeneity_lm00_p3/{hyperboloid,homothetic}

Output files:
  accuracy_vs_cost.csv  Fit windows, time-step counts, and |q_fit - 1| at scri
  cost_scaling.csv      Step-count scaling to reach a physical retarded time u
  summary.json          Configuration, git state, and headline comparisons

Plot with:
  conda run -n dedalus3 python fig/tail_efficiency_benchmark.py
"""
    (output_dir / "README.txt").write_text(readme)

    print(f"wrote {display_path(output_dir / 'accuracy_vs_cost.csv')}")
    print(f"wrote {display_path(output_dir / 'cost_scaling.csv')}")
    print(f"wrote {display_path(output_dir / 'summary.json')}")
    print(
        "best stationary: window [{:.1f}, {:.1f}], q={:.6f}, error={:.3g}, steps={}".format(
            best_stationary["fit_min"],
            best_stationary["fit_max"],
            best_stationary["q_fit"],
            best_stationary["q_error"],
            best_stationary["steps_to_u_max"],
        )
    )
    print(
        "best homothetic: window [{:.1f}, {:.1f}], q={:.6f}, error={:.3g}, steps={}".format(
            best_homothetic["fit_min"],
            best_homothetic["fit_max"],
            best_homothetic["q_fit"],
            best_homothetic["q_error"],
            best_homothetic["steps_to_u_max"],
        )
    )
    print(
        "same U=e^7 cost ratio: {:.1f} stationary steps per homothetic step count".format(
            endpoint_steps_stat / endpoint_steps_hom
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
