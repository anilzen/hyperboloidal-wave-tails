from __future__ import annotations

import argparse
import csv
import json
import pickle
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulation_helpers import SimulationConfig, local_exponential_rate, run_simulation


ROOT = Path(__file__).resolve().parents[1]


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


def lambda_label(lam: float) -> str:
    return f"lambda_{float(lam):.10f}".replace("-", "m").replace(".", "p")


def mode_index(mode_list, ell: int, m: int) -> int:
    target = (int(ell), int(m))
    for k, mode in enumerate(mode_list):
        if tuple(mode) == target:
            return k
    raise ValueError(f"mode {(ell, m)} not found")


def make_config(args, lam: float) -> SimulationConfig:
    cfg = SimulationConfig(
        Nphi=args.nphi,
        Ntheta=args.ntheta,
        Nr=args.nr,
        init_type="axisym-counter-example",
        amplitude=args.amplitude,
        r0=args.r0,
        sigma=args.sigma,
        tuning_lambda=float(lam),
        nonlinear_power=3,
        t_end=args.t_end,
        dt_sim=args.dt,
        dealias=(1, 1, 1),
        diag_extract_radii=(args.fit_radius,),
        diag_extract_every=args.diag_every,
        diag_energy_every=args.diag_every,
        diag_lmax=2,
        solver_ncc_cutoff=1e-18,
        solver_entry_cutoff=1e-18,
        solver_max_ncc_terms=None,
    )
    cfg.validate()
    return cfg


def extract_a00_table(sol: dict) -> dict[str, np.ndarray]:
    ylm = sol["diagnostics"]["ylm"]
    times = np.asarray(ylm["times"], dtype=float)
    alm = np.asarray(ylm["alm"], dtype=float)
    k00 = mode_index(ylm["mode_list"], 0, 0)
    return {"tau": times, "a00": alm[:, 0, k00]}


def write_csv(path: Path, table: dict[str, np.ndarray]) -> None:
    keys = list(table)
    n = len(table[keys[0]])
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for i in range(n):
            writer.writerow([table[key][i] for key in keys])


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    return {key: np.asarray([float(row[key]) for row in rows], dtype=float) for key in rows[0]}


def run_case(args, lam: float) -> dict:
    outdir = Path(args.output)
    case_dir = outdir / lambda_label(lam)
    case_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_config(args, lam)
    config_path = case_dir / "config.json"
    solution_path = case_dir / "solution.pkl"
    table_path = case_dir / "a00_timeseries.csv"

    with open(config_path, "w") as f:
        json.dump(asdict(cfg), f, indent=2, cls=NumpyEncoder)

    if args.use_cache and solution_path.exists() and table_path.exists():
        print(f"[cache] lambda={lam:.12f}", flush=True)
        table = read_csv(table_path)
    else:
        print(f"[run] lambda={lam:.12f}", flush=True)
        sol = run_simulation(cfg, coordinate_system="homothetic", diagnostics=True)
        with open(solution_path, "wb") as f:
            pickle.dump(sol, f, protocol=pickle.HIGHEST_PROTOCOL)
        table = extract_a00_table(sol)
        write_csv(table_path, table)

    return {"lambda": float(lam), "case_dir": case_dir, "table": table}


def mask_window(t: np.ndarray, t_min: float, t_max: float) -> np.ndarray:
    return np.isfinite(t) & (t >= t_min) & (t <= t_max)


def measure(case: dict, args) -> dict:
    t = np.asarray(case["table"]["tau"], dtype=float)
    y = np.asarray(case["table"]["a00"], dtype=float)
    m = mask_window(t, args.fit_min, args.fit_max) & np.isfinite(y)
    comp = np.exp(t) * y
    A1_mean = float(np.mean(comp[m]))
    A1_endpoint = float(comp[m][-1])
    # Estimate the asymptotic q=1 coefficient by fitting
    # e^tau a00 = A1 + B exp(-tau) over the late-time window.
    if np.count_nonzero(m) >= 3:
        slope, A1_fit = np.polyfit(np.exp(-t[m]), comp[m], 1)
        A1_fit = float(A1_fit)
    else:
        A1_fit = float("nan")
    if args.metric == "mean":
        A1 = A1_mean
    elif args.metric == "endpoint":
        A1 = A1_endpoint
    elif args.metric == "fit-intercept":
        A1 = A1_fit
    else:
        raise ValueError(f"unknown metric {args.metric!r}")
    qeff = local_exponential_rate(t, y, use_abs=True, eps=1e-300, smooth_window=7)
    qeff_mean = float(np.nanmean(qeff[m]))
    if np.count_nonzero(m & (np.abs(y) > 1e-300)) >= 3:
        slope, _ = np.polyfit(t[m], np.log(np.abs(y[m])), 1)
        q_fit = float(-slope)
    else:
        q_fit = float("nan")
    return {
        "lambda": case["lambda"],
        "A1": A1,
        "A1_mean": A1_mean,
        "A1_endpoint": A1_endpoint,
        "A1_fit_intercept": A1_fit,
        "q_eff_mean": qeff_mean,
        "q_fit": q_fit,
        "abs_mean": float(np.mean(np.abs(y[m]))),
        "times": t,
        "a00": y,
        "compensated": comp,
        "q_eff": qeff,
    }


def evaluate(args, cache: dict[float, dict], lam: float) -> dict:
    key = round(float(lam), 12)
    if key not in cache:
        cache[key] = run_case(args, float(lam))
    out = measure(cache[key], args)
    print(
        f"[A1:{args.metric}] lambda={out['lambda']:.12f} A1={out['A1']:+.6e} "
        f"q_fit={out['q_fit']:.6e} abs_mean={out['abs_mean']:.6e}",
        flush=True,
    )
    return out


def find_bracket(args, cache: dict[float, dict]) -> tuple[float, float]:
    if args.bracket_left is not None or args.bracket_right is not None:
        if args.bracket_left is None or args.bracket_right is None:
            raise ValueError("provide both --bracket-left and --bracket-right")
        left = float(args.bracket_left)
        right = float(args.bracket_right)
        m_left = evaluate(args, cache, left)
        m_right = evaluate(args, cache, right)
        if m_left["A1"] * m_right["A1"] > 0:
            raise RuntimeError("provided bracket does not straddle zero")
        return left, right

    vals = []
    for lam in np.linspace(args.scan_min, args.scan_max, args.scan_count):
        vals.append(evaluate(args, cache, float(lam)))
    for a, b in zip(vals[:-1], vals[1:]):
        if a["A1"] * b["A1"] <= 0:
            return a["lambda"], b["lambda"]
    raise RuntimeError("no A1 sign change found; widen scan range")


def bisect(args, cache: dict[float, dict], left: float, right: float) -> dict:
    m_left = evaluate(args, cache, left)
    m_right = evaluate(args, cache, right)
    if m_left["A1"] * m_right["A1"] > 0:
        raise RuntimeError("bracket does not straddle zero")
    best = min((m_left, m_right), key=lambda m: abs(m["A1"]))
    for i in range(args.max_iter):
        mid = 0.5 * (left + right)
        m_mid = evaluate(args, cache, mid)
        print(
            f"[bisect {i + 1:02d}] left={left:.12f} right={right:.12f} "
            f"mid={mid:.12f} A1_mid={m_mid['A1']:+.6e}",
            flush=True,
        )
        if abs(m_mid["A1"]) < abs(best["A1"]):
            best = m_mid
        if m_left["A1"] * m_mid["A1"] <= 0:
            right = mid
            m_right = m_mid
        else:
            left = mid
            m_left = m_mid
    return best


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def save_evaluation_record(args, cache: dict[float, dict], best: dict) -> None:
    outdir = Path(args.output)
    path = outdir / "bisection_record.csv"
    fields = [
        "lambda",
        "selected",
        "A1_metric",
        "A1_mean",
        "A1_endpoint",
        "A1_fit_intercept",
        "q_eff_mean",
        "q_fit_log_abs",
        "abs_mean",
        "fit_min",
        "fit_max",
        "t_end",
        "dt",
        "Nr",
        "Ntheta",
        "Nphi",
        "case_dir",
    ]
    rows = []
    for key, case in sorted(cache.items()):
        m = measure(case, args)
        rows.append(
            {
                "lambda": f"{m['lambda']:.16g}",
                "selected": int(abs(m["lambda"] - best["lambda"]) < 1e-15),
                "A1_metric": f"{m['A1']:.16e}",
                "A1_mean": f"{m['A1_mean']:.16e}",
                "A1_endpoint": f"{m['A1_endpoint']:.16e}",
                "A1_fit_intercept": f"{m['A1_fit_intercept']:.16e}",
                "q_eff_mean": f"{m['q_eff_mean']:.16e}",
                "q_fit_log_abs": f"{m['q_fit']:.16e}",
                "abs_mean": f"{m['abs_mean']:.16e}",
                "fit_min": args.fit_min,
                "fit_max": args.fit_max,
                "t_end": args.t_end,
                "dt": args.dt,
                "Nr": args.nr,
                "Ntheta": args.ntheta,
                "Nphi": args.nphi,
                "case_dir": relative_path(Path(case["case_dir"])),
            }
        )
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[record] {relative_path(path)}", flush=True)


def save_outputs(args, measurements: dict[str, dict], best: dict) -> None:
    outdir = Path(args.output)
    plots = outdir / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for label, m in measurements.items():
        ax.plot(m["times"], m["compensated"], lw=2, label=label)
    ax.axhline(0, color="k", lw=0.8)
    ax.axvspan(args.fit_min, args.fit_max, color="0.85", alpha=0.5)
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$e^\tau a_{00}$")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(plots / "compensated_a00_q1.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for label, m in measurements.items():
        ax.semilogy(m["times"], np.abs(m["a00"]), lw=2, label=label)
    ax.axvspan(args.fit_min, args.fit_max, color="0.85", alpha=0.5)
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$|a_{00}|$")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(plots / "abs_a00_semilog.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for label, m in measurements.items():
        ax.plot(m["times"], m["q_eff"], lw=2, label=label)
    ax.axhline(1, color="k", lw=1, ls="--", label="q=1")
    ax.axvspan(args.fit_min, args.fit_max, color="0.85", alpha=0.5)
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$q_{eff}$")
    ax.set_ylim(0, 5)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(plots / "local_q_eff.png", dpi=180)
    plt.close(fig)

    generic = measurements.get("generic_lambda_0")
    if generic is not None:
        suppression = abs(best["A1"]) / max(abs(generic["A1"]), 1e-300)
    lines = [
        "Axisymmetric p=3 monopole non-generic tuning",
        "",
        f"amplitude = {args.amplitude}",
        f"resolution = Nr={args.nr}, Ntheta={args.ntheta}, Nphi={args.nphi}",
        f"tau range = [0, {args.t_end}], dt = {args.dt}",
        f"fit window = [{args.fit_min}, {args.fit_max}]",
        f"fit radius = {args.fit_radius}",
        f"bisection metric = {args.metric}",
        "evaluation record = bisection_record.csv",
        "",
    ]
    for label, m in measurements.items():
        lines += [
            f"{label}:",
            f"  lambda = {m['lambda']:.16g}",
            f"  A1 = {m['A1']:+.16e}",
            f"  A1_mean = {m['A1_mean']:+.16e}",
            f"  A1_endpoint = {m['A1_endpoint']:+.16e}",
            f"  A1_fit_intercept = {m['A1_fit_intercept']:+.16e}",
            f"  q_eff_mean = {m['q_eff_mean']:.16e}",
            f"  q_fit_log_abs = {m['q_fit']:.16e}",
            f"  abs_mean = {m['abs_mean']:.16e}",
            "",
    ]
    lines += [f"selected_lambda = {best['lambda']:.16g}"]
    if generic is not None:
        lines += [
            f"suppression |A1(selected)|/|A1(lambda=0)| = {suppression:.16e}",
        ]
    path = outdir / "summary.txt"
    path.write_text("\n".join(lines) + "\n")
    print("\n" + path.read_text(), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Axisymmetric p=3 monopole tuning.")
    parser.add_argument("--output", default=str(ROOT / "runs/axisym_p3_bisect_hi_n128_fit5_6"))
    parser.add_argument("--amplitude", type=float, default=50.0)
    parser.add_argument("--r0", type=float, default=0.3)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--t-end", type=float, default=6.5)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--nr", type=int, default=128)
    parser.add_argument("--ntheta", type=int, default=10)
    parser.add_argument("--nphi", type=int, default=16)
    parser.add_argument("--diag-every", type=int, default=4)
    parser.add_argument("--fit-radius", type=float, default=1.0)
    parser.add_argument("--fit-min", type=float, default=5.0)
    parser.add_argument("--fit-max", type=float, default=6.0)
    parser.add_argument("--scan-min", type=float, default=0.0005580357)
    parser.add_argument("--scan-max", type=float, default=0.0008370536)
    parser.add_argument("--scan-count", type=int, default=2)
    parser.add_argument("--bracket-left", type=float)
    parser.add_argument("--bracket-right", type=float)
    parser.add_argument(
        "--metric",
        choices=("fit-intercept", "mean", "endpoint"),
        default="fit-intercept",
    )
    parser.add_argument("--max-iter", type=int, default=6)
    parser.add_argument("--single-lambda", type=float)
    parser.add_argument("--skip-generic", dest="skip_generic", action="store_true", default=True)
    parser.add_argument("--include-generic", dest="skip_generic", action="store_false")
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    cache: dict[float, dict] = {}
    if args.single_lambda is not None:
        fixed = evaluate(args, cache, args.single_lambda)
        measurements = {"fixed_lambda": fixed}
        save_outputs(args, measurements, fixed)
        save_evaluation_record(args, cache, fixed)
        return 0

    generic = None if args.skip_generic else evaluate(args, cache, 0.0)
    left, right = find_bracket(args, cache)
    print(f"[bracket] {left:.12f}, {right:.12f}", flush=True)
    best = bisect(args, cache, left, right)
    print(f"[best] lambda={best['lambda']:.12f} A1={best['A1']:+.6e}", flush=True)
    measurements = {"lambda_star": best}
    if generic is not None:
        measurements = {"generic_lambda_0": generic, **measurements}
    save_outputs(args, measurements, best)
    save_evaluation_record(args, cache, best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
