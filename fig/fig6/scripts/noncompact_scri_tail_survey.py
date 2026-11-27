from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIG_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RUN = FIG_DIR / "data/noncompact_scri_tail_survey_sigma0p75_nr64_A10_tau8p1_dt002"
DEFAULT_CASES = ("p3_l0", "p3_l1", "p3_l2", "p5_l0", "p5_l1", "p5_l2")


def parse_case(case: str) -> tuple[int, int]:
    p_text, ell_text = case.split("_")
    return int(p_text[1:]), int(ell_text[1:])


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def read_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def finite_log_ylim(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return 1e-16, 1.0
    lo = 10.0 ** np.floor(np.log10(float(np.min(values))))
    hi = 10.0 ** np.ceil(np.log10(float(np.max(values))))
    if lo == hi:
        lo /= 10.0
        hi *= 10.0
    return lo, hi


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
            "fit_min": float(fit_min),
            "fit_max": float(fit_max),
            "q_fit": np.nan,
            "intercept": np.nan,
            "samples": int(np.count_nonzero(mask)),
            "signal_min_abs": np.nan,
            "signal_max_abs": np.nan,
        }
    slope, intercept = np.polyfit(times[mask], np.log(np.abs(values[mask])), 1)
    return {
        "fit_min": float(fit_min),
        "fit_max": float(fit_max),
        "q_fit": -float(slope),
        "intercept": float(intercept),
        "samples": int(np.count_nonzero(mask)),
        "signal_min_abs": float(np.min(np.abs(values[mask]))),
        "signal_max_abs": float(np.max(np.abs(values[mask]))),
    }


def load_case(run_dir: Path, case: str, summary_window: tuple[float, float]) -> dict:
    p, ell = parse_case(case)
    case_dir = run_dir / case
    raw = load_npz(case_dir / "raw_ylm.npz")
    processed = load_npz(case_dir / "processed_rates.npz")
    summary = read_json(case_dir / "summary.json")
    config = read_json(case_dir / "config.json")
    radii = np.asarray(raw["radii"], dtype=float)
    scri_idx = int(np.argmin(np.abs(radii - 1.0)))
    times = np.asarray(raw["times"], dtype=float)
    rate = np.asarray(processed["q_Al"], dtype=float)[:, scri_idx, ell]
    signal = np.asarray(raw["Al"], dtype=float)[:, scri_idx, ell]
    t_min, t_max = summary_window
    tmask = (times >= t_min) & (times <= t_max)
    median_rate = float(np.nanmedian(rate[tmask])) if np.any(tmask) else np.nan
    window_fit = fit_exponential(times, signal, t_min, t_max)
    return {
        "case": case,
        "case_dir": case_dir,
        "p": p,
        "ell": ell,
        "times": times,
        "signal": signal,
        "rate": rate,
        "summary": summary,
        "config": config,
        "median_rate": median_rate,
        "window_fit": window_fit,
    }


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.2,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def write_summary(path: Path, payloads: list[dict]) -> None:
    rows = []
    for payload in payloads:
        cfg = payload["config"]
        fit = payload["window_fit"]
        rows.append(
            {
                "case": payload["case"],
                "case_dir": str(payload["case_dir"].relative_to(FIG_DIR)),
                "p": payload["p"],
                "ell": payload["ell"],
                "boundary_supported_reference": payload["ell"] + 1,
                "median_q_scri_summary_window": payload["median_rate"],
                "fit_min": fit["fit_min"],
                "fit_max": fit["fit_max"],
                "q_fit_scri": fit["q_fit"],
                "median_local_rate_scri": payload["median_rate"],
                "median_abs_target_scri": payload["summary"].get("median_abs_target_scri", ""),
                "amplitude": cfg["amplitude"],
                "r0": cfg["r0"],
                "sigma": cfg["sigma"],
                "Nr": cfg["Nr"],
                "Ntheta": cfg["Ntheta"],
                "Nphi": cfg["Nphi"],
                "dt": cfg["dt_sim"],
                "tau_end": cfg["t_end"],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_rates(path: Path, payloads: list[dict], t_min: float, t_max: float, summary_window: tuple[float, float]) -> None:
    ncols = min(3, len(payloads))
    nrows = int(np.ceil(len(payloads) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.1 * nrows), sharex=True, constrained_layout=True)
    axes_flat = list(np.ravel(np.atleast_1d(axes)))
    for ax, payload in zip(axes_flat, payloads):
        times = payload["times"]
        rate = payload["rate"]
        ell = payload["ell"]
        q_ref = ell + 1
        mask = (times >= t_min) & (times <= t_max)
        y_min = q_ref - 0.45
        y_max = q_ref + 0.45
        rate_plot = rate.copy()
        rate_plot[(rate_plot < y_min) | (rate_plot > y_max)] = np.nan
        ax.axvspan(*summary_window, color="0.92", zorder=-10)
        ax.plot(times[mask], rate_plot[mask], color="0.18", lw=1.35)
        ax.axhline(q_ref, color="0.1", ls="--", lw=0.9)
        ax.text(
            0.04,
            0.08,
            rf"median $q={payload['median_rate']:.3f}$",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.2,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "0.82", "alpha": 0.92},
        )
        ax.set_title(rf"$p={payload['p']},\ \ell={ell}$")
        ax.set_xlim(t_min, t_max)
        if t_min <= 2.0 and t_max >= 8.0:
            ax.set_xticks([2.0, 4.0, 6.0, 8.0])
        ax.set_ylim(y_min, y_max)
        ax.grid(True, color="0.88", lw=0.6)
    for ax in axes_flat[len(payloads):]:
        ax.set_axis_off()
    axes_arr = np.atleast_2d(axes)
    for ax in axes_arr[:, 0]:
        ax.set_ylabel(r"$q_{\rm loc}(I^+)$")
    for ax in axes_arr[-1, :]:
        ax.set_xlabel(r"$\tau$")
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))


def plot_signals(path: Path, payloads: list[dict], t_min: float, t_max: float, summary_window: tuple[float, float]) -> None:
    ncols = min(3, len(payloads))
    nrows = int(np.ceil(len(payloads) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.1 * nrows), sharex=True, constrained_layout=True)
    axes_flat = list(np.ravel(np.atleast_1d(axes)))
    for ax, payload in zip(axes_flat, payloads):
        times = payload["times"]
        signal = np.abs(payload["signal"])
        mask = (times >= t_min) & (times <= t_max)
        ax.axvspan(*summary_window, color="0.92", zorder=-10)
        ax.semilogy(times[mask], signal[mask], color="0.18", lw=1.35)
        ax.set_title(rf"$p={payload['p']},\ \ell={payload['ell']}$")
        ax.set_xlim(t_min, t_max)
        if t_min <= 2.0 and t_max >= 8.0:
            ax.set_xticks([2.0, 4.0, 6.0, 8.0])
        ax.set_ylim(*finite_log_ylim(signal[mask]))
        ax.grid(True, color="0.88", lw=0.6, which="both")
    for ax in axes_flat[len(payloads):]:
        ax.set_axis_off()
    axes_arr = np.atleast_2d(axes)
    for ax in axes_arr[:, 0]:
        ax.set_ylabel(r"$|A_\ell(\tau,I^+)|$")
    for ax in axes_arr[-1, :]:
        ax.set_xlabel(r"$\tau$")
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))


def parse_window(text: str) -> tuple[float, float]:
    a, b = text.replace(",", ":").split(":")
    return float(a), float(b)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the non-compact-at-scri homothetic tail survey.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--case", dest="cases", action="append", default=None)
    parser.add_argument(
        "--case-run",
        action="append",
        default=None,
        help="Override run directory for one case, e.g. p7_l0=runs/my_p7_run.",
    )
    parser.add_argument("--output-prefix", type=Path, default=None)
    parser.add_argument("--t-min", type=float, default=1.0)
    parser.add_argument("--t-max", type=float, default=8.0)
    parser.add_argument("--summary-window", type=parse_window, default=(5.0, 8.0))
    args = parser.parse_args()
    if args.cases is None:
        args.cases = list(DEFAULT_CASES)
    args.case_run_map = {}
    if args.case_run:
        for item in args.case_run:
            if "=" not in item:
                raise argparse.ArgumentTypeError("--case-run entries must have the form case=run_dir")
            case, raw_path = item.split("=", 1)
            parse_case(case)
            path = Path(raw_path)
            if not path.is_absolute():
                path = FIG_DIR / path
            args.case_run_map[case] = path
    if args.output_prefix is None:
        args.output_prefix = FIG_DIR / "plots/noncompact_scri_tail_survey_sigma0p75_nr64_A10_tau8p1_dt002"
    elif not args.output_prefix.is_absolute():
        args.output_prefix = FIG_DIR / args.output_prefix
    return args


def main() -> int:
    args = parse_args()
    setup_style()
    run_dir = args.run_dir.resolve()
    payloads = [
        load_case(args.case_run_map.get(case, run_dir).resolve(), case, args.summary_window)
        for case in args.cases
    ]
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    rate_path = prefix.with_name(prefix.name + "_rates.pdf")
    signal_path = prefix.with_name(prefix.name + "_signals.pdf")
    summary_path = prefix.with_name(prefix.name + "_summary.csv")
    plot_rates(rate_path, payloads, args.t_min, args.t_max, args.summary_window)
    plot_signals(signal_path, payloads, args.t_min, args.t_max, args.summary_window)
    write_summary(summary_path, payloads)
    print(rate_path)
    print(signal_path)
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
