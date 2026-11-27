from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "runs/decay_rate_homogeneity_lm00_p3"
DEFAULT_STATIONARY_CASE = (
    ROOT / "runs/decay_rate_homogeneity_sigma0p5_tau1040_scri_cluster20_nr96/hyperboloid"
)
DEFAULT_HOMOTHETIC_CASE = (
    ROOT
    / "runs/decay_rate_homogeneity_sigma0p5_tau8p1_homothetic_nr48_scri_cluster20/homothetic"
)
DEFAULT_PREFIX = ROOT / "fig/decay_rate_homogeneity_curves"


def load_npz(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; generate data first with "
            "conda run -n dedalus3 python code/decay_rate_homogeneity.py"
        )
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def load_case(data_dir: Path, case: str) -> dict:
    case_dir = data_dir / case
    return load_case_dir(case_dir, case)


def load_case_dir(case_dir: Path, case: str) -> dict:
    with (case_dir / "summary.json").open() as f:
        summary = json.load(f)
    return {
        "case": case,
        "summary": summary,
        "raw": load_npz(case_dir / "raw_ylm_l0.npz"),
        "rates": load_npz(case_dir / "processed_rates.npz"),
    }


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.3,
            "axes.labelsize": 8.3,
            "axes.titlesize": 8.7,
            "legend.fontsize": 6.9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def nearest_indices(values: np.ndarray, targets: list[float]) -> list[int]:
    return [int(np.argmin(np.abs(values - target))) for target in targets]


def median_on_window(x_values: np.ndarray, values: np.ndarray, x_min: float, x_max: float) -> float:
    mask = (x_values >= x_min) & (x_values <= x_max) & np.isfinite(values)
    return float(np.nanmedian(values[mask]))


def plot_rate_curves(
    ax,
    case: dict,
    *,
    title: str,
    x_min: float,
    x_max: float,
    rho_targets: list[float],
    colors,
    x_values: np.ndarray | None = None,
    xlabel: str = r"time coordinate",
    ylim: tuple[float, float] = (0.75, 2.25),
    all_radii: bool = False,
    rho_min: float | None = None,
    rho_max: float | None = None,
    cmap=None,
) -> list[dict]:
    times = np.asarray(case["rates"]["times"], dtype=float)
    if x_values is None:
        x_values = times
    x_values = np.asarray(x_values, dtype=float)
    radii = np.asarray(case["rates"]["radii"], dtype=float)
    q = np.asarray(case["rates"]["q_local"], dtype=float)
    if cmap is None:
        cmap = plt.cm.viridis
    if all_radii:
        rmin = float(np.min(radii)) if rho_min is None else float(rho_min)
        rmax = float(np.max(radii)) if rho_max is None else float(rho_max)
        indices = np.where((radii >= rmin) & (radii <= rmax))[0].tolist()
        rho_targets = [float(radii[idx]) for idx in indices]
    else:
        indices = nearest_indices(radii, rho_targets)
    mask = (x_values >= x_min) & (x_values <= x_max)
    rows = []
    if all_radii:
        norm = plt.Normalize(float(np.min(rho_targets)), float(np.max(rho_targets)))
        colors = [cmap(norm(float(radii[idx]))) for idx in indices]
    for idx, color in zip(indices, colors):
        rho = float(radii[idx])
        q_med = median_on_window(x_values, q[:, idx], x_min, x_max)
        label = rf"$\rho={rho:.2f}$" if rho < 0.995 else r"$\rho=1$"
        if all_radii:
            label = None
        ax.plot(x_values[mask], q[mask, idx], color=color, lw=1.5, label=label)
        rows.append({"rho": rho, "median_q": q_med})
    ax.axhline(1, color="0.25", ls="--", lw=0.9)
    ax.axhline(2, color="0.25", ls=":", lw=1.0)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"local decay exponent")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(*ylim)
    ax.grid(True, color="0.88", lw=0.6)
    if not all_radii:
        ax.legend(loc="best", frameon=False, ncol=1)
    return rows


def profile_at(case: dict, time_target: float, *, coordinate_system: str) -> tuple[float, np.ndarray, np.ndarray]:
    times = np.asarray(case["raw"]["times"], dtype=float)
    radii = np.asarray(case["raw"]["radii"], dtype=float)
    a00 = np.asarray(case["raw"]["a00"], dtype=float)
    i = int(np.argmin(np.abs(times - time_target)))
    t = float(times[i])
    profile = np.abs(a00[i, :])
    if coordinate_system == "hyperboloid":
        compensated = t * profile
    elif coordinate_system == "homothetic":
        compensated = np.exp(t) * profile
    else:
        raise ValueError("coordinate_system must be hyperboloid or homothetic")
    normalizer = compensated[-1] if compensated[-1] != 0 else np.nanmax(compensated)
    return t, radii, compensated / normalizer


def plot_profiles(
    ax,
    case: dict,
    *,
    coordinate_system: str,
    title: str,
    time_targets: list[float],
    colors,
    ylim: tuple[float, float] | None = (0.0, 1.12),
    rho_min: float | None = None,
    rho_max: float | None = None,
    legend_loc: str = "lower right",
    legend_bbox: tuple[float, float] | None = None,
    legend_frameon: bool = False,
) -> None:
    for target, color in zip(time_targets, colors):
        t, radii, prof = profile_at(case, target, coordinate_system=coordinate_system)
        label = rf"$\tau={t:.0f}$"
        rmin = float(radii[0]) if rho_min is None else float(rho_min)
        rmax = 1.0 if rho_max is None else float(rho_max)
        mask = (radii >= rmin) & (radii <= rmax)
        ax.plot(radii[mask], prof[mask], color=color, lw=1.75, label=label)
    ax.axhline(1, color="0.25", lw=0.8, ls="--")
    ax.set_title(title)
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel(r"profile normalized at $\mathscr{I}^+$")
    ax.set_xlim(rmin, rmax)
    if ylim is not None:
        ax.set_ylim(*ylim)
        if abs(ylim[1] - ylim[0]) < 1e-2:
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.5f"))
            ax.yaxis.get_offset_text().set_visible(False)
    ax.grid(True, color="0.88", lw=0.6)
    legend_kwargs = {"loc": legend_loc, "frameon": legend_frameon, "ncol": 2}
    if legend_bbox is not None:
        legend_kwargs["bbox_to_anchor"] = legend_bbox
    legend = ax.legend(**legend_kwargs)
    if legend_frameon:
        legend.get_frame().set_facecolor("white")
        legend.get_frame().set_edgecolor("none")
        legend.get_frame().set_alpha(0.86)


def write_summary_csv(
    path: Path,
    stationary_rows: list[dict],
    homothetic_rows: list[dict],
    stationary: dict,
    homothetic: dict,
    *,
    stationary_killing_time_min: float,
    stationary_killing_time_max: float,
    homothetic_killing_time_min: float,
    homothetic_killing_time_max: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["quantity", "coordinate_system", "rho", "value"])
        writer.writerow(["killing_time_window_min", "stationary_hyperboloidal", "", stationary_killing_time_min])
        writer.writerow(["killing_time_window_max", "stationary_hyperboloidal", "", stationary_killing_time_max])
        writer.writerow(["killing_time_window_min", "homothetic", "", homothetic_killing_time_min])
        writer.writerow(["killing_time_window_max", "homothetic", "", homothetic_killing_time_max])
        for row in stationary_rows:
            writer.writerow(["median_selected_rate", "stationary_hyperboloidal", row["rho"], row["median_q"]])
        for row in homothetic_rows:
            writer.writerow(["median_selected_rate", "homothetic", row["rho"], row["median_q"]])
        for name, case in [
            ("stationary_hyperboloidal", stationary),
            ("homothetic", homothetic),
        ]:
            summary = case["summary"]
            writer.writerow(["median_spread_max_min", name, "", summary["median_spread_max_min"]])
            writer.writerow(["median_rate_interior", name, summary["interior_rho"], summary["median_rate_interior"]])
            writer.writerow(["median_rate_rho1", name, 1.0, summary["median_rate_scri"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot selected-rho local decay-rate curves and compensated profiles."
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA))
    parser.add_argument(
        "--stationary-case-dir",
        default=str(DEFAULT_STATIONARY_CASE),
        help="Directory containing stationary summary.json/raw_ylm_l0.npz/processed_rates.npz.",
    )
    parser.add_argument(
        "--homothetic-case-dir",
        default=str(DEFAULT_HOMOTHETIC_CASE),
        help="Directory containing homothetic summary.json/raw_ylm_l0.npz/processed_rates.npz.",
    )
    parser.add_argument("--output-prefix", default=str(DEFAULT_PREFIX))
    parser.add_argument("--stationary-killing-time-min", type=float, default=40.0)
    parser.add_argument("--stationary-killing-time-max", type=float, default=1000.0)
    parser.add_argument("--homothetic-tau-min", type=float, default=5.0)
    parser.add_argument("--homothetic-tau-max", type=float, default=8.0)
    parser.add_argument("--rho", nargs="+", type=float, default=[0.90, 0.9655, 0.9913, 0.9981, 1.0])
    parser.add_argument("--all-radii", action="store_true", default=True)
    parser.add_argument("--selected-radii", action="store_false", dest="all_radii")
    parser.add_argument("--rho-min", type=float, default=0.9)
    parser.add_argument("--rho-max", type=float, default=1.0)
    parser.add_argument("--stationary-rate-ylim", nargs=2, type=float, default=[0.95, 2.05])
    parser.add_argument("--homothetic-rate-ylim", nargs=2, type=float, default=[0.995, 1.055])
    parser.add_argument("--stationary-profile-ylim", nargs=2, type=float, default=[0.0, 1.05])
    parser.add_argument("--homothetic-profile-ylim", nargs=2, type=float, default=[0.99955, 1.00002])
    parser.add_argument("--stationary-profile-times", nargs="+", type=float, default=[100.0, 300.0, 600.0, 1000.0])
    parser.add_argument(
        "--homothetic-profile-times",
        nargs="+",
        type=float,
        default=[4.0, 5.0, 6.0, 8.0],
        help="Homothetic tau values used for the profile curves.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_style()
    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    homothetic_killing_time_min = float(np.exp(args.homothetic_tau_min))
    homothetic_killing_time_max = float(np.exp(args.homothetic_tau_max))

    stationary = load_case_dir(Path(args.stationary_case_dir), "hyperboloid")
    homothetic = load_case_dir(Path(args.homothetic_case_dir), "homothetic")
    rate_cmap = plt.cm.viridis
    rate_colors = rate_cmap(np.linspace(0.10, 0.88, len(args.rho)))
    profile_count = max(len(args.stationary_profile_times), len(args.homothetic_profile_times))
    profile_colors = plt.cm.plasma(np.linspace(0.12, 0.82, profile_count))

    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.15), constrained_layout=True)
    stationary_rows = plot_rate_curves(
        axes[0, 0],
        stationary,
        title=r"stationary: local rates steepen",
        x_min=args.stationary_killing_time_min,
        x_max=args.stationary_killing_time_max,
        rho_targets=args.rho,
        colors=rate_colors,
        xlabel=r"stationary time $\tau$",
        ylim=tuple(args.stationary_rate_ylim),
        all_radii=args.all_radii,
        rho_min=args.rho_min,
        rho_max=args.rho_max,
        cmap=rate_cmap,
    )
    homothetic_rows = plot_rate_curves(
        axes[0, 1],
        homothetic,
        title=r"homothetic: local rates are homogeneous",
        x_min=homothetic_killing_time_min,
        x_max=homothetic_killing_time_max,
        rho_targets=args.rho,
        colors=rate_colors,
        x_values=np.exp(np.asarray(homothetic["rates"]["times"], dtype=float)),
        xlabel=r"scri retarded time $u_{\mathscr{I}^+}=e^\tau$",
        ylim=tuple(args.homothetic_rate_ylim),
        all_radii=args.all_radii,
        rho_min=args.rho_min,
        rho_max=args.rho_max,
        cmap=rate_cmap,
    )
    if args.all_radii:
        norm = plt.Normalize(args.rho_min, args.rho_max)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=rate_cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes[0, :], pad=0.01, shrink=0.88)
        cbar.set_label(r"extraction radius $\rho$")

    plot_profiles(
        axes[1, 0],
        stationary,
        coordinate_system="hyperboloid",
        title=r"stationary profile steepens",
        time_targets=args.stationary_profile_times,
        colors=profile_colors[: len(args.stationary_profile_times)],
        ylim=tuple(args.stationary_profile_ylim),
        rho_min=args.rho_min,
        rho_max=args.rho_max,
        legend_loc="upper center",
        legend_bbox=(0.5, 0.93),
        legend_frameon=True,
    )
    plot_profiles(
        axes[1, 1],
        homothetic,
        coordinate_system="homothetic",
        title=r"homothetic profile collapses",
        time_targets=args.homothetic_profile_times,
        colors=profile_colors[: len(args.homothetic_profile_times)],
        ylim=tuple(args.homothetic_profile_ylim),
        rho_min=args.rho_min,
        rho_max=args.rho_max,
    )

    fig.savefig(out_prefix.with_suffix(".pdf"))
    fig.savefig(out_prefix.with_suffix(".png"))
    write_summary_csv(
        out_prefix.with_suffix(".csv"),
        stationary_rows,
        homothetic_rows,
        stationary,
        homothetic,
        stationary_killing_time_min=args.stationary_killing_time_min,
        stationary_killing_time_max=args.stationary_killing_time_max,
        homothetic_killing_time_min=homothetic_killing_time_min,
        homothetic_killing_time_max=homothetic_killing_time_max,
    )
    print(out_prefix.with_suffix(".pdf"))
    print(out_prefix.with_suffix(".png"))
    print(out_prefix.with_suffix(".csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
