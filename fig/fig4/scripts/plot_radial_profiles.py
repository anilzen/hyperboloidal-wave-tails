from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot radial profiles from decay-rate homogeneity raw_ylm_l0.npz data."
    )
    parser.add_argument("npz", type=Path, help="Path to raw_ylm_l0.npz.")
    parser.add_argument(
        "-o",
        "--output-prefix",
        type=Path,
        required=True,
        help="Output path prefix for PDF and PNG files.",
    )
    parser.add_argument(
        "--coordinate-system",
        choices=("hyperboloid", "homothetic"),
        required=True,
    )
    parser.add_argument("--times", nargs="+", type=float, required=True)
    parser.add_argument(
        "--profile",
        choices=("raw", "compensated"),
        default="compensated",
        help="Plot |a00| or the asymptotically compensated profile.",
    )
    parser.add_argument(
        "--normalize",
        choices=("none", "scri", "max"),
        default="scri",
        help="Optional per-time normalization.",
    )
    parser.add_argument("--rho-min", type=float, default=None)
    parser.add_argument("--rho-max", type=float, default=None)
    parser.add_argument("--ylim", nargs=2, type=float, default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--width", type=float, default=5.8)
    parser.add_argument("--height", type=float, default=3.7)
    return parser.parse_args()


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def compensated_profile(times: np.ndarray, values: np.ndarray, coordinate_system: str) -> np.ndarray:
    if coordinate_system == "hyperboloid":
        return times[:, None] * values
    if coordinate_system == "homothetic":
        return np.exp(times)[:, None] * values
    raise ValueError(f"unknown coordinate system {coordinate_system!r}")


def normalize_profile(profile: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return profile
    if mode == "scri":
        factor = profile[-1]
    elif mode == "max":
        factor = np.nanmax(np.abs(profile))
    else:
        raise ValueError(f"unknown normalization {mode!r}")
    if not np.isfinite(factor) or factor == 0:
        return profile * np.nan
    return profile / factor


def main() -> int:
    args = parse_args()
    setup_style()

    npz_path = args.npz.expanduser().resolve()
    if not npz_path.exists():
        raise FileNotFoundError(npz_path)

    with np.load(npz_path, allow_pickle=True) as data:
        times = np.asarray(data["times"], dtype=float)
        radii = np.asarray(data["radii"], dtype=float)
        a00 = np.asarray(data["a00"], dtype=float)

    if a00.shape != (times.size, radii.size):
        raise ValueError(f"a00 has shape {a00.shape}, expected {(times.size, radii.size)}")

    profiles = np.abs(a00)
    if args.profile == "compensated":
        profiles = compensated_profile(times, profiles, args.coordinate_system)

    rho_min = float(np.min(radii)) if args.rho_min is None else args.rho_min
    rho_max = float(np.max(radii)) if args.rho_max is None else args.rho_max
    rho_mask = (radii >= rho_min) & (radii <= rho_max)
    if not np.any(rho_mask):
        raise ValueError(f"No stored radii in requested range [{rho_min}, {rho_max}]")

    output_prefix = args.output_prefix.expanduser()
    if not output_prefix.is_absolute():
        output_prefix = ROOT / output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(args.width, args.height), constrained_layout=True)
    colors = plt.cm.plasma(np.linspace(0.12, 0.85, len(args.times)))
    rows = []
    for target, color in zip(args.times, colors):
        idx = int(np.argmin(np.abs(times - target)))
        stored_time = float(times[idx])
        profile = normalize_profile(profiles[idx], args.normalize)
        label = rf"$\tau={stored_time:.2f}$"
        if args.coordinate_system == "hyperboloid":
            label = rf"$u={stored_time:.0f}$"
        ax.plot(radii[rho_mask], profile[rho_mask], color=color, lw=1.8, label=label)
        rows.append((float(target), stored_time))

    ax.set_xlabel(r"extraction radius $\rho$")
    if args.profile == "raw":
        ylabel = r"$|a_{00}|$"
    elif args.coordinate_system == "homothetic":
        ylabel = r"$e^\tau |a_{00}|$"
    else:
        ylabel = r"$u |a_{00}|$"
    if args.normalize == "scri":
        ylabel += r", normalized at $\rho=1$"
    elif args.normalize == "max":
        ylabel += r", max-normalized"
    ax.set_ylabel(ylabel)
    ax.set_xlim(rho_min, rho_max)
    if args.ylim is not None:
        ax.set_ylim(*args.ylim)
    ax.grid(True, color="0.88", lw=0.6)
    ax.legend(frameon=False, ncol=2)
    if args.title:
        ax.set_title(args.title)

    pdf = output_prefix.with_suffix(".pdf")
    png = output_prefix.with_suffix(".png")
    fig.savefig(pdf)
    fig.savefig(png)

    print(pdf)
    print(png)
    for requested, stored in rows:
        print(f"requested_time={requested:.14g} stored_time={stored:.14g} abs_error={abs(stored - requested):.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
