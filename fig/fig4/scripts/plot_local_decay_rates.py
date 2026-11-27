from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RHO = [0.80, 0.88, 0.93, 0.976, 1.0]


def default_output_prefix(npz_path: Path) -> Path:
    case = npz_path.parent.name
    run = npz_path.parent.parent.name if npz_path.parent.parent.name else npz_path.stem
    return ROOT / "fig" / f"{run}_{case}_local_decay_rates"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot selected-radius local decay rates from a processed_rates.npz file."
    )
    parser.add_argument("npz", type=Path, help="Path to processed_rates.npz.")
    parser.add_argument(
        "-o",
        "--output-prefix",
        type=Path,
        default=None,
        help="Output path prefix. Defaults to fig/<run>_<case>_local_decay_rates.",
    )
    parser.add_argument("--rho", nargs="+", type=float, default=DEFAULT_RHO)
    parser.add_argument(
        "--all-radii",
        action="store_true",
        help="Plot every stored extraction radius, optionally restricted by --rho-min/--rho-max.",
    )
    parser.add_argument("--rho-min", type=float, default=None)
    parser.add_argument("--rho-max", type=float, default=None)
    parser.add_argument("--t-min", type=float, default=None)
    parser.add_argument("--t-max", type=float, default=None)
    parser.add_argument("--ylim", nargs=2, type=float, default=[0.75, 2.25])
    parser.add_argument("--xscale", choices=["linear", "log"], default="linear")
    parser.add_argument("--title", default=None)
    parser.add_argument(
        "--legend",
        choices=["auto", "on", "off"],
        default="auto",
        help="Legend behavior. In auto mode, many-radii plots use a colorbar instead.",
    )
    parser.add_argument("--xlabel", default=r"stationary time $u=\tau$")
    parser.add_argument(
        "--ylabel",
        default=r"local power index $-d\log|a_{00}|/d\log u$",
    )
    parser.add_argument("--width", type=float, default=6.2)
    parser.add_argument("--height", type=float, default=3.8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    npz_path = args.npz.expanduser().resolve()
    if not npz_path.exists():
        raise FileNotFoundError(npz_path)

    with np.load(npz_path, allow_pickle=True) as data:
        times = np.asarray(data["times"], dtype=float)
        radii = np.asarray(data["radii"], dtype=float)
        q_local = np.asarray(data["q_local"], dtype=float)

    if q_local.shape != (times.size, radii.size):
        raise ValueError(
            f"q_local has shape {q_local.shape}, expected {(times.size, radii.size)}"
        )

    t_min = float(times[np.isfinite(times)][0]) if args.t_min is None else args.t_min
    t_max = float(times[np.isfinite(times)][-1]) if args.t_max is None else args.t_max
    mask = (times >= t_min) & (times <= t_max)
    if not np.any(mask):
        raise ValueError(f"No samples in requested time window [{t_min}, {t_max}]")

    output_prefix = args.output_prefix
    if output_prefix is None:
        output_prefix = default_output_prefix(npz_path)
    output_prefix = output_prefix.expanduser()
    if not output_prefix.is_absolute():
        output_prefix = ROOT / output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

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

    if args.all_radii:
        rho_min = float(np.min(radii)) if args.rho_min is None else args.rho_min
        rho_max = float(np.max(radii)) if args.rho_max is None else args.rho_max
        selected = radii[(radii >= rho_min) & (radii <= rho_max)]
        if selected.size == 0:
            raise ValueError(f"No stored radii in requested range [{rho_min}, {rho_max}]")
        rho_targets = selected.tolist()
    else:
        rho_targets = args.rho

    fig, ax = plt.subplots(figsize=(args.width, args.height), constrained_layout=True)
    cmap = plt.cm.viridis
    if args.all_radii:
        norm = Normalize(vmin=float(min(rho_targets)), vmax=float(max(rho_targets)))
        colors = [cmap(norm(rho)) for rho in rho_targets]
    else:
        norm = None
        colors = cmap(np.linspace(0.10, 0.88, len(rho_targets)))
    rows = []
    used_indices: dict[int, list[float]] = {}
    use_colorbar = args.legend == "off" or (
        args.legend == "auto" and len(rho_targets) > 10
    )

    for rho_target, color in zip(rho_targets, colors):
        idx = int(np.argmin(np.abs(radii - rho_target)))
        used_indices.setdefault(idx, []).append(float(rho_target))
        rho = float(radii[idx])
        label = rf"$\rho={rho:.3f}$" if rho < 0.9995 else r"$\rho=1$"
        if use_colorbar:
            label = None
        ax.plot(times[mask], q_local[mask, idx], lw=1.6, color=color, label=label)
        finite = np.isfinite(q_local[mask, idx])
        median = float(np.nanmedian(q_local[mask, idx][finite])) if np.any(finite) else np.nan
        rows.append((float(rho_target), rho, median))

    ax.axhline(1, color="0.25", ls="--", lw=0.9)
    ax.axhline(2, color="0.25", ls=":", lw=1.0)
    ax.set_xlabel(args.xlabel)
    ax.set_ylabel(args.ylabel)
    ax.set_xlim(t_min, t_max)
    ax.set_ylim(*args.ylim)
    ax.set_xscale(args.xscale)
    ax.grid(True, color="0.88", lw=0.6, which="both")
    if args.title:
        ax.set_title(args.title)
    if use_colorbar and norm is not None:
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.015)
        cbar.set_label(r"extraction radius $\rho$")
    elif args.legend != "off":
        ax.legend(frameon=False)

    pdf = output_prefix.with_suffix(".pdf")
    png = output_prefix.with_suffix(".png")
    fig.savefig(pdf)
    fig.savefig(png)

    print(pdf)
    print(png)
    for requested, rho, median in rows:
        print(
            f"requested_rho={requested:.14g} stored_rho={rho:.14g} "
            f"abs_error={abs(rho - requested):.3g} median_q={median:.8g}"
        )
    for idx, requested_values in used_indices.items():
        if len(requested_values) > 1:
            values = ", ".join(f"{r:.14g}" for r in requested_values)
            print(
                f"warning: requested radii [{values}] all map to stored_rho={radii[idx]:.14g}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
