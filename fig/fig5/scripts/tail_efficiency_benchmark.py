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
DEFAULT_DATA = FIG_DIR / "data/tail_efficiency_benchmark"
DEFAULT_PREFIX = FIG_DIR / "plots/tail_efficiency_benchmark"


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in list(row.items()):
            if key in {"coordinate_system", "fit_model"}:
                continue
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                pass
    return rows


def read_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.3,
            "axes.labelsize": 8.3,
            "axes.titlesize": 8.7,
            "legend.fontsize": 7.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def plot_cost_scaling(ax, scaling: list[dict], summary: dict) -> None:
    u = np.asarray([row["u"] for row in scaling], dtype=float)
    stationary_steps = np.asarray([row["stationary_steps"] for row in scaling], dtype=float)
    homothetic_steps = np.asarray([row["homothetic_steps"] for row in scaling], dtype=float)

    ax.plot(u, stationary_steps, color="C0", lw=1.9, label=r"stationary, $N\sim u/\Delta u$")
    ax.plot(u, homothetic_steps, color="C3", lw=1.9, label=r"homothetic, $N\sim \log u/\Delta\tau$")

    comp = summary["same_physical_time_cost_comparison_at_homothetic_endpoint"]
    u_end = float(comp["u"])
    hom_steps = float(comp["homothetic_steps"])
    stat_steps = float(comp["stationary_steps_at_same_dt"])
    ratio = float(comp["stationary_to_homothetic_step_ratio"])
    stat_actual_u = float(summary["stationary_config"]["t_end"])
    stat_actual_steps = stat_actual_u / float(summary["stationary_config"]["dt_sim"])

    ax.scatter([stat_actual_u], [stat_actual_steps], s=44, marker="s", color="C0", zorder=4)
    ax.scatter([u_end], [hom_steps], s=48, marker="o", color="C3", zorder=5)
    ax.scatter([u_end], [stat_steps], s=52, marker="x", color="C0", linewidth=1.4, zorder=5)

    ax.vlines(u_end, hom_steps, stat_steps, color="0.35", lw=0.9, ls=":")
    ax.text(
        u_end * 0.70,
        np.sqrt(hom_steps * stat_steps),
        rf"${ratio:.0f}\times$",
        ha="right",
        va="center",
        color="0.22",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"physical retarded time $u$ at $\mathscr{I}^{+}$")
    ax.set_ylabel("time steps")
    ax.set_title("cost to reach late physical time")
    ax.grid(True, color="0.88", lw=0.6, which="both")
    ax.legend(loc="upper left", frameon=False)


def plot_accuracy(ax, accuracy: list[dict]) -> None:
    stationary = [row for row in accuracy if row["coordinate_system"] == "stationary_hyperboloidal"]
    homothetic = [row for row in accuracy if row["coordinate_system"] == "homothetic"]
    stationary.sort(key=lambda row: row["steps_to_u_max"])
    homothetic.sort(key=lambda row: row["steps_to_u_max"])

    for rows, color, marker, label in [
        (stationary, "C0", "s", r"stationary power-law fits"),
        (homothetic, "C3", "o", r"homothetic exponential fits"),
    ]:
        steps = np.asarray([row["steps_to_u_max"] for row in rows], dtype=float)
        errors = np.asarray([row["q_error"] for row in rows], dtype=float)
        ax.plot(steps, errors, color=color, lw=1.5, marker=marker, ms=5.0, label=label)
        for row in rows:
            offset = (4, 4) if row["coordinate_system"] == "homothetic" else (4, -9)
            ax.annotate(
                rf"$u_{{\max}}={row['u_max']:.0f}$",
                xy=(row["steps_to_u_max"], row["q_error"]),
                xytext=offset,
                textcoords="offset points",
                fontsize=6.6,
                color=color,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("time steps to end of fit window")
    ax.set_ylabel(r"tail exponent error $|q_{\rm fit}-1|$")
    ax.set_title(r"accuracy of the asymptotic $a_{00}$ tail at $\mathscr{I}^{+}$")
    ax.grid(True, color="0.88", lw=0.6, which="both")
    ax.legend(loc="upper right", frameon=False)


def write_plot_csv(path: Path, accuracy: list[dict], scaling: list[dict], summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["table", "coordinate_system", "quantity", "value"])
        comp = summary["same_physical_time_cost_comparison_at_homothetic_endpoint"]
        writer.writerow(["summary", "homothetic", "u_endpoint", comp["u"]])
        writer.writerow(["summary", "homothetic", "steps_to_endpoint", comp["homothetic_steps"]])
        writer.writerow(["summary", "stationary_hyperboloidal", "projected_steps_to_homothetic_endpoint", comp["stationary_steps_at_same_dt"]])
        writer.writerow(["summary", "stationary_hyperboloidal", "projected_step_ratio", comp["stationary_to_homothetic_step_ratio"]])
        for row in accuracy:
            prefix = f"{row['fit_min']:g}:{row['fit_max']:g}"
            for key in ["u_max", "steps_to_u_max", "same_u_stationary_steps", "q_fit", "q_error"]:
                writer.writerow(["accuracy", row["coordinate_system"], f"{prefix}_{key}", row[key]])
        for row in scaling:
            writer.writerow(["scaling", "stationary_hyperboloidal", f"steps_at_u_{row['u']:.8g}", row["stationary_steps"]])
            writer.writerow(["scaling", "homothetic", f"steps_at_u_{row['u']:.8g}", row["homothetic_steps"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the stationary-vs-homothetic tail-efficiency benchmark.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA))
    parser.add_argument("--output-prefix", default=str(DEFAULT_PREFIX))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_style()
    data_dir = Path(args.data_dir)
    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    accuracy = read_rows(data_dir / "accuracy_vs_cost.csv")
    scaling = read_rows(data_dir / "cost_scaling.csv")
    summary = read_json(data_dir / "summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), constrained_layout=True)
    plot_cost_scaling(axes[0], scaling, summary)
    plot_accuracy(axes[1], accuracy)

    fig.savefig(out_prefix.with_suffix(".pdf"))
    fig.savefig(out_prefix.with_suffix(".png"))
    write_plot_csv(out_prefix.with_suffix(".csv"), accuracy, scaling, summary)
    print(out_prefix.with_suffix(".pdf"))
    print(out_prefix.with_suffix(".png"))
    print(out_prefix.with_suffix(".csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
