from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "runs/energy_balance_regular_dt0001"
DEFAULT_PREFIX = ROOT / "fig/energy_balance_diagnostics"


def load_npz(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; generate it with "
            "conda run -n dedalus3 python code/energy_balance_diagnostics.py"
        )
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def read_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def load_case(data_dir: Path, case: str) -> dict:
    case_dir = data_dir / case
    return {
        "case": case,
        "summary": read_json(case_dir / "summary.json"),
        "data": load_npz(case_dir / "energy_balance.npz"),
    }


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 7.8,
            "axes.labelsize": 7.8,
            "axes.titlesize": 8.2,
            "legend.fontsize": 6.8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def format_scientific_latex(value: float, decimal_places: int = 1) -> str:
    mantissa, exponent = f"{value:.{decimal_places}e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def plot_balance(ax, cases: list[dict]) -> None:
    colors = {"hyperboloid": "C0", "homothetic": "C3"}
    labels = {"hyperboloid": "stationary", "homothetic": "homothetic"}
    for case in cases:
        name = case["case"]
        data = case["data"]
        t = np.asarray(data["times"], dtype=float)
        E = np.asarray(data["energy"], dtype=float)
        flux_int = np.asarray(data["flux_integral"], dtype=float)
        E0 = float(E[0])
        ax.plot(t, E / E0, color=colors[name], lw=1.7, label=rf"{labels[name]} $E/E_0$")
        ax.plot(
            t,
            1.0 - flux_int / E0,
            color=colors[name],
            lw=1.4,
            ls="--",
            marker="o",
            markevery=max(1, t.size // 12),
            ms=2.8,
            mfc="white",
            mec=colors[name],
            mew=0.8,
            label=rf"{labels[name]} $1-\int F/E_0$",
        )
    ax.set_xlabel(r"time coordinate $\tau$")
    ax.set_ylabel("normalized balance terms")
    ax.set_title("energy loss equals scri flux")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, color="0.88", lw=0.6)
    ax.legend(loc="upper right", frameon=False, ncol=1, handlelength=2.0)


def plot_residual(ax, cases: list[dict]) -> None:
    colors = {"hyperboloid": "C0", "homothetic": "C3"}
    labels = {"hyperboloid": "stationary", "homothetic": "homothetic"}
    for case in cases:
        name = case["case"]
        data = case["data"]
        t = np.asarray(data["times"], dtype=float)
        residual = np.abs(np.asarray(data["residual_relative"], dtype=float))
        summary = case["summary"]
        max_residual = format_scientific_latex(
            float(summary["balance_max_abs_relative"])
        )
        ax.semilogy(
            t,
            np.maximum(residual, 1e-18),
            color=colors[name],
            lw=1.7,
            label=rf"{labels[name]}, max $={max_residual}$",
        )
    ax.set_xlabel(r"time coordinate $\tau$")
    ax.set_ylabel(r"$|E-E_0+\int F\,d\tau|/|E_0|$")
    ax.set_title("balance residual")
    ax.set_ylim(1e-12, 1e-7)
    ax.grid(True, color="0.88", lw=0.6, which="both")
    ax.legend(loc="lower right", frameon=False, handlelength=2.0)


def write_csv(path: Path, cases: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["coordinate_system", "quantity", "value"])
        for case in cases:
            summary = case["summary"]
            for key in [
                "t_end",
                "num_samples",
                "energy_initial",
                "energy_final_over_initial",
                "flux_integral_final_over_initial",
                "balance_final_relative",
                "balance_max_abs_relative",
                "balance_rms_relative",
            ]:
                writer.writerow([case["case"], key, summary[key]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot energy-balance diagnostics.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA))
    parser.add_argument("--output-prefix", default=str(DEFAULT_PREFIX))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_style()
    data_dir = Path(args.data_dir)
    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    cases = [load_case(data_dir, "hyperboloid"), load_case(data_dir, "homothetic")]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), constrained_layout=True)
    plot_balance(axes[0], cases)
    plot_residual(axes[1], cases)
    fig.savefig(out_prefix.with_suffix(".pdf"))
    fig.savefig(out_prefix.with_suffix(".png"))
    write_csv(out_prefix.with_suffix(".csv"), cases)
    print(out_prefix.with_suffix(".pdf"))
    print(out_prefix.with_suffix(".png"))
    print(out_prefix.with_suffix(".csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
