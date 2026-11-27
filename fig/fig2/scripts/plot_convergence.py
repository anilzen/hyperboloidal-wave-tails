#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "fig/fig2/data/convergence_tests_r0_sigma0p1_A100"
DEFAULT_OUTPUT_DIR = ROOT / "fig/fig2/plots"
COORDINATES = ("stationary", "homothetic")
POWERS = (0, 3, 5)
FONT_SIZES = {
    "base": 8,
    "title": 9,
    "label": 8,
    "tick": 7,
    "legend": 8,
    "annotation": 7,
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def display_path(path: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_case(input_dir: Path, coordinate: str, p: int) -> dict:
    path = input_dir / coordinate / f"p{int(p)}" / "convergence.json"
    if not path.exists():
        raise FileNotFoundError(f"missing {display_path(path)}")
    return read_json(path)


def load_available_cases(input_dir: Path) -> dict[tuple[str, int], dict]:
    payloads = {}
    for coordinate in COORDINATES:
        for p in POWERS:
            path = input_dir / coordinate / f"p{int(p)}" / "convergence.json"
            if path.exists():
                payloads[(coordinate, p)] = read_json(path)
    if not payloads:
        raise FileNotFoundError(f"no convergence.json files found below {display_path(input_dir)}")
    return payloads


def finite_fmt(value: float, fmt: str = ".3g") -> str:
    value = float(value)
    if not np.isfinite(value):
        return "--"
    return format(value, fmt)


def coordinate_title(coordinate: str) -> str:
    return "stationary" if coordinate == "stationary" else "homothetic"


def error_series(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    if rows and "error_l2_rms" in rows[0]:
        l2 = np.asarray([row["error_l2_rms"] for row in rows], dtype=float)
    else:
        sizes = np.asarray([np.prod(row["common_shape"]) for row in rows], dtype=float)
        l2 = np.asarray([row["error_l2_abs"] for row in rows], dtype=float) / np.sqrt(sizes)
    linf = np.asarray([row["error_linf_abs"] for row in rows], dtype=float)
    return l2, linf


def plot_matrix(args: argparse.Namespace, payloads: dict[tuple[str, int], dict]) -> Path:
    plt.rcParams.update(
        {
            "font.size": FONT_SIZES["base"],
            "axes.titlesize": FONT_SIZES["title"],
            "axes.labelsize": FONT_SIZES["label"],
            "xtick.labelsize": FONT_SIZES["tick"],
            "ytick.labelsize": FONT_SIZES["tick"],
            "legend.fontsize": FONT_SIZES["legend"],
        }
    )
    coordinates = [coordinate for coordinate in COORDINATES if any(key[0] == coordinate for key in payloads)]
    powers = [p for p in POWERS if any(key[1] == p for key in payloads)]
    fig_width = max(3.2, 2.35 * len(powers))
    fig_height = max(2.4, 2.15 * len(coordinates))
    fig, axes = plt.subplots(
        len(coordinates),
        len(powers),
        figsize=(fig_width, fig_height),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for i, coordinate in enumerate(coordinates):
        for j, p in enumerate(powers):
            ax = axes[i, j]
            payload = payloads.get((coordinate, p))
            if payload is None:
                ax.axis("off")
                continue
            rows = [row for row in payload["errors"] if not row["is_reference"]]
            nr = np.asarray([row["nr"] for row in rows], dtype=float)
            l2, linf = error_series(rows)
            ax.semilogy(nr, l2, "o-", label=r"$L^2_{\rm rms}$")
            ax.semilogy(nr, linf, "s--", label=r"$L^\infty$", alpha=0.75)

            fit = payload.get("l2_rms_fit", {})
            if fit.get("fit_available"):
                ax.semilogy(
                    fit["fit_nr"],
                    fit["fit_curve"],
                    "-",
                    color="0.25",
                    lw=0.9,
                    label=rf"$e^{{-{fit['fit_kappa']:.2f}N_r}}$",
                )

            ax.grid(True, which="both", alpha=0.25, lw=0.5)
            ax.tick_params(axis="both", which="major", labelsize=FONT_SIZES["tick"])
            ax.tick_params(axis="both", which="minor", labelsize=FONT_SIZES["tick"])
            if i == 0:
                ax.set_title(rf"$p={p}$", fontsize=FONT_SIZES["title"])
            if j == 0:
                ax.set_ylabel(
                    coordinate_title(coordinate) + "\ncoefficient error",
                    fontsize=FONT_SIZES["label"],
                )
            if i == len(coordinates) - 1:
                ax.set_xlabel(r"$N_r$", fontsize=FONT_SIZES["label"])
            if fit.get("fit_available"):
                ax.text(
                    0.05,
                    0.08,
                    rf"$\kappa={finite_fmt(fit.get('fit_kappa', np.nan), '.2f')}$",
                    transform=ax.transAxes,
                    fontsize=FONT_SIZES["annotation"],
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.5},
                )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles[:2],
        labels[:2],
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=FONT_SIZES["legend"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    outdir = Path(args.output_dir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = outdir / "convergence_matrix.pdf"
    png = outdir / "convergence_matrix.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return pdf


def write_table(args: argparse.Namespace, payloads: dict[tuple[str, int], dict]) -> Path:
    outdir = Path(args.output_dir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "convergence_table.tex"
    any_fit = any(payload.get("l2_rms_fit", {}).get("fit_available") for payload in payloads.values())
    if any_fit:
        lines = [
            r"\begin{tabular}{ccccc}",
            r"\hline",
            r"foliation & $p$ & $\kappa$ & $\min E_{2,\rm rms}$ & $\min E_{\infty,\rm abs}$ \\",
            r"\hline",
        ]
    else:
        lines = [
            r"\begin{tabular}{cccc}",
            r"\hline",
            r"foliation & $p$ & $\min E_{2,\rm rms}$ & $\min E_{\infty,\rm abs}$ \\",
            r"\hline",
        ]
    coordinates = [coordinate for coordinate in COORDINATES if any(key[0] == coordinate for key in payloads)]
    powers = [p for p in POWERS if any(key[1] == p for key in payloads)]
    for coordinate in coordinates:
        for p in powers:
            payload = payloads.get((coordinate, p))
            if payload is None:
                continue
            fit = payload.get("l2_rms_fit", {})
            if any_fit:
                rows = [row for row in payload["errors"] if not row["is_reference"]]
                l2, linf = error_series(rows)
                lines.append(
                    "{} & {} & {} & {} & {} \\\\".format(
                        coordinate_title(coordinate),
                        p,
                        finite_fmt(fit.get("fit_kappa", np.nan), ".3f"),
                        finite_fmt(float(np.min(l2)), ".2e"),
                        finite_fmt(float(np.min(linf)), ".2e"),
                    )
                )
            else:
                rows = [row for row in payload["errors"] if not row["is_reference"]]
                l2, linf = error_series(rows)
                min_l2 = float(np.min(l2))
                min_linf = float(np.min(linf))
                lines.append(
                    "{} & {} & {} & {} \\\\".format(
                        coordinate_title(coordinate),
                        p,
                        finite_fmt(min_l2, ".2e"),
                        finite_fmt(min_linf, ".2e"),
                    )
                )
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.write_text("\n".join(lines))
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot convergence-test results.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input).resolve()
    payloads = load_available_cases(input_dir)
    figure = plot_matrix(args, payloads)
    table = write_table(args, payloads)
    print(display_path(figure))
    print(display_path(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
