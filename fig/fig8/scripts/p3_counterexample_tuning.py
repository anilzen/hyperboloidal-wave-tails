from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIG_DIR = Path(__file__).resolve().parents[1]
DATA = FIG_DIR / "data/tuning_archive"
OUT_PREFIX = FIG_DIR / "plots/p3_counterexample_tuning"

FIT_MIN = 5.0
FIT_MAX = 6.0

N128_DIR = DATA / "n128"
N160_CASES = [
    DATA / "n160_low/lambda_0p0007542202",
    DATA / "n160_high/lambda_0p0007585798",
]

FIT_CURVE_LAMBDAS = [0.0007542202, 0.0007585798, 0.0007672991]


def lambda_from_label(label: str) -> float:
    value = label.removeprefix("lambda_").replace("m", "-").replace("p", ".")
    return float(value)


def read_timeseries(path: Path) -> tuple[np.ndarray, np.ndarray]:
    tau: list[float] = []
    a00: list[float] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            tau.append(float(row["tau"]))
            a00.append(float(row["a00"]))
    return np.asarray(tau, dtype=float), np.asarray(a00, dtype=float)


def read_config(case_dir: Path) -> dict:
    path = case_dir / "config.json"
    if not path.exists():
        return {}
    with path.open() as f:
        return json.load(f)


def measure(case_dir: Path, *, source: str) -> dict:
    tau, a00 = read_timeseries(case_dir / "a00_timeseries.csv")
    mask = (tau >= FIT_MIN) & (tau <= FIT_MAX) & np.isfinite(a00)
    x = np.exp(-tau[mask])
    y = np.exp(tau[mask]) * a00[mask]
    slope, intercept = np.polyfit(x, y, 1)
    q_fit = -float(np.polyfit(tau[mask], np.log(np.abs(a00[mask])), 1)[0])
    cfg = read_config(case_dir)
    return {
        "source": source,
        "case_dir": case_dir,
        "lambda": lambda_from_label(case_dir.name),
        "tau": tau,
        "a00": a00,
        "fit_x": x,
        "fit_y": y,
        "fit_slope": float(slope),
        "A1_fit_intercept": float(intercept),
        "q_fit": q_fit,
        "abs_mean": float(np.mean(np.abs(a00[mask]))),
        "Nr": cfg.get("Nr", ""),
        "Ntheta": cfg.get("Ntheta", ""),
        "Nphi": cfg.get("Nphi", ""),
        "dt": cfg.get("dt_sim", ""),
    }


def load_measurements() -> list[dict]:
    rows: list[dict] = []
    for case_dir in sorted(N128_DIR.glob("lambda_*")):
        if (case_dir / "a00_timeseries.csv").exists():
            rows.append(measure(case_dir, source="N128 bisection"))
    for case_dir in N160_CASES:
        rows.append(measure(case_dir, source="N160 check"))
    rows.sort(key=lambda row: (row["source"], row["lambda"]))
    return rows


def write_csv(rows: list[dict]) -> None:
    OUT_PREFIX.with_suffix(".csv").parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "source",
        "Nr",
        "Ntheta",
        "Nphi",
        "dt",
        "lambda",
        "A1_fit_intercept",
        "q_fit",
        "abs_mean",
        "fit_min",
        "fit_max",
        "case_dir",
    ]
    with OUT_PREFIX.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            payload = {field: row.get(field, "") for field in fields}
            payload["fit_min"] = FIT_MIN
            payload["fit_max"] = FIT_MAX
            payload["case_dir"] = str(row["case_dir"].relative_to(FIG_DIR))
            writer.writerow(payload)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def plot_A1(ax, rows: list[dict]) -> None:
    n128 = [row for row in rows if row["source"] == "N128 bisection"]
    n160 = [row for row in rows if row["source"] == "N160 check"]
    scale_x = 1e4
    scale_y = 1e11

    lam128 = np.asarray([row["lambda"] for row in n128])
    a128 = np.asarray([row["A1_fit_intercept"] for row in n128])
    order = np.argsort(lam128)
    ax.plot(
        scale_x * lam128[order],
        scale_y * a128[order],
        color="0.25",
        lw=1.0,
        alpha=0.6,
        zorder=1,
    )
    ax.scatter(
        scale_x * lam128,
        scale_y * a128,
        s=34,
        color="C0",
        edgecolor="white",
        linewidth=0.6,
        label=r"$N_r=128$ bisection",
        zorder=3,
    )
    if n160:
        lam160 = np.asarray([row["lambda"] for row in n160])
        a160 = np.asarray([row["A1_fit_intercept"] for row in n160])
        ax.scatter(
            scale_x * lam160,
            scale_y * a160,
            marker="D",
            s=42,
            color="C3",
            edgecolor="white",
            linewidth=0.6,
            label=r"$N_r=160$ checks",
            zorder=4,
        )
    ax.axhline(0, color="0.1", lw=0.9)
    ax.axvline(1e4 * 0.000754220161, color="C3", ls="--", lw=1.0, alpha=0.85)
    ax.set_xlabel(r"$10^4\lambda$")
    ax.set_ylabel(r"$10^{11} A_1$")
    ax.set_title(r"leading coefficient crosses zero")
    ax.grid(True, color="0.88", lw=0.6)
    ax.legend(loc="upper left", frameon=False)


def plot_fit_lines(ax, rows: list[dict]) -> None:
    n128 = {round(row["lambda"], 10): row for row in rows if row["source"] == "N128 bisection"}
    colors = ["C0", "C3", "C2"]
    x_line = np.linspace(0.0, np.exp(-FIT_MIN), 120)
    scale_y = 1e11
    labels = [
        r"below zero",
        r"tuned",
        r"above zero",
    ]
    for lam, color, label in zip(FIT_CURVE_LAMBDAS, colors, labels):
        row = n128[round(lam, 10)]
        data_label = rf"{label}, $10^4\lambda={1e4 * row['lambda']:.4f}$"
        ax.plot(
            row["fit_x"],
            scale_y * row["fit_y"],
            "o",
            ms=3.2,
            color=color,
            alpha=0.85,
            label=data_label,
        )
        ax.plot(
            x_line,
            scale_y * (row["A1_fit_intercept"] + row["fit_slope"] * x_line),
            color=color,
            lw=1.3,
        )
        ax.plot(
            [0],
            [scale_y * row["A1_fit_intercept"]],
            marker="s",
            ms=4.0,
            color=color,
        )
    ax.axhline(0, color="0.1", lw=0.9)
    ax.axvline(0, color="0.1", lw=0.8)
    ax.set_xlabel(r"$e^{-\tau}$")
    ax.set_ylabel(r"$10^{11} e^\tau a_{00}$")
    ax.set_title(r"intercept fit for $A_1$")
    ax.grid(True, color="0.88", lw=0.6)
    ax.legend(loc="best", frameon=False)


def main() -> int:
    setup_style()
    rows = load_measurements()
    write_csv(rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.25), constrained_layout=True)
    plot_A1(axes[0], rows)
    plot_fit_lines(axes[1], rows)
    fig.savefig(OUT_PREFIX.with_suffix(".pdf"))
    fig.savefig(OUT_PREFIX.with_suffix(".png"))
    print(OUT_PREFIX.with_suffix(".pdf"))
    print(OUT_PREFIX.with_suffix(".png"))
    print(OUT_PREFIX.with_suffix(".csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
