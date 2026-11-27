from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FIG_DIR = Path(__file__).resolve().parents[1]
DATA = FIG_DIR / "data"
PLOTS = FIG_DIR / "plots"

OUT_SIGNAL_PDF = PLOTS / "p3_counterexample_signal.pdf"
OUT_SIGNAL_PNG = PLOTS / "p3_counterexample_signal.png"
OUT_RATE_PDF = PLOTS / "p3_counterexample_decay_rate.pdf"
OUT_RATE_PNG = PLOTS / "p3_counterexample_decay_rate.png"

CASES = [
    {
        "name": "generic",
        "label": r"generic, $\lambda=1$",
        "csv": DATA / "generic_lambda_1/lambda_1p0000000000/a00_timeseries.csv",
        "color": "C0",
    },
    {
        "name": "non-generic",
        "label": r"non-generic, $\lambda=7.5460\times10^{-4}$",
        "csv": DATA / "tuned_bisection/lambda_0p0007546000/a00_timeseries.csv",
        "color": "C3",
    },
]

FIT_MIN = 6.8
FIT_MAX = 7.0
PLOT_MIN = 3.8
PLOT_MAX = 6.5
RATE_PLOT_MAX = 6.5


def read_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    tau: list[float] = []
    a00: list[float] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            tau.append(float(row["tau"]))
            a00.append(float(row["a00"]))
    return np.asarray(tau), np.asarray(a00)


def moving_average(y: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return y
    kernel = np.ones(width) / width
    return np.convolve(y, kernel, mode="same")


def fit_decay(tau: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    mask = (tau >= FIT_MIN) & (tau <= FIT_MAX) & np.isfinite(y)
    slope, intercept = np.polyfit(tau[mask], np.log(np.abs(y[mask])), 1)
    return -float(slope), float(intercept)


def local_decay(tau: np.ndarray, y: np.ndarray) -> np.ndarray:
    logy = moving_average(np.log(np.abs(y) + 1e-300), 5)
    q = -np.gradient(logy, tau, edge_order=2)
    q[:3] = np.nan
    q[-3:] = np.nan
    return q


def load_cases() -> list[dict]:
    loaded = []
    for case in CASES:
        tau, a00 = read_table(case["csv"])
        q_fit, intercept = fit_decay(tau, a00)
        loaded.append({**case, "tau": tau, "a00": a00, "q_fit": q_fit, "intercept": intercept})
    return loaded


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def decorate_fit_window(ax) -> None:
    ax.set_xlim(PLOT_MIN, PLOT_MAX)
    ax.grid(True, color="0.88", lw=0.6)


def plot_signal(cases: list[dict]) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.9, 3.3), constrained_layout=True)
    for case in cases:
        tau = case["tau"]
        a00 = case["a00"]
        mask = (tau >= PLOT_MIN) & (tau <= PLOT_MAX)
        color = case["color"]
        ax.semilogy(
            tau[mask],
            np.abs(a00[mask]),
            color=color,
            lw=1.9,
            label=case["label"],
        )
        fit_line = np.exp(case["intercept"] - case["q_fit"] * tau[mask])
        ax.semilogy(
            tau[mask],
            fit_line,
            color=color,
            ls="--",
            lw=1.2,
            label=rf"{case['name']} fit $q={case['q_fit']:.3f}$",
        )
    decorate_fit_window(ax)
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$|a_{00}(\tau,\rho=1)|$")
    ax.legend(loc="lower left", frameon=False)
    fig.savefig(OUT_SIGNAL_PDF)
    fig.savefig(OUT_SIGNAL_PNG, dpi=220)


def plot_decay_rate(cases: list[dict]) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.9, 3.3), constrained_layout=True)
    for case in cases:
        tau = case["tau"]
        a00 = case["a00"]
        mask = (tau >= PLOT_MIN) & (tau <= RATE_PLOT_MAX)
        q = local_decay(tau, a00)
        ax.plot(
            tau[mask],
            q[mask],
            color=case["color"],
            lw=1.8,
            label=rf"{case['label']}, fit $q={case['q_fit']:.3f}$",
        )
    ax.axhline(1, color="0.15", ls="--", lw=1.1, label=r"$q=1$")
    ax.axhline(2, color="0.15", ls=":", lw=1.4, label=r"$q=2$")
    decorate_fit_window(ax)
    ax.set_xlim(PLOT_MIN, RATE_PLOT_MAX)
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$q_{\rm loc}$")
    ax.set_ylim(0.75, 2.25)
    ax.legend(loc="center right", frameon=False)
    fig.savefig(OUT_RATE_PDF)
    fig.savefig(OUT_RATE_PNG, dpi=220)


def main() -> None:
    setup_style()
    cases = load_cases()
    plot_signal(cases)
    plot_decay_rate(cases)
    print(OUT_SIGNAL_PDF)
    print(OUT_SIGNAL_PNG)
    print(OUT_RATE_PDF)
    print(OUT_RATE_PNG)


if __name__ == "__main__":
    main()
