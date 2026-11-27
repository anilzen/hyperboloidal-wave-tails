from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIG_DIR = Path(__file__).resolve().parents[1]
NONLINEAR_RUN = FIG_DIR / "data/noncompact_scri_tail_survey_sigma0p75_nr64_A10_tau8p1_dt002"
P7_RUN = FIG_DIR / "data/noncompact_scri_tail_survey_sigma0p75_nr64_A10_p7_tau8p1_dt002"
LINEAR_RUN = FIG_DIR / "data/linear_noncompact_A10"
OUT_PREFIX = FIG_DIR / "plots/noncompact_scri_tail_survey_by_ell_sigma0p75_nr64_A10_tau8p1_dt002"

FIT_MIN = 5.0
FIT_MAX = 8.0
RATE_MAX = 7.92


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def read_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def fit_exponential(times: np.ndarray, values: np.ndarray, fit_min: float, fit_max: float) -> float:
    mask = (
        np.isfinite(times)
        & np.isfinite(values)
        & (times >= fit_min)
        & (times <= fit_max)
        & (np.abs(values) > 1e-300)
    )
    if np.count_nonzero(mask) < 3:
        return np.nan
    slope, _ = np.polyfit(times[mask], np.log(np.abs(values[mask])), 1)
    return -float(slope)


def load_case(run_dir: Path, case: str, ell: int, label: str, color: str, linestyle: str = "-") -> dict:
    case_dir = run_dir / case
    raw = load_npz(case_dir / "raw_ylm.npz")
    processed = load_npz(case_dir / "processed_rates.npz")
    cfg = read_json(case_dir / "config.json")
    radii = np.asarray(raw["radii"], dtype=float)
    scri_idx = int(np.argmin(np.abs(radii - 1.0)))
    times = np.asarray(raw["times"], dtype=float)
    signal = np.asarray(raw["Al"], dtype=float)[:, scri_idx, ell]
    rate = np.asarray(processed["q_Al"], dtype=float)[:, scri_idx, ell]
    stat_mask = (times >= FIT_MIN) & (times <= RATE_MAX) & np.isfinite(rate)
    return {
        "case": case,
        "case_dir": case_dir,
        "ell": ell,
        "label": label,
        "color": color,
        "linestyle": linestyle,
        "times": times,
        "signal": signal,
        "rate": rate,
        "q_median": float(np.nanmedian(rate[stat_mask])) if np.any(stat_mask) else np.nan,
        "q_fit": fit_exponential(times, signal, FIT_MIN, RATE_MAX),
        "config": cfg,
    }


def payloads_for_ell(ell: int) -> list[dict]:
    return [
        load_case(NONLINEAR_RUN, f"p3_l{ell}", ell, r"$p=3$", "C0"),
        load_case(NONLINEAR_RUN, f"p5_l{ell}", ell, r"$p=5$", "C1"),
        load_case(P7_RUN, f"p7_l{ell}", ell, r"$p=7$", "C3"),
        load_case(LINEAR_RUN, f"p3_l{ell}", ell, r"$p=0$ (linear)", "0.05", "--"),
    ]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.5,
            "legend.fontsize": 7.6,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def write_summary(path: Path, all_payloads: list[dict]) -> None:
    rows = []
    for payload in all_payloads:
        cfg = payload["config"]
        rows.append(
            {
                "ell": payload["ell"],
                "label": payload["label"].replace("$", ""),
                "case_dir": str(payload["case_dir"].relative_to(FIG_DIR)),
                "q_expected": payload["ell"] + 1,
                "q_median": payload["q_median"],
                "q_fit": payload["q_fit"],
                "fit_min": FIT_MIN,
                "fit_max_for_rates": RATE_MAX,
                "tau_final": cfg["t_end"],
                "Nr": cfg["Nr"],
                "Ntheta": cfg["Ntheta"],
                "Nphi": cfg["Nphi"],
                "dt": cfg["dt_sim"],
                "A": cfg["amplitude"],
                "sigma": cfg["sigma"],
            }
        )
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.65), sharex=True, constrained_layout=True)
    all_payloads: list[dict] = []
    for ell, ax in enumerate(axes):
        payloads = payloads_for_ell(ell)
        all_payloads.extend(payloads)
        q_ref = ell + 1
        y_min, y_max = q_ref - 0.42, q_ref + 0.42
        for payload in payloads:
            times = payload["times"]
            rate = payload["rate"].copy()
            signal = np.abs(payload["signal"])
            rate[(signal < 1e-13) | (rate < y_min) | (rate > y_max)] = np.nan
            mask = (times >= 1.0) & (times <= RATE_MAX)
            ax.plot(
                times[mask],
                rate[mask],
                lw=1.75 if "linear" in payload["label"] else 1.3,
                color=payload["color"],
                ls=payload["linestyle"],
                label=payload["label"],
            )
        ax.axhline(q_ref, color="0.25", ls=":", lw=1.0)
        ax.axvspan(FIT_MIN, FIT_MAX, color="0.92", zorder=-10)
        ax.set_title(rf"$\ell={ell}$")
        ax.set_xlim(1.0, FIT_MAX)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks([2.0, 4.0, 6.0, 8.0])
        ax.grid(True, color="0.88", lw=0.6)
        ax.text(
            0.05,
            0.08,
            rf"$q=\ell+1={q_ref}$",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "0.82", "alpha": 0.9},
        )
    axes[0].set_ylabel(r"$q_{\rm loc}(\mathscr{I}^{+})$")
    for ax in axes:
        ax.set_xlabel(r"$\tau$")
    axes[0].legend(frameon=False, loc="upper right")

    pdf = OUT_PREFIX.with_suffix(".pdf")
    png = OUT_PREFIX.with_suffix(".png")
    csv_path = OUT_PREFIX.with_suffix(".csv")
    fig.savefig(pdf)
    fig.savefig(png)
    write_summary(csv_path, all_payloads)
    print(pdf)
    print(png)
    print(csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
