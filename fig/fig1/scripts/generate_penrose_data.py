#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

STATIONARY_SCRI_STEP = 0.94 / 27
STATIONARY_SCRI_POSITIONS = 0.5 + STATIONARY_SCRI_STEP * np.arange(-13, 15)
STATIONARY_OFFSETS = np.tan(np.pi * (STATIONARY_SCRI_POSITIONS - 0.5))

HOMOTHETIC_OFFSETS = np.tan(np.linspace(0.0, np.pi / 2, 21, endpoint=False))


def penrose_coords(r: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R = (np.arctan(t + r) - np.arctan(t - r)) / np.pi
    T = (np.arctan(t + r) + np.arctan(t - r)) / np.pi
    return R, T


def write_family(name: str) -> None:
    r = np.tan(np.linspace(0, np.pi / 2, 100))[:-1]
    if name == "stationary":
        t_values = STATIONARY_OFFSETS
    elif name == "homothetic":
        t_values = HOMOTHETIC_OFFSETS
    else:
        raise ValueError(name)
    data = np.empty((len(r), 2 * len(t_values)))

    for i, t_value in enumerate(t_values):
        if name == "homothetic":
            t_slice = np.sqrt(t_value**2 + r**2) + t_value
        elif name == "stationary":
            t_slice = t_value + np.sqrt(1.0 + r**2)
        R, T = penrose_coords(r, t_slice)
        data[:, 2 * i] = R
        data[:, 2 * i + 1] = T

    headers = [f"{axis}_{line}" for line in range(len(t_values)) for axis in ("R", "T")]
    DATA.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        DATA / f"{name}.csv",
        data,
        delimiter=",",
        header=",".join(headers),
        comments="",
        fmt="%f",
    )


def main() -> int:
    write_family("stationary")
    write_family("homothetic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
