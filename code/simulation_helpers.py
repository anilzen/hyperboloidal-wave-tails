"""Wave equation helpers on the unit ball."""

import os
import pickle
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from math import factorial
from typing import Callable, Iterable, Literal

import dedalus.public as d3
import matplotlib.pyplot as plt
import numpy as np
from mpi4py import MPI
from scipy.special import lpmv

CoordinateSystem = Literal["homothetic", "hyperboloid"]
DealiasSpec = float | tuple[float, float, float]


def _positive(name: str, x: float) -> None:
    if x <= 0:
        raise ValueError(f"{name} must be > 0")


def _nonnegative(name: str, x: float) -> None:
    if x < 0:
        raise ValueError(f"{name} must be >= 0")


def _positive_int(name: str, x: int, *, min_value: int = 1) -> None:
    if not isinstance(x, (int, np.integer)) or isinstance(x, bool) or int(x) < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}")


def _normalize_dealias(dealias: DealiasSpec) -> tuple[float, float, float]:
    if isinstance(dealias, (int, float, np.integer, np.floating)) and not isinstance(
        dealias, bool
    ):
        value = float(dealias)
        _positive("dealias", value)
        return (value, value, value)

    try:
        values = tuple(float(x) for x in dealias)
    except TypeError as exc:
        raise ValueError("dealias must be a positive number or a length-3 iterable") from exc

    if len(values) != 3:
        raise ValueError("dealias must have exactly 3 entries: (phi, theta, r)")

    for axis, value in zip(("phi", "theta", "r"), values):
        _positive(f"dealias[{axis}]", value)
    return values


def _same_time(a: float, b: float, tol: float = 1e-14) -> bool:
    return abs(float(a) - float(b)) <= tol


def _copy_at_scale(field, scale: float) -> np.ndarray:
    old = field.scales
    field.change_scales(scale)
    try:
        return np.array(field["g"], copy=True)
    finally:
        field.change_scales(old)


def _trap_weights(x: np.ndarray) -> np.ndarray:
    if x.ndim != 1 or x.size < 2:
        raise ValueError("radial grid must be 1D with at least 2 points")
    w = np.empty_like(x)
    w[0] = 0.5 * (x[1] - x[0])
    w[1:-1] = 0.5 * (x[2:] - x[:-2])
    w[-1] = 0.5 * (x[-1] - x[-2])
    return w


def _theta_weights(ball, dist, ntheta_local: int, scale: float) -> np.ndarray:
    raw = np.asarray(ball.surface.local_colatitude_weights(dist, scale=scale))
    axes = [ax for ax, n in enumerate(raw.shape) if n == ntheta_local]
    if len(axes) == 1:
        sl = [0] * raw.ndim
        sl[axes[0]] = slice(None)
        w = np.asarray(raw[tuple(sl)]).squeeze()
    else:
        w = np.squeeze(raw)
    w = np.asarray(w, dtype=float).reshape(-1)
    if w.size != ntheta_local:
        raise ValueError(f"unexpected theta-weight shape: {w.shape}, expected ({ntheta_local},)")
    return w


def _make_r_vec(dist, coords, ball, r):
    r_vec = dist.VectorField(coords, name="r_vec", bases=ball.radial_basis)
    r_vec["g"] = 0.0
    r_vec["g"][2] = r
    return r_vec


def _normalize_m(m: int) -> int:
    if not isinstance(m, (int, np.integer)) or isinstance(m, bool):
        raise ValueError("m must be an integer")
    return int(m)


def _real_mode_list(lmax: int) -> list[tuple[int, int]]:
    return [(ell, m) for ell in range(lmax + 1) for m in range(-ell, ell + 1)]


def _real_sph_harm(ell: int, m: int, phi, theta) -> np.ndarray:
    m = _normalize_m(m)
    abs_m = abs(m)
    if ell < 0:
        raise ValueError("ell must be >= 0")
    if abs_m > ell:
        raise ValueError("require |m| <= ell for real spherical harmonics")

    x = np.cos(theta)
    norm = np.sqrt(
        ((2 * ell + 1) / (4 * np.pi)) * factorial(ell - abs_m) / factorial(ell + abs_m)
    )
    y = norm * lpmv(abs_m, ell, x)
    if m > 0:
        y = np.sqrt(2.0) * y * np.cos(abs_m * phi)
    elif m < 0:
        y = np.sqrt(2.0) * y * np.sin(abs_m * phi)
    return np.asarray(y, dtype=float)


def _counter_example_angular(phi, theta, *, kappa: float, lam: float) -> np.ndarray:
    """
    Nongeneric three-mode real-basis profile

        Y_21 + kappa * Y_2,-1 + lam * Y_22

    using this code's real spherical-harmonic convention.
    """
    return (
        _real_sph_harm(2, 1, phi, theta)
        + float(kappa) * _real_sph_harm(2, -1, phi, theta)
        + float(lam) * _real_sph_harm(2, 2, phi, theta)
    )


def _axisym_p3_tuning_angular(phi, theta, lam: float) -> np.ndarray:
    """
    Axisymmetric p=3 tuning profile

        Y_20 + lam * Y_00

    in the signed real spherical-harmonic basis.
    """
    return _real_sph_harm(2, 0, phi, theta) + float(lam) * _real_sph_harm(0, 0, phi, theta)


def _rinne_p5_l2_profile(
    phi,
    theta,
    r,
    *,
    lam: float,
    r0: float,
    sigma: float,
    normalize_angular: bool = False,
):
    """
    Rinne p=5, l=2 tuning profile in Cartesian ball coordinates.

    The returned pair is ``(u0, r*d_r u0)`` without the overall amplitude:

        u0 = P(r) [sqrt(15/(8*pi)) (x^2-y^2)
                  - lam sqrt(15/(2*pi)) x z]

    where P(r) = (1-r^2)^4 exp(-((r-r0)/sigma)^2).
    """
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)

    c22 = np.sqrt(15.0 / (8.0 * np.pi))
    c21 = np.sqrt(15.0 / (2.0 * np.pi))
    angular_cartesian = c22 * (x * x - y * y) - float(lam) * c21 * x * z
    if normalize_angular:
        angular_cartesian = angular_cartesian / np.sqrt(1.0 + float(lam) ** 2)

    one_minus_r2 = 1.0 - r * r
    gaussian = np.exp(-((r - r0) / sigma) ** 2)
    radial = (one_minus_r2**4) * gaussian
    radial_prime = (
        -8.0 * r * (one_minus_r2**3) * gaussian
        - (2.0 * (r - r0) / (sigma * sigma)) * radial
    )

    u0 = radial * angular_cartesian
    dr_u0 = r * radial_prime * angular_cartesian + 2.0 * radial * angular_cartesian
    return u0, dr_u0


def _monomial_expr(symbol: str, power: int) -> str:
    if power < 1:
        raise ValueError("power must be >= 1")
    return "*".join([symbol] * power)


def _finalize_solver(problem, *, solver_ncc_cutoff, solver_entry_cutoff, solver_max_ncc_terms):
    return problem.build_solver(
        d3.RK443,
        ncc_cutoff=solver_ncc_cutoff,
        entry_cutoff=solver_entry_cutoff,
        max_ncc_terms=solver_max_ncc_terms,
    )


@dataclass
class SimulationConfig:
    # Resolution
    Nphi: int = 12
    Ntheta: int = 9
    Nr: int = 96

    # Initial data
    init_type: Literal[
        "lm",
        "lm-scri-taper",
        "lm-compact-bump",
        "gaussian",
        "counter-example",
        "axisym-counter-example",
        "rinne-p5-l2",
    ] = "lm"
    amplitude: float = 1.0
    ell_init: int = 2
    m_init: int = 2  # Signed real-basis convention: m>0 cosine, m<0 sine.
    r0: float = 0.35
    sigma: float = 0.08
    scri_taper_power: int = 4
    counter_example_kappa: float = 0.5
    counter_example_lambda: float = np.sqrt(5.0 / 8.0)  # ``lambda`` is reserved in Python.
    tuning_lambda: float = -0.20987726
    rinne_lambda: float = np.sqrt(2.0)
    rinne_normalize_angular: bool = False
    gauss_center: tuple[float, float, float] = (0.0, 0.0, 0.35)
    gauss_sigma: float = 0.08

    # Integrator
    t_end: float = 1.0
    dt_sim: float = 0.1
    dealias: DealiasSpec = (3.0 / 2.0, 3.0 / 2.0, 3.0 / 2.0)
    nonlinear_power: int | None = None
    nonlinear_sign: float = 1.0  # +1 focusing: Box(phi)+phi^p=0; -1 defocusing.
    solver_ncc_cutoff: float = 1e-6
    solver_entry_cutoff: float = 1e-12
    solver_max_ncc_terms: int | None = None
    return_coefficients: bool = False
    blowup_abs_threshold: float | None = None
    blowup_check_every: int = 20

    # Optional history output
    return_history: bool = False
    save_every: int = 1
    output_scale: float = 1.0

    # Diagnostics controls
    diag_scale: float = 1.0
    diag_extract_radii: tuple[float, ...] = (1.0,)
    diag_lmax: int = 8
    diag_extract_every: int = 1
    diag_energy_every: int = 1

    # Optional HDF5 output
    diag_write_h5: bool = False
    diag_h5_dir: str = "viz3d"
    diag_h5_sim_dt: float = 0.05
    diag_h5_max_writes: int = 200
    diag_h5_scales: float = 1.0

    def validate(self) -> None:
        _positive_int("Nphi", self.Nphi)
        _positive_int("Ntheta", self.Ntheta)
        _positive_int("Nr", self.Nr, min_value=2)
        _positive_int("save_every", self.save_every)
        _positive_int("diag_extract_every", self.diag_extract_every)
        _positive_int("diag_energy_every", self.diag_energy_every)
        _positive_int("diag_lmax", self.diag_lmax, min_value=0)

        if self.t_end < 0:
            raise ValueError("t_end must be >= 0")
        _positive("dt_sim", self.dt_sim)
        self.dealias = _normalize_dealias(self.dealias)
        _positive("output_scale", self.output_scale)
        _positive("diag_scale", self.diag_scale)
        _nonnegative("solver_ncc_cutoff", self.solver_ncc_cutoff)
        _nonnegative("solver_entry_cutoff", self.solver_entry_cutoff)
        if self.solver_max_ncc_terms is not None:
            _positive_int("solver_max_ncc_terms", self.solver_max_ncc_terms, min_value=1)
        if self.blowup_abs_threshold is not None:
            _positive("blowup_abs_threshold", self.blowup_abs_threshold)
            _positive_int("blowup_check_every", self.blowup_check_every)
        if self.nonlinear_power is not None:
            _positive_int("nonlinear_power", self.nonlinear_power, min_value=3)
            if self.nonlinear_power not in (3, 5, 7):
                raise ValueError("nonlinear_power must be one of 3, 5, or 7")
        self.nonlinear_sign = float(self.nonlinear_sign)
        if self.nonlinear_sign not in (-1.0, 1.0):
            raise ValueError("nonlinear_sign must be +1 for focusing or -1 for defocusing")

        if self.init_type not in (
            "lm",
            "lm-scri-taper",
            "lm-compact-bump",
            "gaussian",
            "counter-example",
            "axisym-counter-example",
            "rinne-p5-l2",
        ):
            raise ValueError(
                "init_type must be 'lm', 'lm-scri-taper', 'lm-compact-bump', "
                "'gaussian', 'counter-example', 'axisym-counter-example', or "
                "'rinne-p5-l2'"
            )
        if len(self.gauss_center) != 3:
            raise ValueError("gauss_center must contain 3 values")

        if self.init_type in ("lm", "lm-scri-taper", "lm-compact-bump"):
            _positive_int("ell_init", self.ell_init, min_value=0)
            if abs(_normalize_m(self.m_init)) > self.ell_init:
                raise ValueError("require |m_init| <= ell_init")
            _positive("sigma", self.sigma)
            if self.init_type == "lm-scri-taper":
                _positive_int("scri_taper_power", self.scri_taper_power, min_value=1)
            if self.init_type == "lm-compact-bump":
                if not 0.0 < self.r0 < 1.0:
                    raise ValueError("r0 must be in (0, 1) for lm-compact-bump")
        elif self.init_type == "counter-example":
            _positive("sigma", self.sigma)
            if not np.isfinite(self.counter_example_kappa):
                raise ValueError("counter_example_kappa must be finite")
            if not np.isfinite(self.counter_example_lambda):
                raise ValueError("counter_example_lambda must be finite")
        elif self.init_type == "axisym-counter-example":
            _positive("sigma", self.sigma)
            if not np.isfinite(self.tuning_lambda):
                raise ValueError("tuning_lambda must be finite")
        elif self.init_type == "rinne-p5-l2":
            _positive("sigma", self.sigma)
            if not np.isfinite(self.rinne_lambda):
                raise ValueError("rinne_lambda must be finite")
            if not isinstance(self.rinne_normalize_angular, bool):
                raise ValueError("rinne_normalize_angular must be a bool")
        else:
            _positive("gauss_sigma", self.gauss_sigma)

        if len(self.diag_extract_radii) == 0:
            raise ValueError("diag_extract_radii must not be empty")
        if any((r < 0) or (r > 1) for r in self.diag_extract_radii):
            raise ValueError("diag_extract_radii must be in [0,1] for the unit ball")

        if self.diag_write_h5:
            _positive("diag_h5_sim_dt", self.diag_h5_sim_dt)
            _positive_int("diag_h5_max_writes", self.diag_h5_max_writes)
            _positive("diag_h5_scales", self.diag_h5_scales)


def _apply_initial_data(cfg: SimulationConfig, phi, theta, r, u, v, w=None) -> None:
    if w is not None:
        w["g"] = 0.0

    if cfg.init_type == "lm":
        radial_profile = np.exp(-((r - cfg.r0) / cfg.sigma) ** 2)
        ang = _real_sph_harm(cfg.ell_init, cfg.m_init, phi, theta)
        u["g"] = 0.0
        v["g"] = cfg.amplitude * (r**cfg.ell_init) * radial_profile * ang
        return

    if cfg.init_type == "lm-scri-taper":
        radial_profile = (1.0 - r * r) ** cfg.scri_taper_power
        radial_profile *= np.exp(-((r - cfg.r0) / cfg.sigma) ** 2)
        ang = _real_sph_harm(cfg.ell_init, cfg.m_init, phi, theta)
        u["g"] = 0.0
        v["g"] = cfg.amplitude * (r**cfg.ell_init) * radial_profile * ang
        return

    if cfg.init_type == "lm-compact-bump":
        x = (r - cfg.r0) / cfg.sigma
        radial_profile = np.zeros_like(r, dtype=float)
        mask = np.abs(x) < 1.0
        radial_profile[mask] = np.exp(1.0 - 1.0 / (1.0 - x[mask] * x[mask]))
        ang = _real_sph_harm(cfg.ell_init, cfg.m_init, phi, theta)
        u["g"] = 0.0
        v["g"] = cfg.amplitude * (r**cfg.ell_init) * radial_profile * ang
        return

    if cfg.init_type == "counter-example":
        radial_profile = np.exp(-((r - cfg.r0) / cfg.sigma) ** 2)
        ang = _counter_example_angular(
            phi,
            theta,
            kappa=cfg.counter_example_kappa,
            lam=cfg.counter_example_lambda,
        )
        u["g"] = 0.0
        # Both pieces are l=2, so the regularity factor at the origin is r^2.
        v["g"] = cfg.amplitude * (r**2) * radial_profile * ang
        return

    if cfg.init_type == "axisym-counter-example":
        radial_profile = np.exp(-((r - cfg.r0) / cfg.sigma) ** 2)
        ang = _axisym_p3_tuning_angular(phi, theta, cfg.tuning_lambda)
        u["g"] = 0.0
        # The mixed l=0/l=2 profile uses a common r^4 factor for exact smoothness at r=0.
        v["g"] = cfg.amplitude * (r**4) * radial_profile * ang
        return

    if cfg.init_type == "rinne-p5-l2":
        u0, dr_u0 = _rinne_p5_l2_profile(
            phi,
            theta,
            r,
            lam=cfg.rinne_lambda,
            r0=cfg.r0,
            sigma=cfg.sigma,
            normalize_angular=cfg.rinne_normalize_angular,
        )
        u["g"] = cfg.amplitude * u0
        v["g"] = 0.0
        if w is not None:
            w["g"] = cfg.amplitude * dr_u0
        return

    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    x0, y0, z0 = cfg.gauss_center
    d2 = (x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2
    u["g"] = 0.0
    v["g"] = cfg.amplitude * np.exp(-d2 / (2.0 * cfg.gauss_sigma**2))


def _build_homothetic_solver(
    dist,
    coords,
    ball,
    r,
    u,
    v,
    w,
    nonlinear_power,
    nonlinear_sign,
    *,
    solver_ncc_cutoff,
    solver_entry_cutoff,
    solver_max_ncc_terms,
):
    r_vec = _make_r_vec(dist, coords, ball, r)

    def dr(A):
        return r_vec @ d3.Gradient(A)

    lap_u = d3.Laplacian(u)
    exp = np.exp
    Ncoef = dist.Field(name="Ncoef", bases=ball.radial_basis)
    if nonlinear_power is None:
        Ncoef["g"] = 0.0
        rhs = "0"
    else:
        # In homothetic coordinates, Omega = ((1-r^2)/2) * exp(-tau).
        # The linear part below is the exact rewrite of
        # (1-r^2) u_rr + (2/r - 4r) u_r + r^-2 Delta_S2(u)
        # as lap_u - dr(w) - 3*w with w = r*u_r.
        Ncoef["g"] = ((1.0 - r**2) / 2.0) ** (nonlinear_power - 3)
        rhs = f"Nsign*Ncoef*{_monomial_expr('u', nonlinear_power)}"
        if nonlinear_power > 3:
            rhs = f"exp(-{nonlinear_power - 3}*t) * {rhs}"

    ns = dict(globals())
    ns.update(locals())
    ns["Nsign"] = float(nonlinear_sign)
    problem = d3.IVP([u, v, w], namespace=ns)
    problem.namespace["t"] = problem.time
    problem.add_equation("dt(u) - v = 0")
    problem.add_equation("w - dr(u) = 0")
    problem.add_equation(
        f"dt(v) + 2*dr(v) - lap_u + dr(w) + 3*w + 3*v + 2*u = {rhs}"
    )
    return _finalize_solver(
        problem,
        solver_ncc_cutoff=solver_ncc_cutoff,
        solver_entry_cutoff=solver_entry_cutoff,
        solver_max_ncc_terms=solver_max_ncc_terms,
    )


def _build_hyperboloid_solver(
    dist,
    coords,
    ball,
    r,
    u,
    v,
    w,
    nonlinear_power,
    nonlinear_sign,
    *,
    solver_ncc_cutoff,
    solver_entry_cutoff,
    solver_max_ncc_terms,
):
    r_vec = _make_r_vec(dist, coords, ball, r)

    def dr(A):
        return r_vec @ d3.Gradient(A)

    lap_u = d3.Laplacian(u)

    Dcoef = dist.Field(name="Dcoef", bases=ball.radial_basis)
    Acoef = dist.Field(name="Acoef", bases=ball.radial_basis)
    Bcoef = dist.Field(name="Bcoef", bases=ball.radial_basis)
    Ccoef = dist.Field(name="Ccoef", bases=ball.radial_basis)
    Ncoef = dist.Field(name="Ncoef", bases=ball.radial_basis)

    r2 = r * r
    onepr2 = 1 + r2
    Omega = (1.0 - r2) / 2.0
    Dcoef["g"] = (onepr2 * onepr2) / 4
    Acoef["g"] = (r2 + 3) / onepr2
    Bcoef["g"] = (7 + 2 * r2 - r2 * r2) / (2 * onepr2)
    Ccoef["g"] = ((1 - r2) * (3 + r2)) / (2 * onepr2)
    if nonlinear_power is None:
        Ncoef["g"] = 0.0
        rhs = "0"
    else:
        Ncoef["g"] = ((onepr2 * onepr2) / 4.0) * (Omega ** (nonlinear_power - 3))
        rhs = f"Nsign*Ncoef*{_monomial_expr('u', nonlinear_power)}"

    ns = dict(globals())
    ns.update(locals())
    ns["Nsign"] = float(nonlinear_sign)
    problem = d3.IVP([u, v, w], namespace=ns)
    problem.add_equation("dt(u) - v = 0")
    problem.add_equation("w - dr(u) = 0")
    problem.add_equation(
        "dt(v) + 2*dr(v)"
        " - Dcoef*lap_u + dr(w) - w"
        " + Acoef*v + Bcoef*w + Ccoef*u"
        f" = {rhs}"
    )
    return _finalize_solver(
        problem,
        solver_ncc_cutoff=solver_ncc_cutoff,
        solver_entry_cutoff=solver_entry_cutoff,
        solver_max_ncc_terms=solver_max_ncc_terms,
    )


def _resolve_builder(coordinate_system: CoordinateSystem) -> Callable:
    builders = {
        "homothetic": _build_homothetic_solver,
        "hyperboloid": _build_hyperboloid_solver,
    }
    try:
        return builders[coordinate_system]
    except KeyError as exc:
        raise ValueError("coordinate_system must be homothetic|hyperboloid") from exc


def run_simulation(
    cfg: SimulationConfig,
    coordinate_system: CoordinateSystem = "homothetic",
    *,
    diagnostics: bool = False,
):
    """Run one simulation. Returns final field and optional diagnostics."""
    cfg.validate()
    builder = _resolve_builder(coordinate_system)

    coords = d3.SphericalCoordinates("phi", "theta", "r")
    dist = d3.Distributor(coords, dtype=np.float64, mesh=None)
    ball = d3.BallBasis(
        coords,
        shape=(cfg.Nphi, cfg.Ntheta, cfg.Nr),
        radius=1,
        dealias=cfg.dealias,
        dtype=np.float64,
    )
    phi, theta, r = dist.local_grids(ball)
    nonlinear_power = None if cfg.nonlinear_power is None else int(cfg.nonlinear_power)
    nonlinear_sign = float(cfg.nonlinear_sign)

    u = dist.Field(name="u", bases=ball)
    v = dist.Field(name="v", bases=ball)
    w = dist.Field(name="w", bases=ball)
    solver = builder(
        dist=dist,
        coords=coords,
        ball=ball,
        r=r,
        u=u,
        v=v,
        w=w,
        nonlinear_power=nonlinear_power,
        nonlinear_sign=nonlinear_sign,
        solver_ncc_cutoff=cfg.solver_ncc_cutoff,
        solver_entry_cutoff=cfg.solver_entry_cutoff,
        solver_max_ncc_terms=cfg.solver_max_ncc_terms,
    )
    solver.stop_sim_time = cfg.t_end

    _apply_initial_data(cfg, phi, theta, r, u, v, w)

    phi_out, theta_out, r_out = dist.local_grids(ball, scales=cfg.output_scale)
    theta_1d = np.asarray(theta_out[0, :, 0]).reshape(-1)
    j_theta = int(np.argmin(np.abs(theta_1d - np.pi / 2)))

    times: list[float] = []
    u_eq: list[np.ndarray] = []

    def sample_state() -> None:
        times.append(float(solver.sim_time))
        u_eq.append(_copy_at_scale(u, cfg.output_scale)[:, j_theta, :])

    if cfg.return_history:
        sample_state()

    # Diagnostics setup
    energy_times: list[float] = []
    energy_vals: list[float] = []
    flux_vals: list[float] = []
    ylm_times: list[float] = []
    ylm_vals: list[np.ndarray] = []
    mode_list: list[tuple[int, int]] = []
    extract_radii = np.asarray(cfg.diag_extract_radii, dtype=float)

    if diagnostics:
        if cfg.diag_write_h5:
            viz = solver.evaluator.add_file_handler(
                cfg.diag_h5_dir, sim_dt=cfg.diag_h5_sim_dt, max_writes=cfg.diag_h5_max_writes
            )
            viz.add_task(u, name="u", layout="g", scales=cfg.diag_h5_scales)
            viz.add_task(v, name="v", layout="g", scales=cfg.diag_h5_scales)
            viz.add_task(w, name="w", layout="g", scales=cfg.diag_h5_scales)

        phi_diag, theta_diag, r_diag = dist.local_grids(ball, scales=cfg.diag_scale)
        nphi_local = phi_diag.shape[0]
        ntheta_local = theta_diag.shape[1]
        phi1 = np.asarray(phi_diag[:, 0, 0]).reshape(-1)
        theta1 = np.asarray(theta_diag[0, :, 0]).reshape(-1)
        dphi = (
            float(np.mean(np.diff(phi1)))
            if phi1.size > 1
            else 2 * np.pi / max(int(round(cfg.Nphi * cfg.diag_scale)), 1)
        )
        w_theta = _theta_weights(ball, dist, ntheta_local, cfg.diag_scale)
        nr_local = r_diag.shape[2]
        r1 = np.array(r_diag[0, 0, :], copy=True)
        w_r = np.asarray(ball.local_radial_weights(dist, scale=cfg.diag_scale)).reshape(-1)
        if w_r.size != nr_local:
            raise ValueError(f"unexpected radial-weight shape: {w_r.shape}, expected ({nr_local},)")
        r2 = r1 * r1
        L_energy = 0.5 * (1.0 + r2)
        potential_energy = (1.0 - r2) * (3.0 + r2) / (2.0 * (1.0 + r2) ** 2)
        omega_energy = 0.5 * (1.0 - r2)

        r_vec = _make_r_vec(dist, coords, ball, r)
        grad_u = d3.Gradient(u)
        w_def = r_vec @ grad_u
        grad_sq_op = grad_u @ grad_u

        def evaluated_grid(op) -> np.ndarray:
            field = op.evaluate()
            field.change_scales(cfg.diag_scale)
            return np.real(np.asarray(field["g"]).reshape(nphi_local, ntheta_local, nr_local))

        def energy() -> float:
            u_g = _copy_at_scale(u, cfg.diag_scale).reshape(nphi_local, ntheta_local, nr_local)
            v_g = _copy_at_scale(v, cfg.diag_scale).reshape(nphi_local, ntheta_local, nr_local)
            grad_sq_g = evaluated_grid(grad_sq_op)
            w_g = evaluated_grid(w_def)

            if coordinate_system == "homothetic":
                e_g = (
                    0.5 * v_g * v_g
                    + u_g * u_g
                    + 0.5 * grad_sq_g
                    - 0.5 * w_g * w_g
                )
                if nonlinear_power is not None:
                    e_g = e_g - nonlinear_sign * (
                        np.exp(-(nonlinear_power - 3) * solver.sim_time)
                        * (omega_energy[None, None, :] ** (nonlinear_power - 3))
                        * (u_g ** (nonlinear_power + 1))
                        / (nonlinear_power + 1)
                    )
            else:
                e_g = (
                    (v_g * v_g - w_g * w_g) / (1.0 + r2[None, None, :])
                    + 0.5 * L_energy[None, None, :] * grad_sq_g
                    + potential_energy[None, None, :] * u_g * u_g
                )
                if nonlinear_power is not None:
                    e_g = e_g - nonlinear_sign * (
                        L_energy[None, None, :]
                        * (omega_energy[None, None, :] ** (nonlinear_power - 3))
                        * (u_g ** (nonlinear_power + 1))
                        / (nonlinear_power + 1)
                    )

            local = dphi * np.sum(
                np.tensordot(e_g, w_r, axes=([2], [0])) * w_theta[None, :]
            )
            return float(dist.comm.allreduce(local, op=MPI.SUM))

        def flux() -> float:
            old = v.scales
            v.change_scales(cfg.diag_scale)
            try:
                vr = v(r=1).evaluate()
                vr.change_scales(cfg.diag_scale)
                g = np.real(np.asarray(vr["g"]).reshape(nphi_local, ntheta_local))
                local = dphi * np.sum((g * g) * w_theta[None, :])
                return float(dist.comm.allreduce(local, op=MPI.SUM))
            finally:
                v.change_scales(old)

        Lmax = cfg.diag_lmax
        mode_list = _real_mode_list(Lmax)
        n_modes = len(mode_list)
        phi2d, theta2d = np.meshgrid(phi1, theta1, indexing="ij")
        Ybasis = np.empty((n_modes, phi2d.size), dtype=float)
        for k, (l, m) in enumerate(mode_list):
            Ybasis[k, :] = _real_sph_harm(l, m, phi2d, theta2d).ravel()

        def ylm_at_radii() -> np.ndarray:
            old = u.scales
            u.change_scales(cfg.diag_scale)
            try:
                local = np.zeros((extract_radii.size, n_modes), dtype=float)
                for ir, rex in enumerate(extract_radii):
                    ur = u(r=rex).evaluate()
                    ur.change_scales(cfg.diag_scale)
                    ug = np.asarray(ur["g"]).squeeze()
                    if ug.size != phi2d.size:
                        raise ValueError(
                            f"Angular size mismatch: ug.size={ug.size} but expected {phi2d.size}"
                        )
                    ug = ug.reshape(nphi_local, ntheta_local)
                    local[ir, :] = dphi * (Ybasis @ (ug * w_theta[None, :]).ravel())
                global_arr = np.empty_like(local)
                dist.comm.Allreduce(local, global_arr, op=MPI.SUM)
                return global_arr
            finally:
                u.change_scales(old)

        def record_energy_flux() -> None:
            energy_times.append(float(solver.sim_time))
            energy_vals.append(energy())
            flux_vals.append(flux())

        def record_ylm() -> None:
            ylm_times.append(float(solver.sim_time))
            ylm_vals.append(ylm_at_radii())

        record_energy_flux()
        record_ylm()

    next_progress_time = 1
    is_root = dist.comm.rank == 0

    # Time stepping
    while solver.proceed:
        dt = min(cfg.dt_sim, cfg.t_end - solver.sim_time)
        if dt <= 0:
            break
        solver.step(dt)

        while next_progress_time <= cfg.t_end and solver.sim_time + 1e-14 >= next_progress_time:
            if is_root:
                print(f"sim_time = {next_progress_time}")
            next_progress_time += 1

        if cfg.return_history and (solver.iteration % cfg.save_every == 0):
            sample_state()

        if diagnostics:
            if solver.iteration % cfg.diag_energy_every == 0:
                energy_times.append(float(solver.sim_time))
                energy_vals.append(energy())
                flux_vals.append(flux())
            if solver.iteration % cfg.diag_extract_every == 0:
                ylm_times.append(float(solver.sim_time))
                ylm_vals.append(ylm_at_radii())

        if (
            cfg.blowup_abs_threshold is not None
            and solver.iteration % cfg.blowup_check_every == 0
        ):
            max_abs = max(
                float(np.nanmax(np.abs(_copy_at_scale(field, 1.0))))
                for field in (u, v, w)
            )
            if (not np.isfinite(max_abs)) or max_abs > cfg.blowup_abs_threshold:
                raise FloatingPointError(
                    "blow-up guard triggered at "
                    f"t={solver.sim_time:.16g}, iteration={solver.iteration}, "
                    f"max_abs={max_abs:.16g}, threshold={cfg.blowup_abs_threshold:.16g}"
                )

    result = {
        "coordinate_system": coordinate_system,
        "time": float(solver.sim_time),
        "phi": np.array(phi_out, copy=True),
        "theta": np.array(theta_out, copy=True),
        "r": np.array(r_out, copy=True),
        "u": _copy_at_scale(u, cfg.output_scale),
    }
    if cfg.return_coefficients:
        result["u_coeff"] = np.array(u["c"], copy=True)

    if cfg.return_history:
        if len(times) == 0 or not _same_time(times[-1], solver.sim_time):
            sample_state()
        result["times"] = np.asarray(times, dtype=float)
        result["u_eq"] = np.asarray(u_eq)
        result["theta_index"] = j_theta

    if diagnostics:
        if not _same_time(energy_times[-1], solver.sim_time):
            energy_times.append(float(solver.sim_time))
            energy_vals.append(energy())
            flux_vals.append(flux())
        if not _same_time(ylm_times[-1], solver.sim_time):
            ylm_times.append(float(solver.sim_time))
            ylm_vals.append(ylm_at_radii())

        alm = np.asarray(ylm_vals, dtype=float)
        Al = np.zeros((alm.shape[0], extract_radii.size, cfg.diag_lmax + 1), dtype=float)
        for l in range(cfg.diag_lmax + 1):
            idx = [k for k, (ll, _) in enumerate(mode_list) if ll == l]
            Al[:, :, l] = np.sqrt(np.sum(alm[:, :, idx] ** 2, axis=2))

        result["diagnostics"] = {
            "coordinate_system": coordinate_system,
            "nonlinear_power": nonlinear_power,
            "energy_times": np.asarray(energy_times, dtype=float),
            "energy": np.asarray(energy_vals, dtype=float),
            "flux": np.asarray(flux_vals, dtype=float),
            "ylm": {
                "coordinate_system": coordinate_system,
                "basis": "real_spherical_harmonics",
                "times": np.asarray(ylm_times, dtype=float),
                "radii": extract_radii.copy(),
                "mode_list": mode_list,
                "ell": np.asarray([l for l, _ in mode_list], dtype=int),
                "m": np.asarray([m for _, m in mode_list], dtype=int),
                "alm": alm,
                "Al": Al,
            },
        }

    return result


def cumulative_trapz(y, x):
    """Cumulative trapezoid integral: I[i] = int_{x[0]}^{x[i]} y(s) ds."""
    x = np.asarray(x)
    y = np.asarray(y)
    dx = np.diff(x)
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * dx)])


def _resolve_ylm_data(sol_or_ylm: dict) -> dict:
    required = {"times", "radii", "mode_list", "alm", "Al"}
    if not isinstance(sol_or_ylm, dict):
        raise TypeError("expected a simulation result dict or a diagnostics['ylm'] dict")
    if required.issubset(sol_or_ylm):
        return sol_or_ylm
    diag = sol_or_ylm.get("diagnostics")
    if isinstance(diag, dict) and "ylm" in diag and required.issubset(diag["ylm"]):
        return diag["ylm"]
    raise ValueError("input has no ylm diagnostics; run with diagnostics=True")


def _resolve_coordinate_system(sol_or_ylm: dict) -> CoordinateSystem:
    if not isinstance(sol_or_ylm, dict):
        raise TypeError("expected a simulation result dict or a diagnostics['ylm'] dict")

    coordinate_system = sol_or_ylm.get("coordinate_system")
    if coordinate_system in ("homothetic", "hyperboloid"):
        return coordinate_system

    diag = sol_or_ylm.get("diagnostics")
    if isinstance(diag, dict):
        coordinate_system = diag.get("coordinate_system")
        if coordinate_system in ("homothetic", "hyperboloid"):
            return coordinate_system
        ylm = diag.get("ylm")
        if isinstance(ylm, dict):
            coordinate_system = ylm.get("coordinate_system")
            if coordinate_system in ("homothetic", "hyperboloid"):
                return coordinate_system

    raise ValueError(
        "input has no coordinate_system metadata; pass a full simulation result or a ylm dict produced by run_simulation"
    )


def _resolve_radius_index(
    radii: np.ndarray,
    *,
    radius: float | None = None,
    radius_index: int = 0,
) -> tuple[int, float]:
    radii = np.asarray(radii, dtype=float)
    if radii.ndim != 1 or radii.size == 0:
        raise ValueError("radii must be a non-empty 1D array")
    if radius is not None:
        hits = np.where(np.isclose(radii, radius, rtol=1e-12, atol=1e-12))[0]
        if hits.size == 0:
            raise ValueError(f"radius={radius} not found in extracted radii {radii.tolist()}")
        radius_index = int(hits[0])
    elif not 0 <= radius_index < radii.size:
        raise IndexError(f"radius_index must be in [0, {radii.size - 1}]")
    return radius_index, float(radii[radius_index])


def _mode_index(mode_list, ell: int, m: int) -> int:
    target = (int(ell), _normalize_m(m))
    try:
        return list(mode_list).index(target)
    except ValueError as exc:
        raise ValueError(f"mode {(ell, m)} not found in extracted mode_list") from exc


def _log_derivative_input(
    t,
    phi,
    *,
    use_abs: bool,
    eps: float,
    smooth_window: int,
    require_positive_t: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=float)
    phi = np.asarray(phi)
    if t.ndim != 1 or phi.ndim != 1 or t.size != phi.size:
        raise ValueError("t and phi must be 1D arrays of the same length")
    if t.size < 3:
        raise ValueError("need at least 3 samples to form a local decay estimate")
    if np.any(~np.isfinite(t)):
        raise ValueError("t must be finite")
    if np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly increasing")
    if require_positive_t and np.any(t <= 0):
        raise ValueError("all t must be > 0 to differentiate with respect to ln(t)")
    if np.any(~np.isfinite(np.real(phi))):
        raise ValueError("phi contains non-finite real values")
    if np.iscomplexobj(phi) and np.any(~np.isfinite(np.imag(phi))):
        raise ValueError("phi contains non-finite imaginary values")
    if eps <= 0:
        raise ValueError("eps must be > 0")

    if use_abs:
        y = np.abs(phi).astype(float, copy=False)
    else:
        if np.iscomplexobj(phi):
            raise ValueError("use_abs=False requires a real-valued signal")
        y = np.asarray(phi, dtype=float)

    if smooth_window and smooth_window > 1:
        if smooth_window % 2 == 0:
            raise ValueError("smooth_window must be odd")
        w = np.ones(smooth_window, dtype=float) / smooth_window
        y = np.convolve(y, w, mode="same")

    bad = np.abs(phi) <= eps
    y = np.maximum(y, eps)
    return t, y, bad


def _derivative_edge_guard(n: int) -> int:
    return 2 if n >= 5 else 1


def truncate_when_below_floor(T, u_abs, *, u_floor, n_below=1):
    """
    Keep data up to the first sustained drop below ``u_floor``.

    Returns truncated ``(T, u_abs)``. Set ``u_floor=None`` to disable truncation.
    """
    T = np.asarray(T)
    u_abs = np.asarray(u_abs)
    if T.ndim != 1 or u_abs.ndim != 1 or T.size != u_abs.size:
        raise ValueError("T and u_abs must be 1D arrays of the same length")
    if n_below < 1:
        raise ValueError("n_below must be >= 1")
    if u_floor is None:
        return T, u_abs

    below = u_abs < u_floor
    if n_below == 1:
        hit = np.where(below)[0]
        cut = hit[0] if hit.size else u_abs.size
    else:
        kernel = np.ones(int(n_below), dtype=int)
        run = np.convolve(below.astype(int), kernel, mode="valid")
        hit = np.where(run == n_below)[0]
        cut = hit[0] if hit.size else u_abs.size
    return T[:cut], u_abs[:cut]


def select_ylm_series(
    sol_or_ylm: dict,
    *,
    ell: int,
    m: int | None = None,
    radius: float | None = None,
    radius_index: int = 0,
) -> dict:
    """
    Select a single time series from stored Ylm diagnostics.

    If ``m`` is omitted, this returns the aggregated amplitude ``Al[:, radius_index, ell]``.
    If ``m`` is provided, this returns the signed real-basis coefficient
    ``alm[:, radius_index, k]`` for that exact ``(ell, m)`` entry.
    """
    ylm = _resolve_ylm_data(sol_or_ylm)
    times = np.asarray(ylm["times"], dtype=float)
    radii = np.asarray(ylm["radii"], dtype=float)
    mode_list = [tuple(mode) for mode in ylm["mode_list"]]
    radius_index, radius_value = _resolve_radius_index(
        radii, radius=radius, radius_index=radius_index
    )

    if ell < 0:
        raise ValueError("ell must be >= 0")

    if m is None:
        Al = np.asarray(ylm["Al"], dtype=float)
        if ell >= Al.shape[2]:
            raise ValueError(f"ell={ell} exceeds stored diag_lmax={Al.shape[2] - 1}")
        values = Al[:, radius_index, ell]
    else:
        alm = np.asarray(ylm["alm"], dtype=float)
        k = _mode_index(mode_list, ell, m)
        values = alm[:, radius_index, k]

    coordinate = ylm.get("coordinate_system")
    if coordinate not in ("homothetic", "hyperboloid"):
        try:
            coordinate = _resolve_coordinate_system(sol_or_ylm)
        except ValueError:
            coordinate = None

    return {
        "times": times,
        "values": np.asarray(values),
        "ell": int(ell),
        "m": None if m is None else int(_normalize_m(m)),
        "radius": radius_value,
        "radius_index": radius_index,
        "coordinate_system": coordinate,
        "basis": ylm.get("basis", "real_spherical_harmonics"),
    }


def local_power_index(t, phi, *, use_abs=True, eps=1e-300, smooth_window=0):
    """
    Compute q(t) = - d ln(phi) / d ln(t) pointwise on the sampling grid.
    """
    t, y, bad = _log_derivative_input(
        t,
        phi,
        use_abs=use_abs,
        eps=eps,
        smooth_window=smooth_window,
        require_positive_t=True,
    )
    q = -np.gradient(np.log(y), np.log(t), edge_order=2)
    q = q.astype(float)
    guard = _derivative_edge_guard(q.size)
    q[:guard] = np.nan
    q[-guard:] = np.nan
    q[bad] = np.nan
    return q


def local_exponential_rate(t, phi, *, use_abs=True, eps=1e-300, smooth_window=0):
    """
    Compute kappa(t) = - d ln(phi) / dt pointwise on the sampling grid.
    """
    t, y, bad = _log_derivative_input(
        t,
        phi,
        use_abs=use_abs,
        eps=eps,
        smooth_window=smooth_window,
        require_positive_t=False,
    )
    kappa = -np.gradient(np.log(y), t, edge_order=2)
    kappa = kappa.astype(float)
    guard = _derivative_edge_guard(kappa.size)
    kappa[:guard] = np.nan
    kappa[-guard:] = np.nan
    kappa[bad] = np.nan
    return kappa


def measure_tail_decay(
    sol_or_ylm: dict,
    *,
    ell: int,
    m: int | None = None,
    radius: float | None = None,
    radius_index: int = 0,
    start: int | None = None,
    stop: int | None = None,
    t_min: float | None = None,
    t_max: float | None = None,
    use_abs: bool = True,
    eps: float = 1e-300,
    smooth_window: int = 0,
    u_floor: float | None = None,
    n_below: int = 1,
    coordinate_system: CoordinateSystem | None = None,
) -> dict:
    """
    Post-process one extracted mode or one aggregated ``Al`` channel for tail analysis.

    The returned decay measure is chosen by coordinate system:
    ``homothetic -> local_exponential_rate``, ``hyperboloid -> local_power_index``.
    """
    series = select_ylm_series(
        sol_or_ylm,
        ell=ell,
        m=m,
        radius=radius,
        radius_index=radius_index,
    )
    if coordinate_system is None:
        coordinate_system = series["coordinate_system"]
    if coordinate_system not in ("homothetic", "hyperboloid"):
        raise ValueError(
            "coordinate_system must be provided for tail analysis when metadata is unavailable"
        )

    t = np.asarray(series["times"], dtype=float)
    values = np.asarray(series["values"])

    sl = slice(start, stop)
    t = t[sl]
    values = values[sl]

    if t_min is not None:
        mask = t >= t_min
        t = t[mask]
        values = values[mask]
    if t_max is not None:
        mask = t <= t_max
        t = t[mask]
        values = values[mask]

    finite = np.isfinite(t) & np.isfinite(np.real(values))
    if np.iscomplexobj(values):
        finite &= np.isfinite(np.imag(values))
    magnitude = np.abs(values)
    if use_abs:
        finite &= magnitude > 0
    else:
        if np.iscomplexobj(values):
            raise ValueError("use_abs=False requires a real-valued series")
        finite &= values > 0

    t = t[finite]
    values = values[finite]
    magnitude = magnitude[finite]
    t, magnitude = truncate_when_below_floor(t, magnitude, u_floor=u_floor, n_below=n_below)
    values = values[: t.size]

    if coordinate_system == "hyperboloid":
        positive = t > 0
        t = t[positive]
        values = values[positive]
        magnitude = magnitude[positive]
    if t.size < 3:
        raise ValueError("need at least 3 surviving samples to estimate tail decay")

    if coordinate_system == "hyperboloid":
        decay_name = "local_power_index"
        decay_rate = local_power_index(
            t,
            values,
            use_abs=use_abs,
            eps=eps,
            smooth_window=smooth_window,
        )
    elif coordinate_system == "homothetic":
        decay_name = "local_exponential_rate"
        decay_rate = local_exponential_rate(
            t,
            values,
            use_abs=use_abs,
            eps=eps,
            smooth_window=smooth_window,
        )
    else:
        raise ValueError("coordinate_system must be 'homothetic' or 'hyperboloid'")

    if u_floor is not None:
        decay_rate = np.asarray(decay_rate, dtype=float)
        floor_mask = magnitude <= 10.0 * float(u_floor)
        unstable = floor_mask.copy()
        for shift in range(1, _derivative_edge_guard(decay_rate.size) + 1):
            unstable[:-shift] |= floor_mask[shift:]
            unstable[shift:] |= floor_mask[:-shift]
        decay_rate[unstable] = np.nan

    result = dict(series)
    result.update(
        {
            "coordinate_system": coordinate_system,
            "times": t,
            "values": values,
            "abs_values": magnitude,
            "decay_rate": decay_rate,
            "decay_name": decay_name,
        }
    )
    if decay_name == "local_power_index":
        result["local_power_index"] = decay_rate
    else:
        result["local_exponential_rate"] = decay_rate
    return result


def _late_time_mean(arr, times, *, t_min: float) -> float:
    arr = np.asarray(arr, dtype=float)
    times = np.asarray(times, dtype=float)
    mask = np.isfinite(arr) & np.isfinite(times) & (times >= t_min)
    arr = arr[mask]
    if arr.size == 0:
        return np.nan
    return float(np.mean(arr))


def plot_tail_decay_summary(
    sol_or_ylm: dict,
    *,
    ell_list: list[int] | tuple[int, ...] | None = None,
    radius: float | None = None,
    radius_index: int = 0,
    plot_t_min: float = 1.0,
    summary_t_min: float = 4.0,
    u_floor: float | None = 1e-15,
    n_below: int = 20,
    use_abs: bool = True,
    eps: float = 1e-300,
    smooth_window: int = 0,
    rate_ylim: tuple[float, float] | None = None,
    figsize: tuple[float, float] = (13.0, 4.5),
    constrained_layout: bool = True,
    axes=None,
    show: bool = True,
    report: bool = True,
) -> dict:
    """
    Plot extracted mode magnitudes and tail-decay diagnostics with notebook-friendly defaults.

    The left panel shows ``|A_ell|`` versus time. The right panel shows the decay measure
    selected by ``measure_tail_decay`` for the coordinate system.
    """
    ylm = _resolve_ylm_data(sol_or_ylm)
    coordinate_system = _resolve_coordinate_system(sol_or_ylm)
    radii = np.asarray(ylm["radii"], dtype=float)
    if radius is None:
        radius_index = radii.size - 1
    radius_index, radius_value = _resolve_radius_index(
        radii, radius=radius, radius_index=radius_index
    )

    if ell_list is None:
        ell_list = list(range(np.asarray(ylm["Al"], dtype=float).shape[2]))
    else:
        ell_list = [int(ell) for ell in ell_list]

    raw_tails: dict[int, dict] = {}
    tails: dict[int, dict] = {}
    skipped: dict[int, str] = {}

    for ell in ell_list:
        raw = select_ylm_series(
            sol_or_ylm,
            ell=ell,
            radius=radius_value,
            radius_index=radius_index,
        )
        raw_tails[ell] = raw
        try:
            tails[ell] = measure_tail_decay(
                sol_or_ylm,
                ell=ell,
                radius=radius_value,
                radius_index=radius_index,
                t_min=plot_t_min,
                use_abs=use_abs,
                eps=eps,
                smooth_window=smooth_window,
                u_floor=u_floor,
                n_below=n_below,
                coordinate_system=coordinate_system,
            )
        except ValueError as exc:
            skipped[ell] = str(exc)

    if not tails:
        raise ValueError("No modes had enough surviving samples for tail analysis.")

    created_axes = axes is None
    if created_axes:
        fig, axes = plt.subplots(
            1,
            2,
            figsize=figsize,
            constrained_layout=constrained_layout,
        )
    else:
        axes = np.ravel(np.asarray(axes, dtype=object))
        if axes.size != 2:
            raise ValueError("axes must contain exactly 2 matplotlib axes")
        fig = axes[0].figure

    for ell, data in tails.items():
        raw = raw_tails[ell]
        raw_times = np.asarray(raw["times"], dtype=float)
        raw_values = np.abs(np.asarray(raw["values"]))
        raw_mask = (
            np.isfinite(raw_times)
            & np.isfinite(raw_values)
            & (raw_values > 0)
            & (raw_times >= plot_t_min)
        )
        axes[0].semilogy(
            raw_times[raw_mask],
            raw_values[raw_mask],
            lw=1.8,
            label=fr"$A_{{{ell}}}$",
        )
        axes[1].plot(
            data["times"],
            data["decay_rate"],
            lw=1.8,
            label=fr"$A_{{{ell}}}$",
        )

    metric_name = next(iter(tails.values()))["decay_name"]
    if coordinate_system == "homothetic":
        rate_ylabel = r"$-d\ln|u|/dt$"
        if rate_ylim is None:
            rate_ylim = (0.0, 8.0)
    else:
        rate_ylabel = r"$-d\ln|u|/d\ln t$"

    axes[0].set_title(fr"Field magnitude at $r={radius_value}$")
    axes[0].set_xlabel(r"$t$")
    axes[0].set_ylabel("magnitude")
    axes[0].set_xlim(left=plot_t_min)

    axes[1].set_title(fr"Tail decay at $r={radius_value}$")
    axes[1].set_xlabel(r"$t$")
    axes[1].set_ylabel(rate_ylabel)
    axes[1].set_xlim(left=plot_t_min)
    if rate_ylim is not None:
        axes[1].set_ylim(*rate_ylim)

    for ax in axes:
        ax.legend(loc="best", fontsize=9)

    if show:
        plt.show()

    summary = {
        ell: _late_time_mean(data["decay_rate"], data["times"], t_min=summary_t_min)
        for ell, data in tails.items()
    }

    if report:
        print(f"Mean {metric_name} over the finite samples with t >= {summary_t_min}:")
        for ell, data in tails.items():
            print(f"  A_{ell}: {data['decay_name']} ~ {summary[ell]:.6e}")
        if skipped:
            print("\nSkipped modes:")
            for ell, msg in skipped.items():
                print(f"  A_{ell}: {msg}")

    return {
        "fig": fig,
        "axes": axes,
        "coordinate_system": coordinate_system,
        "radius": radius_value,
        "radius_index": radius_index,
        "raw_tails": raw_tails,
        "tails": tails,
        "summary": summary,
        "skipped": skipped,
    }


def plot_tail_decay_by_m_summary(
    sol_or_ylm: dict,
    *,
    ell: int,
    m_list: list[int] | tuple[int, ...] | None = None,
    radius: float | None = None,
    radius_index: int = 0,
    plot_t_min: float = 1.0,
    summary_t_min: float = 4.0,
    u_floor: float | None = 1e-15,
    n_below: int = 20,
    use_abs: bool = True,
    eps: float = 1e-300,
    smooth_window: int = 0,
    rate_ylim: tuple[float, float] | None = None,
    figsize: tuple[float, float] = (13.0, 4.5),
    constrained_layout: bool = True,
    axes=None,
    show: bool = True,
    report: bool = True,
) -> dict:
    """
    Plot fixed-ell mode magnitudes and tail-decay diagnostics for each stored m separately.

    In the current signed real spherical-harmonic basis, the available modes span
    ``m = -ell, ..., +ell``.
    """
    ylm = _resolve_ylm_data(sol_or_ylm)
    coordinate_system = _resolve_coordinate_system(sol_or_ylm)
    radii = np.asarray(ylm["radii"], dtype=float)
    if radius is None:
        radius_index = radii.size - 1
    radius_index, radius_value = _resolve_radius_index(
        radii, radius=radius, radius_index=radius_index
    )

    mode_list = [tuple(mode) for mode in ylm["mode_list"]]
    available_m = sorted({int(m) for ll, m in mode_list if int(ll) == int(ell)})
    if not available_m:
        raise ValueError(f"ell={ell} not found in stored mode_list")

    if m_list is None:
        m_list = available_m
    else:
        m_list = [int(_normalize_m(m)) for m in m_list]
        missing = [m for m in m_list if m not in available_m]
        if missing:
            raise ValueError(
                f"requested m values {missing} not available for ell={ell}; "
                f"stored m values are {available_m}"
            )

    raw_tails: dict[int, dict] = {}
    tails: dict[int, dict] = {}
    skipped: dict[int, str] = {}

    for m in m_list:
        raw = select_ylm_series(
            sol_or_ylm,
            ell=ell,
            m=m,
            radius=radius_value,
            radius_index=radius_index,
        )
        raw_tails[m] = raw
        try:
            tails[m] = measure_tail_decay(
                sol_or_ylm,
                ell=ell,
                m=m,
                radius=radius_value,
                radius_index=radius_index,
                t_min=plot_t_min,
                use_abs=use_abs,
                eps=eps,
                smooth_window=smooth_window,
                u_floor=u_floor,
                n_below=n_below,
                coordinate_system=coordinate_system,
            )
        except ValueError as exc:
            skipped[m] = str(exc)

    if not tails:
        raise ValueError("No (ell, m) series had enough surviving samples for tail analysis.")

    created_axes = axes is None
    if created_axes:
        fig, axes = plt.subplots(
            1,
            2,
            figsize=figsize,
            constrained_layout=constrained_layout,
        )
    else:
        axes = np.ravel(np.asarray(axes, dtype=object))
        if axes.size != 2:
            raise ValueError("axes must contain exactly 2 matplotlib axes")
        fig = axes[0].figure

    for m, data in tails.items():
        raw = raw_tails[m]
        raw_times = np.asarray(raw["times"], dtype=float)
        raw_values = np.abs(np.asarray(raw["values"]))
        raw_mask = (
            np.isfinite(raw_times)
            & np.isfinite(raw_values)
            & (raw_values > 0)
            & (raw_times >= plot_t_min)
        )
        axes[0].semilogy(
            raw_times[raw_mask],
            raw_values[raw_mask],
            lw=1.8,
            label=fr"$A_{{{ell},{m}}}$",
        )
        axes[1].plot(
            data["times"],
            data["decay_rate"],
            lw=1.8,
            label=fr"$A_{{{ell},{m}}}$",
        )

    metric_name = next(iter(tails.values()))["decay_name"]
    if coordinate_system == "homothetic":
        rate_ylabel = r"$-d\ln|u|/dt$"
        if rate_ylim is None:
            rate_ylim = (0.0, 8.0)
    else:
        rate_ylabel = r"$-d\ln|u|/d\ln t$"

    axes[0].set_title(fr"Mode magnitudes for $\ell={ell}$ at $r={radius_value}$")
    axes[0].set_xlabel(r"$t$")
    axes[0].set_ylabel("magnitude")
    axes[0].set_xlim(left=plot_t_min)

    axes[1].set_title(fr"Tail decay by $m$ for $\ell={ell}$ at $r={radius_value}$")
    axes[1].set_xlabel(r"$t$")
    axes[1].set_ylabel(rate_ylabel)
    axes[1].set_xlim(left=plot_t_min)
    if rate_ylim is not None:
        axes[1].set_ylim(*rate_ylim)

    for ax in axes:
        ax.legend(loc="best", fontsize=9)

    if show:
        plt.show()

    summary = {
        m: _late_time_mean(data["decay_rate"], data["times"], t_min=summary_t_min)
        for m, data in tails.items()
    }

    if report:
        print(
            f"Mean {metric_name} over the finite samples with t >= {summary_t_min} "
            f"for ell={ell}:"
        )
        for m, data in tails.items():
            print(f"  A_({ell},{m}): {data['decay_name']} ~ {summary[m]:.6e}")
        if skipped:
            print("\nSkipped m values:")
            for m, msg in skipped.items():
                print(f"  A_({ell},{m}): {msg}")

    return {
        "fig": fig,
        "axes": axes,
        "coordinate_system": coordinate_system,
        "ell": int(ell),
        "radius": radius_value,
        "radius_index": radius_index,
        "raw_tails": raw_tails,
        "tails": tails,
        "summary": summary,
        "skipped": skipped,
        "available_m": available_m,
    }


def _run_simulation_worker(
    cfg_kwargs: dict,
    *,
    coordinate_system: CoordinateSystem,
    diagnostics: bool,
) -> dict:
    cfg = SimulationConfig(**cfg_kwargs)
    return run_simulation(cfg, coordinate_system=coordinate_system, diagnostics=diagnostics)


def _run_simulation_worker_cli(input_path: str, output_path: str) -> None:
    with open(input_path, "rb") as f:
        payload = pickle.load(f)
    result = _run_simulation_worker(**payload)
    with open(output_path, "wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)


def run_parameter_sweep_parallel(
    base_cfg: SimulationConfig,
    *,
    parameter_name: str,
    values: Iterable,
    coordinate_system: CoordinateSystem = "homothetic",
    diagnostics: bool = True,
    max_workers: int | None = None,
    omp_num_threads: int | None = 1,
    python_executable: str | None = None,
) -> list[dict]:
    """
    Run a one-parameter sweep in parallel using separate Python subprocesses.

    Each result entry contains ``parameter_name``, ``parameter_value``, ``config``,
    and ``solution``. Results preserve the order of ``values``.
    """
    if not hasattr(base_cfg, parameter_name):
        raise AttributeError(f"SimulationConfig has no field {parameter_name!r}")

    values = list(values)
    if len(values) == 0:
        return []

    cases: list[tuple[object, dict]] = []
    for value in values:
        cfg = replace(base_cfg, **{parameter_name: value})
        cfg.validate()
        cases.append((value, asdict(cfg)))

    if max_workers is None:
        max_workers = len(cases)
    max_workers = max(1, min(int(max_workers), len(cases)))

    if python_executable is None:
        python_executable = sys.executable

    env = os.environ.copy()
    if omp_num_threads is not None:
        env["OMP_NUM_THREADS"] = str(int(omp_num_threads))

    module_dir = os.path.dirname(os.path.abspath(__file__))
    results: list[dict | None] = [None] * len(cases)
    active: list[dict] = []
    pending = [
        {"idx": idx, "value": value, "cfg_kwargs": cfg_kwargs}
        for idx, (value, cfg_kwargs) in enumerate(cases)
    ]

    with tempfile.TemporaryDirectory(prefix="simulation_sweep_") as tmpdir:
        try:
            while pending or active:
                while pending and len(active) < max_workers:
                    case = pending.pop(0)
                    input_path = os.path.join(tmpdir, f"case_{case['idx']}.in.pkl")
                    output_path = os.path.join(tmpdir, f"case_{case['idx']}.out.pkl")
                    log_path = os.path.join(tmpdir, f"case_{case['idx']}.log")
                    with open(input_path, "wb") as f:
                        pickle.dump(
                            {
                                "cfg_kwargs": case["cfg_kwargs"],
                                "coordinate_system": coordinate_system,
                                "diagnostics": diagnostics,
                            },
                            f,
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                    log_handle = open(log_path, "w")
                    proc = subprocess.Popen(
                        [
                            python_executable,
                            "-m",
                            "simulation_helpers",
                            "--worker",
                            input_path,
                            output_path,
                        ],
                        cwd=module_dir,
                        env=env,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                    )
                    case.update(
                        {
                            "proc": proc,
                            "input_path": input_path,
                            "output_path": output_path,
                            "log_path": log_path,
                            "log_handle": log_handle,
                        }
                    )
                    active.append(case)

                while True:
                    finished_index = next(
                        (i for i, case in enumerate(active) if case["proc"].poll() is not None),
                        None,
                    )
                    if finished_index is not None:
                        break
                    time.sleep(0.1)

                case = active.pop(finished_index)
                case["log_handle"].close()
                returncode = case["proc"].returncode
                if returncode != 0:
                    with open(case["log_path"], "r") as f:
                        log_text = f.read()
                    raise RuntimeError(
                        f"parallel case {parameter_name}={case['value']!r} failed "
                        f"with exit code {returncode}\n{log_text}"
                    )

                with open(case["output_path"], "rb") as f:
                    solution = pickle.load(f)

                results[case["idx"]] = {
                    "parameter_name": parameter_name,
                    "parameter_value": case["value"],
                    "config": SimulationConfig(**case["cfg_kwargs"]),
                    "solution": solution,
                }
        finally:
            for case in active:
                case["proc"].terminate()
                case["proc"].wait()
                case["log_handle"].close()

    return [result for result in results if result is not None]


def _main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Simulation helper utilities.")
    parser.add_argument("--worker", nargs=2, metavar=("INPUT", "OUTPUT"))
    args = parser.parse_args()

    if args.worker is None:
        parser.print_help()
        return 0

    _run_simulation_worker_cli(*args.worker)
    return 0


def plot_energy_flux_balance(sol_or_t, E=None, flux=None, Nr=None, ax=None):
    """Plot and report balance for dE/dt + flux = 0."""
    if isinstance(sol_or_t, dict):
        diag = sol_or_t.get("diagnostics")
        if diag is None:
            raise ValueError("solution has no diagnostics; run with diagnostics=True")
        if diag.get("coordinate_system") == "homothetic" and diag.get("nonlinear_power") in (5, 7):
            raise ValueError("homothetic p > 3 requires the bulk source term in the energy balance")
        t = np.asarray(diag.get("energy_times", []), dtype=float)
        E = np.asarray(diag.get("energy", []), dtype=float)
        flux = np.asarray(diag.get("flux", []), dtype=float)
    else:
        if E is None or flux is None:
            raise ValueError("if first argument is not a solution dict, provide E and flux")
        t = np.asarray(sol_or_t, dtype=float)
        E = np.asarray(E, dtype=float)
        flux = np.asarray(flux, dtype=float)

    if t.ndim != 1 or E.ndim != 1 or flux.ndim != 1:
        raise ValueError("t, E, flux must be 1D arrays")
    if not (len(t) == len(E) == len(flux)) or len(t) < 2:
        raise ValueError("t, E, flux must have matching length >= 2")

    order = np.argsort(t)
    t, E, flux = t[order], E[order], flux[order]
    if np.any(np.diff(t) <= 0):
        raise ValueError("time samples must be strictly increasing")
    if E[0] == 0:
        raise ValueError("E[0] is zero, cannot normalize")

    flux_int = cumulative_trapz(flux, t)
    E_expected = E[0] - flux_int
    residual = E - E_expected
    residual_rel = residual / max(abs(E[0]), 1e-300)
    E_norm = E / E[0]
    flux_int_norm = flux_int / E[0]

    print("max|E + int flux - E0| =", np.max(np.abs(residual)))
    print("max relative residual =", np.max(np.abs(residual_rel)))
    print("final E/E0 =", E_norm[-1])
    print("final int(flux)/E0 =", flux_int_norm[-1])
    print("final E/E0 + int(flux)/E0 =", E_norm[-1] + flux_int_norm[-1])

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 2.6), dpi=150)
    ax.plot(t, E_norm, "-", lw=2.0, label=r"$E/E_0$")
    ax.plot(t, flux_int_norm, "--", lw=2.0, label=r"$\int \mathrm{flux}\,dt/E_0$")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Normalized energy and integrated flux")
    ax.legend(loc="center left", frameon=True)
    if Nr is not None:
        ax.text(0.82, 0.62, rf"$N_r = {Nr}$", transform=ax.transAxes, fontsize=14)
    ax.grid(False)
    plt.tight_layout()

    return {
        "ax": ax,
        "times": t,
        "energy": E,
        "flux": flux,
        "flux_integral": flux_int,
        "flux_integral_norm": flux_int_norm,
        "expected_energy": E_expected,
        "residual": residual,
        "residual_rel": residual_rel,
        "max_abs_residual": float(np.max(np.abs(residual))),
        "max_abs_residual_rel": float(np.max(np.abs(residual_rel))),
    }


__all__ = [
    "CoordinateSystem",
    "SimulationConfig",
    "run_simulation",
    "select_ylm_series",
    "truncate_when_below_floor",
    "local_power_index",
    "local_exponential_rate",
    "measure_tail_decay",
    "plot_tail_decay_summary",
    "plot_tail_decay_by_m_summary",
    "run_parameter_sweep_parallel",
    "plot_energy_flux_balance",
    "cumulative_trapz",
]


if __name__ == "__main__":
    raise SystemExit(_main())
