"""
Synthetic pressure responses with different Bourdet derivative shapes, built on top of an app dataset.

The original pressure is fitted with a radial-flow model (infinite reservoir + skin). Each variant then
keeps that fit (pressure scale, skin, time scale) and adds one feature that changes the derivative shape.
Pressures are computed at the dataset's own timestamps by superposing the unit response over the weighted
rate history in state.json, so the TI table, breakpoints and rates still apply unchanged.

Unit responses are standard well-test solutions in Laplace space (dimensionless, wellbore-radius based)
inverted with the Stehfest algorithm and tabulated on a log-time grid.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ive, kve, modstruve

TAU_H = 1e-4          # hours per dimensionless time unit (tD = t / TAU_H)

# name -> (description, expected derivative shape, model parameters)
MODELS = {
    "radial": ("Infinite homogeneous reservoir, skin (fit of the original data)",
               "flat (radial flow)", {}),
    "wellbore_storage": ("Wellbore storage and skin",
                         "unit slope, hump, then flat", {"CD": 2e4}),
    "fracture": ("Infinite-conductivity vertical fracture",
                 "half slope, then flat", {"fracture_tau_h": 20.0}),
    "dual_porosity": ("Naturally fractured (pseudo-steady-state matrix flow)",
                      "flat, dip, flat", {"omega": 0.05, "lam": 3e-7}),
    "sealing_fault": ("One sealing fault",
                      "flat, then doubles", {"fault_LD": 1500.0}),
    "channel": ("Two parallel sealing faults (channel)",
                "flat, then half slope", {"channel_WD": 2500.0}),
    "closed_boundary": ("Closed circular reservoir",
                        "flat, then rises (drawdown) / falls (build-up)", {"reD": 5000.0}),
    "constant_pressure": ("Constant-pressure boundary (aquifer / gas cap)",
                          "flat, then falls", {"cp_LD": 1500.0}),
}


def _stehfest_weights(n=12):
    v = np.zeros(n)
    half = n // 2
    for i in range(1, n + 1):
        total = 0.0
        for k in range((i + 1) // 2, min(i, half) + 1):
            total += (k ** half * math.factorial(2 * k) /
                      (math.factorial(half - k) * math.factorial(k) * math.factorial(k - 1) *
                       math.factorial(i - k) * math.factorial(2 * k - i)))
        v[i - 1] = (-1) ** (i + half) * total
    return v


_V = _stehfest_weights()


def _stehfest(pbar, tD):
    """Invert a Laplace-space function pbar(s) at dimensionless times tD (1-D array)."""
    tD = np.asarray(tD, float)
    s = np.outer(math.log(2) / tD, np.arange(1, len(_V) + 1))
    return (math.log(2) / tD) * (pbar(s) * _V).sum(axis=1)


def _k0_integral(x):
    """Integral of K0 from 0 to x (closed form with modified Struve functions)."""
    x = np.asarray(x, float)
    out = np.full_like(x, math.pi / 2)
    m = x < 30
    xm = x[m]
    k0, k1 = kve(0, xm) * np.exp(-xm), kve(1, xm) * np.exp(-xm)
    out[m] = math.pi * xm / 2 * (k0 * modstruve(-1, xm) + k1 * modstruve(0, xm))
    return out


def unit_response_laplace(model, skin, CD=0.0, **p):
    """Laplace-space wellbore pressure pbar_wD(s) for one model (dimensionless)."""

    def pbar(s):
        if model == "dual_porosity":
            w, lam = p["omega"], p["lam"]
            u = s * (w * (1 - w) * s + lam) / ((1 - w) * s + lam)
        else:
            u = s
        r = np.sqrt(u)
        if model == "fracture":
            # uniform-flux fracture evaluated at xD = 0.732 ~ infinite conductivity; time based on xf
            pd_ = (_k0_integral(r * 1.732) + _k0_integral(r * 0.268)) / (2 * s * r)
        elif model == "closed_boundary":
            R = p["reD"] * r
            ratio = kve(1, R) / ive(1, R)                     # K1(R)/I1(R) without the exp(-2R) factor
            e = np.exp(2 * r - 2 * R)
            pd_ = (ratio * ive(0, r) * e + kve(0, r)) / (s * r * (kve(1, r) - ratio * ive(1, r) * e))
        else:
            pd_ = kve(0, r) / (s * r * kve(1, r))             # finite wellbore, infinite reservoir
            if model == "sealing_fault":
                pd_ = pd_ + kve(0, 2 * p["fault_LD"] * r) * np.exp(-2 * p["fault_LD"] * r) / s
            elif model == "constant_pressure":
                pd_ = pd_ - kve(0, 2 * p["cp_LD"] * r) * np.exp(-2 * p["cp_LD"] * r) / s
            elif model == "channel":
                n = np.arange(1, 400)
                arg = p["channel_WD"] * r[..., None] * n
                pd_ = pd_ + 2 * (kve(0, arg) * np.exp(-arg)).sum(axis=-1) / s
        pw = s * pd_ + skin                                   # skin, then wellbore storage
        return pw / (s * (1 + CD * s * pw))

    return pbar


class UnitResponse:
    """pwD(t) in hours for one model, tabulated on a log grid and interpolated with a cubic spline."""

    def __init__(self, model, skin, **params):
        params = dict(params)
        CD = params.pop("CD", 0.0)
        self.time_scale = params.pop("fracture_tau_h", TAU_H) if model == "fracture" else TAU_H
        self.grid = np.logspace(-3, 11, 1400)
        values = _stehfest(unit_response_laplace(model, skin, CD, **params), self.grid)
        self.spline = CubicSpline(np.log(self.grid), values)
        self.t_min, self.p_min = self.grid[0], values[0]

    def __call__(self, t_h):
        tD = np.asarray(t_h, float) / self.time_scale
        out = np.zeros_like(tD)
        pos = tD > 0
        big = tD >= self.t_min
        out[big] = self.spline(np.log(tD[big]))
        small = pos & ~big                                    # below the grid: linear towards zero
        out[small] = self.p_min * tD[small] / self.t_min
        return out


def rate_steps(w_rate):
    """(start times [h], rate changes / reference rate) from the state.json weighted-rate table."""
    t = np.asarray(w_rate["Start Time"], float)
    q = np.asarray(w_rate["Weighted Averaged Rate"], float)
    nz = q[q != 0]
    q_ref = nz[0] if len(nz) else 1.0
    dq = np.diff(np.r_[0.0, q]) / q_ref
    keep = dq != 0
    return t[keep], dq[keep]


def superpose(unit, time_h, steps):
    t_steps, dq = steps
    p = np.zeros_like(time_h, dtype=float)
    for tj, dqj in zip(t_steps, dq):
        p += dqj * unit(time_h - tj)
    return p


def fit_radial(time_h, pressure, steps):
    """Least-squares fit of p = p0 + A * superposed pwD(skin=0) + B * superposed step; skin = B / A."""
    base = superpose(UnitResponse("radial", 0.0), time_h, steps)
    step = superpose(lambda t: (np.asarray(t) > 0).astype(float), time_h, steps)
    X = np.column_stack([np.ones_like(time_h), base, step])
    (p0, A, B), *_ = np.linalg.lstsq(X, pressure, rcond=None)
    resid = pressure - X @ np.array([p0, A, B])
    skin = B / A if A else 0.0
    return {"p0": float(p0), "A": float(A), "skin": float(skin),
            "rmse": float(np.sqrt(np.mean(resid ** 2))), "pressure_range": float(np.ptp(pressure))}


def synthetic_pressure(model, fit, time_h, steps, noise=0.0, seed=0):
    params = MODELS[model][2]
    unit = UnitResponse(model, fit["skin"] if model != "fracture" else 0.0, **params)
    p = fit["p0"] + fit["A"] * superpose(unit, time_h, steps)
    if noise:
        p = p + np.random.default_rng(seed).normal(0.0, noise, p.size)
    return p
