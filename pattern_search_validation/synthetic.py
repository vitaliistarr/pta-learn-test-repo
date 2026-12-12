"""
Synthetic inputs for the pattern-search validation.

Log-log transients (Time, Pressure, Derivative) go through public pta-learn's detect_features first, and the
pattern search runs on its output. This file is the detect_features suite's generator, unchanged apart from
the stress list, plus detection-level groups (``label_groups``) that are built directly as detect_features
output (regime labels per point) to reach the search's worst cases quickly.

Two families of transients, both seeded:

* Slope profiles (``slope_groups``): the shape of the reference files in data/*_loglog_transient*.csv,
  i.e. wellbore-storage unit slope, a hump, radial flow, then a middle and a late regime whose derivative
  slopes are drawn from a list (-1 ... +1). "stable" groups keep the middle slope in every transient,
  "changing" groups draw a new one per transient.
* Well-test models (``model_groups``): standard drawdown solutions in Laplace space (wellbore storage and
  skin, plus one reservoir feature each) inverted with the Stehfest algorithm. "stable" groups vary only
  scale, skin and noise; "changing" groups move the reservoir feature (for example the fault gets closer)
  from one transient to the next, which is what time-lapse pattern recognition looks for.

Stress variants (``stress_groups``) reshape existing groups: noisier data, denser raw sampling, wider time
spans, short late windows that trigger the smaller smoothing window, and long groups of many transients.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.special import ive, kve, modstruve

# ----------------------------------------------------------------------------------------
# Slope-profile transients
# ----------------------------------------------------------------------------------------

MID_SLOPES = [0.0, 0.1, 0.176, 0.25, 0.364, 0.5, -0.1, -0.176, -0.25, -0.364, -0.5]
LATE_SLOPES = [0.0, 0.25, 0.5, 1.0, -0.25, -0.5, -0.7, -1.0]


def slope_transient(rng, mid_slope, late_slope, t_mid, t_late, n_points=130, noise=0.01, t_start=None,
                    t_end=3.0):
    """One transient; times in log10(hr). Pressure is the integral of the derivative over ln(t)."""
    t_start = rng.uniform(-5.0, -4.6) if t_start is None else t_start
    logt = np.linspace(t_start, t_end, n_points)
    level = rng.uniform(0.8, 1.4)                       # log10 of the radial derivative
    t_wbs_end = t_start + rng.uniform(2.0, 2.8)
    t_hump_end = t_wbs_end + rng.uniform(0.6, 1.0)
    breaks = [t_wbs_end, t_hump_end, t_mid, t_late]
    slopes = [1.0, rng.uniform(-0.7, -0.4), 0.0, mid_slope, late_slope]
    profile = np.full_like(logt, slopes[0])
    for b, s0, s1 in zip(breaks, slopes[:-1], slopes[1:]):
        profile = profile + (s1 - s0) / (1.0 + np.exp(-(logt - b) / 0.08))
    logd = np.concatenate(([0.0], np.cumsum(0.5 * (profile[1:] + profile[:-1]) * np.diff(logt))))
    anchor = np.argmin(np.abs(logt - 0.5 * (t_hump_end + t_mid)))
    logd = logd - logd[anchor] + level + rng.normal(0, noise, logt.size)
    t, deriv = 10 ** logt, 10 ** logd
    p = deriv[0] + np.concatenate(([0.0], np.cumsum(0.5 * (deriv[1:] + deriv[:-1]) * np.diff(np.log(t)))))
    return pd.DataFrame({"Time": np.round(t, 8), "Pressure": np.round(p, 6), "Derivative": np.round(deriv, 6)})


def slope_groups(n_groups, per_group, seed):
    """[(name, description, expected, [frames], manifest rows)]"""
    rng = np.random.default_rng(seed)
    out = []
    for g in range(n_groups):
        stable = g % 2 == 0
        mid = float(rng.choice(MID_SLOPES))
        t_mid = rng.uniform(0.3, 1.2)
        frames, rows = [], []
        for k in range(per_group):
            mid_k = mid if stable else float(rng.choice(MID_SLOPES))
            late_k = float(rng.choice(LATE_SLOPES))
            t_mid_k = t_mid + rng.uniform(-0.15, 0.15)
            t_late_k = t_mid_k + rng.uniform(0.9, 1.6)
            noise = rng.uniform(0.0, 0.02)
            frames.append(slope_transient(rng, mid_k, late_k, t_mid_k, t_late_k, noise=noise))
            rows.append({"transient": k + 1, "mid_slope": mid_k, "late_slope": late_k,
                         "t_mid_log_hr": round(t_mid_k, 3), "t_late_log_hr": round(t_late_k, 3),
                         "noise": round(noise, 4)})
        kind = "stable" if stable else "changing"
        mids = sorted({r["mid_slope"] for r in rows})
        out.append((f"slopes_{g:02d}_{kind}",
                    f"slope profile, middle slope {'%+.3g' % mid if stable else 'varies: ' + ', '.join('%+.3g' % m for m in mids)}",
                    "stable pattern" if stable else "changing pattern", frames, rows))
    return out


# ----------------------------------------------------------------------------------------
# Well-test models (Laplace space + Stehfest)
# ----------------------------------------------------------------------------------------

TAU_H = 1e-4          # hours per dimensionless time unit (tD = t / TAU_H)

# name -> (description, expected derivative shape, parameters, parameter moved in "changing" groups)
MODELS = {
    "radial": ("Wellbore storage, skin, infinite homogeneous reservoir", "unit slope, hump, flat",
               {"CD": 200.0}, ("CD", [50.0, 200.0, 800.0, 3000.0])),
    "fracture": ("Infinite-conductivity vertical fracture", "half slope, then flat",
                 {"fracture_tau_h": 20.0}, ("fracture_tau_h", [5.0, 20.0, 80.0, 300.0])),
    "dual_porosity": ("Naturally fractured reservoir (pseudo-steady-state matrix)", "flat, dip, flat",
                      {"CD": 200.0, "omega": 0.05, "lam": 1e-5}, ("lam", [1e-4, 1e-5, 1e-6, 2e-7])),
    "sealing_fault": ("One sealing fault", "flat, then doubles",
                      {"CD": 200.0, "fault_LD": 1500.0}, ("fault_LD", [4000.0, 1500.0, 600.0, 250.0])),
    "channel": ("Two parallel sealing faults (channel)", "flat, then half slope",
                {"CD": 200.0, "channel_WD": 1500.0}, ("channel_WD", [5000.0, 1500.0, 600.0, 250.0])),
    "closed_boundary": ("Closed circular reservoir (drawdown)", "flat, then unit slope",
                        {"CD": 200.0, "reD": 1500.0}, ("reD", [5000.0, 1500.0, 700.0, 350.0])),
    "constant_pressure": ("Constant-pressure boundary (aquifer / gas cap)", "flat, then falls",
                          {"CD": 200.0, "cp_LD": 1500.0}, ("cp_LD", [4000.0, 1500.0, 600.0, 250.0])),
    "composite_falloff": ("Wellbore storage, skin, then a pressure-supported region (falls)",
                          "unit slope, hump, flat, falls", {"CD": 1000.0, "cp_LD": 800.0},
                          ("CD", [100.0, 1000.0, 5000.0, 20000.0])),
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
    tD = np.asarray(tD, float)
    s = np.outer(math.log(2) / tD, np.arange(1, len(_V) + 1))
    return (math.log(2) / tD) * (pbar(s) * _V).sum(axis=1)


def _k0_integral(x):
    x = np.asarray(x, float)
    out = np.full_like(x, math.pi / 2)
    m = x < 30
    xm = x[m]
    k0, k1 = kve(0, xm) * np.exp(-xm), kve(1, xm) * np.exp(-xm)
    out[m] = math.pi * xm / 2 * (k0 * modstruve(-1, xm) + k1 * modstruve(0, xm))
    return out


def _laplace(model, skin, CD=0.0, **p):
    def pbar(s):
        if model == "dual_porosity":
            w, lam = p["omega"], p["lam"]
            u = s * (w * (1 - w) * s + lam) / ((1 - w) * s + lam)
        else:
            u = s
        r = np.sqrt(u)
        if model == "fracture":
            pd_ = (_k0_integral(r * 1.732) + _k0_integral(r * 0.268)) / (2 * s * r)
        elif model == "closed_boundary":
            R = p["reD"] * r
            ratio = kve(1, R) / ive(1, R)
            e = np.exp(2 * r - 2 * R)
            pd_ = (ratio * ive(0, r) * e + kve(0, r)) / (s * r * (kve(1, r) - ratio * ive(1, r) * e))
        else:
            pd_ = kve(0, r) / (s * r * kve(1, r))
            if model == "sealing_fault":
                pd_ = pd_ + kve(0, 2 * p["fault_LD"] * r) * np.exp(-2 * p["fault_LD"] * r) / s
            elif model in ("constant_pressure", "composite_falloff"):
                pd_ = pd_ - kve(0, 2 * p["cp_LD"] * r) * np.exp(-2 * p["cp_LD"] * r) / s
            elif model == "channel":
                n = np.arange(1, 400)
                arg = p["channel_WD"] * r[..., None] * n
                pd_ = pd_ + 2 * (kve(0, arg) * np.exp(-arg)).sum(axis=-1) / s
        pw = s * pd_ + skin
        return pw / (s * (1 + CD * s * pw))

    return pbar


def model_transient(model, params, skin, scale, rng, noise=0.01, n_points=130, log_t=(-4.6, 3.0)):
    """Drawdown pressure change and its log-time derivative (dp/dln t) on a log time grid in hours."""
    params = dict(params)
    CD = params.pop("CD", 0.0)
    tau = params.pop("fracture_tau_h", TAU_H) if model == "fracture" else TAU_H
    t = np.logspace(log_t[0], log_t[1], n_points)
    grid = np.logspace(math.log10(t[0] / tau) - 0.5, math.log10(t[-1] / tau) + 0.5, 900)
    pw = _stehfest(_laplace(model, skin, CD, **params), grid)
    spline = CubicSpline(np.log(grid), pw)
    x = np.log(t / tau)
    p = scale * spline(x)
    d = scale * spline.derivative()(x)
    d = np.abs(d) * np.exp(rng.normal(0.0, noise, d.size))
    p = np.maximum.accumulate(np.maximum(p, 1e-9))
    return pd.DataFrame({"Time": np.round(t, 8), "Pressure": np.round(p, 6), "Derivative": np.round(d, 6)})


def model_groups(models, per_group, seed, kinds=("stable", "changing")):
    rng = np.random.default_rng(seed + 1000)
    out = []
    for model in models:
        desc, shape, base, (moved, values) = MODELS[model]
        for kind in kinds:
            frames, rows = [], []
            for k in range(per_group):
                params = dict(base)
                if kind == "changing":
                    params[moved] = values[min(k * len(values) // max(per_group, 1), len(values) - 1)] \
                        if per_group <= len(values) else float(np.geomspace(values[0], values[-1], per_group)[k])
                skin = 0.0 if model == "fracture" else float(rng.uniform(0.0, 5.0))
                scale = float(rng.uniform(5.0, 40.0))
                noise = float(rng.uniform(0.0, 0.02))
                frames.append(model_transient(model, params, skin, scale, rng, noise=noise))
                rows.append({"transient": k + 1, "model": model, "skin": round(skin, 3), "scale": round(scale, 3),
                             "noise": round(noise, 4), moved: params.get(moved)})
            out.append((f"model_{model}_{kind}", f"{desc}; {moved} "
                        + ("fixed" if kind == "stable" else "moves " + " → ".join(f"{r[moved]:g}" for r in rows)),
                        f"{shape} ({kind} pattern)", frames, rows))
    return out


# ----------------------------------------------------------------------------------------
# Stress variants of existing groups
# ----------------------------------------------------------------------------------------

def _resample_log(df, n):
    t = df["Time"].to_numpy(float)
    lt = np.linspace(np.log10(t[0]), np.log10(t[-1]), n)
    cols = {"Time": 10 ** lt}
    for c in ("Pressure", "Derivative"):
        cols[c] = 10 ** np.interp(lt, np.log10(t), np.log10(np.maximum(df[c].to_numpy(float), 1e-12)))
    return pd.DataFrame(cols)


STRESS = {
    "noisy": "derivative with 8% log-normal noise: fragmented regimes, fewer shared patterns, deeper search",
    "dense": "raw sampling raised to 3000 points per transient (fit() resamples to 500)",
    "wide": "time span stretched to 11 log cycles (1e-6 to 1e5 hr)",
    "late_window": "transients cut at 1-10 hr: short common time range",
    "mixed_lengths": "long transients and transients cut at 10-100 hr alternating in one group: many different common time ranges",
    "many": "12 transients in one group: up to 4,000 subsets per search",
}
DEFAULT_STRESS = ("noisy", "wide", "mixed_lengths", "many")


def stress_groups(base_groups, scenarios, seed):
    """base_groups: [(name, frames)] used as sources. Returns groups like slope_groups."""
    rng = np.random.default_rng(seed + 2000)
    out = []
    for scen in scenarios:
        if scen not in STRESS:
            raise ValueError(f"unknown stress scenario {scen!r}; choose from {sorted(STRESS)}")
        sources = base_groups if scen != "many" else base_groups[:2]
        for name, frames in sources:
            if scen == "noisy":
                new = [f.assign(Derivative=f["Derivative"] * np.exp(rng.normal(0, 0.08, len(f)))) for f in frames]
            elif scen == "dense":
                new = [_resample_log(f, 3000) for f in frames]
            elif scen == "wide":
                new = []
                for f in frames:
                    lt = np.log10(f["Time"].to_numpy(float))
                    lt2 = -6 + (lt - lt[0]) * 11 / (lt[-1] - lt[0])
                    new.append(f.assign(Time=10 ** lt2))
            elif scen == "late_window":
                new = [f[f["Time"] <= 10 ** rng.uniform(0.0, 1.0)].reset_index(drop=True) for f in frames]
            elif scen == "mixed_lengths":
                new = [f if k % 2 == 0 else f[f["Time"] <= 10 ** rng.uniform(1.0, 2.0)].reset_index(drop=True)
                       for k, f in enumerate(frames)]
            elif scen == "many":
                pool = [f for _, fs in base_groups for f in fs]
                new = [pool[int(i)] for i in rng.choice(len(pool), size=12, replace=len(pool) < 12)]
            new = [f.round({"Time": 10, "Pressure": 6, "Derivative": 6}).reset_index(drop=True) for f in new]
            out.append((f"stress_{scen}__{name}", STRESS[scen], "same detections as public pta-learn", new,
                        [{"transient": k + 1, "points": len(f)} for k, f in enumerate(new)]))
    return out


# ----------------------------------------------------------------------------------------
# Detection-level groups: detect_features output built directly
# ----------------------------------------------------------------------------------------

DISTANCE_COLUMNS = ["Zero slope", "Linear-up 1", "Linear-up 2", "Linear-down 1", "Linear-down 2"]
OUTPUT_COLUMNS = ["Time", "Pressure", "Pressure_derivative", "Log_time", "Log_pressure", "Log_pressure_derivative",
                  "Regime"]


def label_frame(rng, segments, t0=-3.0, t1=3.0, n=500):
    """A detect_features-style output: segments are (log t start, log t end, regime); the rest is WBS (4)."""
    lt = np.linspace(t0, t1, n)
    reg = np.full(n, 4.0)
    for a, b, r in segments:
        reg[(lt >= a) & (lt < b)] = r
    logd = np.cumsum(rng.normal(0, 0.02, n)) + 0.3 * np.where(reg == 1, lt, 0) - 0.3 * np.where(reg == 2, lt, 0)
    t = 10 ** lt
    d = 10 ** logd
    p = np.cumsum(d) * (lt[1] - lt[0]) * np.log(10)
    out = pd.DataFrame({"Time": t, "Pressure": p, "Pressure_derivative": d, "Log_time": lt,
                        "Log_pressure": np.log10(p), "Log_pressure_derivative": logd, "Regime": reg})
    dist = pd.DataFrame(rng.random((max(n // 2, 1), 5)), columns=DISTANCE_COLUMNS)
    return out, dist


def _fragmented(rng, t0, t1, seg=(0.08, 0.25)):
    """Short segments with a new regime each time: no run reaches 0.3 log cycles."""
    segs, a, prev = [], t0 + rng.uniform(0.3, 0.8), 4
    segs.append((t0, a, 4))
    while a < t1:
        b = a + rng.uniform(*seg)
        r = int(rng.choice([x for x in range(4) if x != prev]))
        segs.append((a, b, r))
        a, prev = b, r
    return segs


LABEL_SCENARIOS = {
    "no_pattern": "fragmented regimes (no run reaches 0.3 log cycles): the search tries every subset down to 2 "
                  "transients and finds nothing, the slowest case",
    "found_after_drop": "a radial run shared by all but 1-3 transients, the others fragmented: found after "
                        "leaving some out, many subsets compete",
    "ties": "identical or shifted copies of a few transients: equal durations across subsets and runs",
}


def label_groups(scenarios, sizes, seed, per_scenario=2):
    """[(name, description, expected, [(output, distance)], manifest rows)] for each scenario and group size."""
    rng = np.random.default_rng(seed + 3000)
    out = []
    for scen in scenarios:
        for n_tr in sizes:
            for rep in range(per_scenario if scen != "no_pattern" else 1):
                pairs, rows = [], []
                n_off = int(rng.integers(1, min(3, n_tr - 2) + 1)) if scen == "found_after_drop" and n_tr > 2 else 0
                base = None
                for k in range(n_tr):
                    t0, t1 = rng.uniform(-3.3, -2.7), rng.uniform(2.6, 3.4)
                    n = int(rng.integers(300, 600))
                    if scen == "no_pattern" or (scen == "found_after_drop" and k < n_off):
                        segs = _fragmented(rng, t0, t1)
                    elif scen == "found_after_drop":
                        a = rng.uniform(-0.6, -0.3)
                        segs = [(t0, -1.5, 4), (-1.5, a, 1), (a, a + rng.uniform(0.9, 1.4), 0), (1.2, t1, 2)]
                    else:   # ties
                        if base is None or k % 3 == 0:
                            base = (_fragmented(rng, -3.0, 3.0, seg=(0.2, 0.6)), -3.0, 3.0, 500)
                        segs, t0, t1, n = base
                    pairs.append(label_frame(rng, segs, t0, t1, n))
                    rows.append({"transient": k + 1, "points": n, "segments": len(segs),
                                 "log t range": f"[{t0:.2f}, {t1:.2f}]"})
                expected = {"no_pattern": "no stable pattern (full search)",
                            "found_after_drop": f"radial pattern after leaving out {n_off}",
                            "ties": "pattern among equal candidates"}[scen]
                out.append((f"labels_{scen}_{n_tr:02d}" + (f"_{rep}" if scen != "no_pattern" else ""),
                            LABEL_SCENARIOS[scen], expected, pairs, rows))
    return out
