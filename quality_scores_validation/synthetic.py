"""
Synthetic well histories (pressure, rate and a TI table) for transient_quality_scores.compute_scores.

Each history is an injector that alternates injection periods (one to three rate steps) and shut-ins.
Pressure comes from superposing a radial-flow response (log approximation with a storage time constant)
over the rate history, plus gauge noise; rate gets its own noise. The TI table lists every shut-in
(``shutin``) and every rate step (``flowing``) with the columns ti_workflow produces
(start/hr, end/hr, duration/hr, start/timestamp, end/timestamp, status), so compute_scores sees what it
sees in the app.

Profiles (``PROFILES``) vary what the quality scores react to: gauge and rate noise, quantised values
(ties for the Wilcoxon test), noise-free constant rates (zero differences), very short and very long
periods (Wilcoxon on 0-13 points, which scipy settles by permutation, or on more than 50, where it
switches to the normal approximation), data gaps (NaN bins after resampling) and drift.

Stress variants (``STRESS``) reshape a case: raw 1-minute series with no resampling, a three-year record,
many overlapping transients, unsorted or duplicated timestamps, a tz-aware index and irregular sampling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

T0 = pd.Timestamp("2030-01-01")

#                 description, generator keyword arguments
PROFILES = {
    "baseline": ("1 % rate noise, 0.02 bar gauge noise", {}),
    "noisy": ("10 % rate noise, 0.3 bar gauge noise, pressure spikes",
              dict(rate_noise=0.10, p_noise=0.3, spikes=0.002)),
    "quantized": ("rates in steps of 50, pressure to 0.1 bar (ties in the Wilcoxon test)",
                  dict(rate_step=50.0, p_resolution=0.1)),
    "constant_rate": ("noise-free constant rates and pressure to 0.01 bar (zero differences)",
                      dict(rate_noise=0.0, p_noise=0.0, p_resolution=0.01, rate_step=100.0)),
    "short_periods": ("shut-ins and rate steps of 1 to 6 h (Wilcoxon windows of 0 to 6 hourly points)",
                      dict(step_h=(1.0, 6.0), shutin_h=(1.0, 6.0))),
    "long_periods": ("shut-ins of 3 to 12 days (Wilcoxon on more than 50 points)",
                     dict(step_h=(48.0, 200.0), shutin_h=(72.0, 288.0))),
    "gaps": ("data gaps of 2 h to 3 days (NaN bins after resampling)", dict(gaps=8)),
    "drift": ("gauge drift of 2 bar/year and a slow rate decline", dict(drift=2.0, decline=0.3)),
}

DAYS = [30, 90, 180, 365, 730]

STRESS = {
    "raw": "1-minute pressure and rate passed without resampling (largest series)",
    "long": "three-year record, resampled",
    "many": "overlapping 6 h transients every 2 h across the record",
    "unsorted": "timestamps shuffled (the speed-up falls back to the original masks)",
    "duplicates": "5 % of timestamps duplicated",
    "tz_aware": "index and TI times localised to Asia/Dubai",
    "irregular": "raw series thinned to irregular spacing, no resampling",
}


def make_history(days, seed, *, dt_min=1.0, rate_noise=0.01, p_noise=0.02, rate_step=None, p_resolution=None,
                 step_h=(15.0, 60.0), shutin_h=(12.0, 48.0), gaps=0, drift=0.0, decline=0.0, spikes=0.0,
                 m=5.0, tau_h=0.05):
    """(pressure Series, rate Series, TI table) at ``dt_min`` sampling."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, days * 24.0, dt_min / 60.0)
    events, periods = [], []                       # (time, rate); (start, end, status)
    cur = 0.0
    while cur < t[-1]:
        for _ in range(int(rng.integers(1, 4))):
            q = float(rng.uniform(500, 1500))
            if rate_step:
                q = round(q / rate_step) * rate_step
            d = float(rng.uniform(*step_h))
            events.append((cur, q))
            periods.append((cur, min(cur + d, t[-1]), "flowing"))
            cur += d
            if cur >= t[-1]:
                break
        if cur >= t[-1]:
            break
        d = float(rng.uniform(*shutin_h))
        events.append((cur, 0.0))
        periods.append((cur, min(cur + d, t[-1]), "shutin"))
        cur += d
    ev_t = np.array([e[0] for e in events])
    ev_q = np.array([e[1] for e in events])
    dq = np.diff(np.concatenate([[0.0], ev_q]))
    p = np.full_like(t, 300.0)
    for ti, d in zip(ev_t, dq):
        i = int(np.searchsorted(t, ti, side="right"))
        p[i:] += m * d / 1000.0 * np.log10(1.0 + (t[i:] - ti) / tau_h)
    p += drift * t / 8760.0
    if p_noise:
        p += rng.normal(0, p_noise, t.size)
    if spikes:
        k = rng.random(t.size) < spikes
        p[k] += rng.normal(0, 5.0, int(k.sum()))
    q = ev_q[np.searchsorted(ev_t, t, side="right") - 1] * (1.0 - decline * t / (days * 24.0))
    if rate_noise:
        q = q * (1 + rng.normal(0, rate_noise, t.size))
    if rate_step:
        q = np.round(q / rate_step) * rate_step
    if p_resolution:
        p = np.round(p / p_resolution) * p_resolution
    keep = np.ones(t.size, bool)
    for _ in range(gaps):
        g0 = rng.uniform(0, t[-1])
        keep &= ~((t >= g0) & (t < g0 + rng.uniform(2, 72)))
    ts = T0 + pd.to_timedelta(t[keep], unit="h")
    pressure = pd.Series(p[keep], index=ts, name="BHP")
    rate = pd.Series(q[keep], index=ts, name="RATE")
    return pressure, rate, ti_table(periods)


def ti_table(periods, t0=T0):
    rows = [{"start/hr": s, "end/hr": e, "duration/hr": e - s,
             "start/timestamp": t0 + pd.to_timedelta(s, unit="h"), "end/timestamp": t0 + pd.to_timedelta(e, unit="h"),
             "status": st} for s, e, st in periods if e > s]
    return pd.DataFrame(rows, columns=["start/hr", "end/hr", "duration/hr", "start/timestamp", "end/timestamp",
                                       "status"])


def synthetic_cases(n_cases, seed, profiles=None):
    """[(name, profile, description, days, pressure, rate, ti)] cycling through the profiles and lengths."""
    profiles = list(profiles or PROFILES)
    out = []
    for k in range(n_cases):
        prof = profiles[k % len(profiles)]
        days = DAYS[(k // len(profiles) + k) % len(DAYS)]
        desc, kw = PROFILES[prof]
        p, r, ti = make_history(days, seed * 1000 + k, **kw)
        out.append((f"synthetic_{k + 1:02d}_{prof}_{days}d", prof, f"{days} days, {desc}", days, p, r, ti))
    return out


def resample(series, rule):
    """Mean over fixed bins (rule like '5min' or '1h'); 'none' passes the series through."""
    if rule in (None, "", "none"):
        return series
    return series.resample(rule).mean()


def stress_case(scenario, base, seed, pressure_rule, rate_rule):
    """(pressure, rate, ti) for one stress scenario built from a base case.

    ``base`` holds the raw series (raw_pressure, raw_rate) and the TI table (transients)."""
    rng = np.random.default_rng(seed)
    rp, rr, ti = base["raw_pressure"], base["raw_rate"], base["transients"]
    if scenario == "raw":
        return rp, rr, ti
    if scenario == "long":
        p, r, ti = make_history(1095, seed + 77)
        return resample(p, pressure_rule), resample(r, rate_rule), ti
    p, r = resample(rp, pressure_rule), resample(rr, rate_rule)
    if scenario == "many":
        span = (rp.index[-1] - rp.index[0]).total_seconds() / 3600
        starts = np.arange(0.0, max(span - 6.0, 0.0), 2.0)
        status = np.where(np.arange(starts.size) % 2, "flowing", "shutin")
        return p, r, ti_table(list(zip(starts, starts + 6.0, status)), t0=rp.index[0])
    if scenario == "unsorted":
        return p.iloc[rng.permutation(len(p))], r.iloc[rng.permutation(len(r))], ti
    if scenario == "duplicates":
        def dup(s):
            k = np.sort(np.concatenate([np.arange(len(s)), rng.choice(len(s), max(1, len(s) // 20))]))
            return s.iloc[k]
        return dup(p), dup(r), ti
    if scenario == "tz_aware":
        ti = ti.copy()
        for c in ("start/timestamp", "end/timestamp"):
            ti[c] = pd.to_datetime(ti[c]).dt.tz_localize("Asia/Dubai")
        return p.tz_localize("Asia/Dubai"), r.tz_localize("Asia/Dubai"), ti
    if scenario == "irregular":
        keep_p = np.sort(rng.choice(len(rp), len(rp) // 7, replace=False))
        keep_r = np.sort(rng.choice(len(rr), len(rr) // 11, replace=False))
        return rp.iloc[keep_p], rr.iloc[keep_r], ti
    raise ValueError(f"unknown stress scenario {scenario}")
