"""Generate synthetic log-log pressure transients for benchmarking PatternRecognition.

Each transient mimics the reference files in data/*_loglog_transient*.csv:
~130 log-spaced points from 1e-5 to 1e3 hr, wellbore-storage unit slope with a
hump, then a sequence of flow regimes with different derivative slopes.
Pressure is the integral of the derivative over ln(t), so the pair is consistent.

Usage:
    python benchmarks/generate_synthetic.py OUT_DIR [--groups N] [--seed S]
Writes OUT_DIR/group_XX/transient_Y.csv (columns Time, Pressure, Derivative)
and OUT_DIR/manifest.csv describing the slopes used.
"""
import argparse
import os

import numpy as np
import pandas as pd

# Derivative slopes to draw middle / late regimes from (log-log).
MID_SLOPES = [0.0, 0.0, 0.1, 0.176, 0.25, 0.364, 0.5, -0.1, -0.176, -0.25, -0.364, -0.5]
LATE_SLOPES = [0.0, 0.25, 0.5, 1.0, -0.25, -0.5, -0.7, -1.0]


def make_transient(rng, mid_slope, late_slope, t_mid, t_late, n_points=130,
                   noise=0.01, level=None, t_start=None, t_end=3.0):
    """Build one transient. Times in log10(hr)."""
    t_start = rng.uniform(-5.0, -4.6) if t_start is None else t_start
    logt = np.linspace(t_start, t_end, n_points)
    level = rng.uniform(0.8, 1.4) if level is None else level  # log10 of radial derivative

    # Piecewise slope profile with smooth (logistic) transitions:
    # WBS (slope 1) -> hump down (slope ~ -0.6) -> radial (0) -> mid -> late
    t_wbs_end = rng.uniform(-2.6, -2.0)
    t_hump_end = t_wbs_end + rng.uniform(0.6, 1.0)
    breaks = [t_wbs_end, t_hump_end, t_mid, t_late]
    slopes = [1.0, rng.uniform(-0.7, -0.4), 0.0, mid_slope, late_slope]
    width = 0.08

    slope_profile = np.full_like(logt, slopes[0])
    for b, s_prev, s_next in zip(breaks, slopes[:-1], slopes[1:]):
        w = 1.0 / (1.0 + np.exp(-(logt - b) / width))
        slope_profile = slope_profile + w * (s_next - s_prev)

    # Integrate slope to get log-derivative, anchor radial level at t_hump_end..t_mid
    dlogt = np.diff(logt)
    logd = np.concatenate(([0.0], np.cumsum(0.5 * (slope_profile[1:] + slope_profile[:-1]) * dlogt)))
    anchor = np.argmin(np.abs(logt - 0.5 * (t_hump_end + t_mid)))
    logd = logd - logd[anchor] + level
    logd = logd + rng.normal(0, noise, size=logd.shape)

    t = 10 ** logt
    deriv = 10 ** logd
    # dp/dln(t) = deriv  ->  p(t) = p(t0) + integral deriv dln t; at early time p ~ deriv (unit slope)
    lnt = np.log(t)
    p = deriv[0] + np.concatenate(([0.0], np.cumsum(0.5 * (deriv[1:] + deriv[:-1]) * np.diff(lnt))))
    return pd.DataFrame({'Time': np.round(t, 8), 'Pressure': np.round(p, 6), 'Derivative': np.round(deriv, 6)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir')
    ap.add_argument('--groups', type=int, default=24)
    ap.add_argument('--per-group', type=int, default=3)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rows = []
    for g in range(args.groups):
        gdir = os.path.join(args.out_dir, f'group_{g:02d}')
        os.makedirs(gdir, exist_ok=True)
        stable = g % 2 == 0  # even groups share mid regime slope (stable pattern), odd ones change
        mid = rng.choice(MID_SLOPES)
        t_mid = rng.uniform(0.3, 1.2)
        for k in range(args.per_group):
            mid_k = mid if stable else rng.choice(MID_SLOPES)
            late_k = rng.choice(LATE_SLOPES)
            t_mid_k = t_mid + rng.uniform(-0.15, 0.15)
            t_late_k = t_mid_k + rng.uniform(0.9, 1.6)
            noise = rng.uniform(0.0, 0.02)
            df = make_transient(rng, mid_k, late_k, t_mid_k, t_late_k, noise=noise)
            df.to_csv(os.path.join(gdir, f'transient_{k + 1}.csv'), index=False)
            rows.append(dict(group=g, transient=k + 1, stable=stable, mid_slope=mid_k, late_slope=late_k,
                             t_mid=round(t_mid_k, 3), t_late=round(t_late_k, 3), noise=round(noise, 4)))
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'manifest.csv'), index=False)
    print(f'Wrote {len(rows)} transients in {args.groups} groups to {args.out_dir}')


if __name__ == '__main__':
    main()
