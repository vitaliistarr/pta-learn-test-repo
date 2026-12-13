"""
Synthetic rate histories for the weighted-rate validation, written as app datasets.

Each model builds a rate series (Series with a DatetimeIndex, like the app's ``<well>_RATE.pkl``) and the
breakpoints that ti_workflow would put around it (start, end, shut-in edges, multi-rate steps), then
``write_dataset`` saves it in the app layout (``_aw/state.json`` + ``<well>_BHP.pkl`` + ``<well>_RATE.pkl``)
so run_validation.py, and the other validation suites, can load it like a real dataset.

The base sampling follows the repository's reference rate data (data/ti_r.csv): piecewise-constant rates
with shut-ins, dense samples right after each change and 2.4 h samples in between.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

T0 = pd.Timestamp("2031-07-07 14:41:50.366400")

MODELS = {
    # name: (description, what it stresses)
    "step_rate": ("Steps and shut-ins sampled like data/ti_r.csv", "dense samples after each change, 2.4 h between"),
    "noisy_steps": ("Steps with 5% noise, regular 1-min samples", "many samples per interval"),
    "ramps": ("Linear ramps between rate levels", "rate changes inside intervals"),
    "gaps": ("Logger outages of 1 to 10 days", "intervals with few or no samples"),
    "irregular": ("Random sample spacing, repeated and sub-second timestamps", "duplicates, odd spacing"),
    "many_intervals": ("A rate change every 1 to 6 hours", "hundreds of intervals"),
    "near_threshold": ("Low rates around the shut-in threshold", "zeroing of small averages"),
    "long_record": ("One year of 1-minute samples, 400 intervals", "the audit's slow case"),
}


def _schedule(rng, span_h, n_changes, shut_frac=0.3, levels=(130, 160, 220, 250, 300, 320, 350)):
    """Change times and rate levels: piecewise constant, some periods shut in (rate 0)."""
    t = np.sort(rng.uniform(0.02 * span_h, 0.98 * span_h, n_changes))
    q = np.where(rng.random(n_changes + 1) < shut_frac, 0.0, rng.choice(levels, n_changes + 1)).astype(float)
    for i in range(1, len(q)):                                  # every change is a change
        if q[i] == q[i - 1]:
            q[i] = rng.choice([lv for lv in levels if lv != q[i - 1]]) if q[i - 1] != 0 else float(rng.choice(levels))
    return t, q


def _level(hours, t_changes, q_levels):
    return q_levels[np.searchsorted(t_changes, hours, side="right")]


def _adaptive_hours(rng, span_h, t_changes, base=2.4):
    """2.4 h base grid plus log-spaced samples (2 s to 2 h) after each change, like data/ti_r.csv."""
    grid = np.arange(0, span_h, base)
    dense = [tc + np.geomspace(2 / 3600, 2.0, 14) for tc in t_changes]
    h = np.unique(np.concatenate([grid, *dense]))
    return h[h <= span_h]


def _breakpoints(t_changes, q_levels, span_h, rng, jitter_h=0.0):
    """start, end, shut-in edges and multi-rate steps, labelled as find_all_breakpoints labels them."""
    rows = [(0.0, "start"), (span_h, "end")]
    for tc, q_before, q_after in zip(t_changes, q_levels[:-1], q_levels[1:]):
        lab = "shutin" if (q_before == 0) != (q_after == 0) else "multibp"
        rows.append((float(tc + (rng.uniform(-jitter_h, jitter_h) if jitter_h else 0.0)), lab))
    rows.sort()
    return rows


def generate(model, seed=0, scale=1.0):
    """(rate Series, breakpoint rows [(hours, label)], description). scale shrinks the record (quick runs)."""
    rng = np.random.default_rng(seed)
    if model == "step_rate":
        span = 5720 * scale
        tc, ql = _schedule(rng, span, 12)
        h = _adaptive_hours(rng, span, tc)
        q = _level(h, tc, ql)
        bps = _breakpoints(tc, ql, span, rng)
    elif model == "noisy_steps":
        span = 2000 * scale
        tc, ql = _schedule(rng, span, 25)
        h = np.arange(0, span, 1 / 60)
        q = _level(h, tc, ql)
        q = q * (1 + rng.normal(0, 0.05, len(h)))
        bps = _breakpoints(tc, ql, span, rng, jitter_h=0.5)
    elif model == "ramps":
        span = 3000 * scale
        tc, ql = _schedule(rng, span, 20, shut_frac=0.2)
        h = np.arange(0, span, 0.25)
        q = np.interp(h, np.r_[0, tc, span], np.r_[ql, ql[-1]])
        bps = _breakpoints(tc, ql, span, rng, jitter_h=2.0)
    elif model == "gaps":
        span = 4000 * scale
        tc, ql = _schedule(rng, span, 18)
        h = _adaptive_hours(rng, span, tc, base=0.5)
        keep = np.ones(len(h), bool)
        for a in rng.uniform(0, span, 8):
            keep &= ~((h > a) & (h < a + rng.uniform(24, 240)))
        h = h[keep]
        q = _level(h, tc, ql)
        bps = _breakpoints(tc, ql, span, rng)
    elif model == "irregular":
        span = 1500 * scale
        tc, ql = _schedule(rng, span, 15)
        h = np.cumsum(rng.exponential(0.2, int(span / 0.2)))
        h = h[h < span]
        dup = rng.choice(len(h), len(h) // 20, replace=False)
        h = np.sort(np.r_[h, h[dup], h[dup[: len(dup) // 2]] + rng.uniform(0, 1, len(dup) // 2) / 3600])
        q = _level(h, tc, ql) + rng.normal(0, 2, len(h)) * (_level(h, tc, ql) != 0)
        bps = _breakpoints(tc, ql, span, rng, jitter_h=0.1)
    elif model == "many_intervals":
        span = 2400 * scale
        tc = np.cumsum(rng.uniform(1, 6, int(span / 3.5)))
        tc = tc[tc < span * 0.99]
        ql = np.where(rng.random(len(tc) + 1) < 0.2, 0.0, rng.uniform(50, 400, len(tc) + 1))
        h = np.arange(0, span, 1 / 12)
        q = _level(h, tc, ql)
        bps = _breakpoints(tc, ql, span, rng)
    elif model == "near_threshold":
        span = 2000 * scale
        tc, ql = _schedule(rng, span, 30, shut_frac=0.0, levels=(300, 310, 320))
        ql[::3] = rng.uniform(25, 35, len(ql[::3]))           # around 10% of the 90th percentile
        h = np.arange(0, span, 0.1)
        q = _level(h, tc, ql) + rng.normal(0, 1, len(h))
        bps = _breakpoints(tc, ql, span, rng)
    elif model == "long_record":
        span = 8760 * scale
        h = np.arange(0, span, 1 / 60)
        q = 200 + 50 * np.sin(h / 50) + rng.normal(0, 3, len(h))
        cuts = np.sort(rng.uniform(0, span, 398))
        bps = [(0.0, "start")] + [(float(c), "multibp") for c in cuts] + [(float(span), "end")]
    else:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    ts = T0 + pd.to_timedelta(np.round(np.asarray(h) * 3600e9).astype(np.int64), unit="ns")
    rate = pd.Series(np.asarray(q, float), index=pd.DatetimeIndex(ts, name="Timestamp"), name="RATE")
    return rate, bps, MODELS[model][0]


def breakpoint_frame(bps, t0=T0):
    hours = np.array([b[0] for b in bps], float)
    return pd.DataFrame({"Time": hours,
                         "Timestamp": t0 + pd.to_timedelta(np.round(hours * 3600e9).astype(np.int64), unit="ns"),
                         "label": [b[1] for b in bps]})


def pressure_for(rate):
    """A plausible BHP response to the rate history (only so the dataset is complete; not validated here)."""
    h = (rate.index - rate.index[0]).total_seconds().to_numpy() / 3600
    q = rate.to_numpy()
    change = np.flatnonzero(np.r_[True, np.abs(np.diff(q)) > 20])
    p = np.full(len(h), 300.0)
    prev = 0.0
    for i in change[:200]:
        dq = q[i] - prev
        prev = q[i]
        dt = np.clip(h - h[i], 0, None)
        p += 0.02 * dq * np.log1p(dt * 50)
    return pd.Series(p, index=rate.index.copy(), name="BHP")


def _iso(ts):
    return [None if pd.isna(t) else pd.Timestamp(t).isoformat() for t in ts]


def _num(x):
    x = float(x)
    return None if x != x or x in (float("inf"), float("-inf")) else (int(x) if x.is_integer() else x)


def frame_to_state(df):
    """DataFrame as the dict of columns the app keeps in state.json (timestamps as ISO text)."""
    out = {}
    for c in df.columns:
        s = df[c]
        if s.dtype.kind == "M":
            out[c] = _iso(s)
        elif s.dtype.kind in "fiu":
            out[c] = [_num(v) for v in s]
        else:
            out[c] = [v if isinstance(v, (str, int, float, bool, type(None))) else str(v) for v in s]
    return out


def ti_table_rows(bp, w_rate):
    """One TI-table row per interval (status shutin when its weighted rate is 0), loglog flag on."""
    rows = []
    for i, r in w_rate.reset_index(drop=True).iterrows():
        rows.append({"id": i, "status": "shutin" if r["Weighted Averaged Rate"] == 0 else "flowing",
                     "start/hr": _num(r["Start Time"]), "end/hr": _num(r["End Time"]),
                     "duration/hr": _num(r["End Time"] - r["Start Time"]),
                     "start/timestamp": pd.Timestamp(r["Start Timestamp"]).isoformat(),
                     "end/timestamp": pd.Timestamp(r["End Timestamp"]).isoformat(), "loglog": True})
    return rows


def write_dataset(dest_aw, rate, bp, w_rate, df_rate, well="SYN", description=""):
    """App-layout dataset: state.json (TI table, breakpoints, weighted rates, df_q) and the two pickles."""
    dest_aw.mkdir(parents=True, exist_ok=True)
    rate.to_pickle(dest_aw / f"{well}_RATE.pkl")
    bhp = pressure_for(rate)
    bhp.to_pickle(dest_aw / f"{well}_BHP.pkl")
    df_p = pd.DataFrame({"Timestamp": bhp.index, "Pressure": bhp.to_numpy(),
                         "Time": (bhp.index - bhp.index[0]).total_seconds() / 3600})
    state = {"store": {"ti_store": {
        "description": {"well": well, "pressure label": "BHP", "rate label": "RATE",
                        "comment": f"synthetic: {description} (weighted_rate_validation)"},
        "all_breakpoints": frame_to_state(bp),
        "w_rate": frame_to_state(w_rate),
        "df_p": frame_to_state(df_p),
        "df_q": frame_to_state(df_rate),
    }}, "table": {"ti_table_state": {"data": ti_table_rows(bp, w_rate)}}}
    (dest_aw / "state.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    return dest_aw
