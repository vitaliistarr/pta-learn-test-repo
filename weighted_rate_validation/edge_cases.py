"""
Edge cases for calculate_weighted_averaged_rate: public pta-learn vs this repository.

Each case calls ``calculate_weighted_averaged_rate`` with both implementations on the same inputs and
requires the exact same outcome: identical frames (values bit for bit, NaN positions, dtypes, index,
the Python type of every cell) or the same exception type. Warnings are recorded too, and the inputs
must come back unchanged. A seeded random fuzz run adds thousands of mixed inputs on top.
"""
from __future__ import annotations

import datetime as _dt
import warnings

import numpy as np
import pandas as pd

T0 = pd.Timestamp("2031-07-07 14:41:50.366400")


# ----------------------------------------------------------------------------------------
# Outcome capture and comparison
# ----------------------------------------------------------------------------------------

def _run(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result, error = fn(), None
        except Exception as exc:  # noqa: BLE001 - the exception is the result being compared
            result, error = None, exc
    return result, error, sorted({w.category.__name__ for w in caught})


def _cell_key(v):
    """Hashable, exact identity of one cell: type plus bits (NaN-aware)."""
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return (type(v).__name__, "nan" if f != f else np.float64(f).tobytes())
    if isinstance(v, pd.Timestamp):
        return ("Timestamp", int(v.asm8.view("i8")), str(v.unit), str(v.tz))
    if v is pd.NaT:
        return ("NaT",)
    return (type(v).__name__, repr(v))


def same_frame(a, b):
    """(equal, detail): exact equality of two weighted-rate frames."""
    if not (isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame)):
        return False, f"types differ: {type(a).__name__} vs {type(b).__name__}"
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return False, f"shape/columns differ {a.shape} vs {b.shape}"
    if list(a.dtypes.astype(str)) != list(b.dtypes.astype(str)):
        return False, f"dtypes differ {list(a.dtypes.astype(str))} vs {list(b.dtypes.astype(str))}"
    if not a.index.equals(b.index) or a.index.dtype != b.index.dtype:
        return False, "index differs"
    for c in a.columns:
        x, y = a[c], b[c]
        if x.dtype.kind in "fiub" and isinstance(x.dtype, np.dtype):
            xa, ya = x.to_numpy(), y.to_numpy()
            nan_x = np.isnan(xa) if xa.dtype.kind == "f" else np.zeros(len(xa), bool)
            nan_y = np.isnan(ya) if ya.dtype.kind == "f" else np.zeros(len(ya), bool)
            if not np.array_equal(nan_x, nan_y):
                return False, f"{c}: NaN positions differ"
            same = xa[~nan_x].tobytes() == ya[~nan_y].tobytes()
            if not same:
                d = np.abs(xa.astype(float) - ya.astype(float))
                return False, f"{c}: values differ (max abs diff {np.nanmax(d):.3g}, {int(np.sum(d > 0))} rows)"
        else:
            kx = [_cell_key(v) for v in x.tolist()]
            ky = [_cell_key(v) for v in y.tolist()]
            if kx != ky:
                i = next(i for i, (p, q) in enumerate(zip(kx, ky)) if p != q)
                return False, f"{c}: row {i} differs ({kx[i]} vs {ky[i]})"
    return True, ""


def compare_outcomes(ref_out, cand_out):
    (a, ea, wa), (b, eb, wb) = ref_out, cand_out
    if ea is not None or eb is not None:
        if ea is not None and eb is not None and type(ea) is type(eb):
            return "identical", f"both raise {type(ea).__name__}"
        return "DIFFERENT", (f"public: {type(ea).__name__ if ea is not None else f'{len(a)} rows'}; "
                             f"repo: {type(eb).__name__ if eb is not None else f'{len(b)} rows'}"
                             + (f" ({str(ea or eb)[:120]})"))
    ok, detail = same_frame(a, b)
    if not ok:
        return "DIFFERENT", detail
    note = f"{len(a)} rows, bit-identical"
    if wa != wb:
        return "identical (warnings differ)", note + f"; warnings public {wa or '-'} vs repo {wb or '-'}"
    return "identical", note


def _snapshot(obj):
    """Deep copy used to check that a call leaves its inputs unchanged."""
    return obj.copy(deep=True) if isinstance(obj, (pd.DataFrame, pd.Series)) else obj


def _unchanged(before, after):
    if isinstance(before, pd.DataFrame):
        try:
            pd.testing.assert_frame_equal(before, after, check_exact=True)
            return True
        except AssertionError:
            return False
    return True


def call_both(ref, cand, rate, bps, kwargs):
    """Run both implementations on private copies; returns (status, detail, warnings public, warnings repo)."""
    outs = []
    for impl in (ref, cand):
        r, b = _snapshot(rate), _snapshot(bps)
        out = _run(lambda: impl.weighted_rate(r, b, **kwargs))
        if not (_unchanged(rate, r) and _unchanged(bps, b)):
            return "DIFFERENT", f"{impl.label} modified its inputs", out[2], out[2]
        outs.append(out)
    status, detail = compare_outcomes(*outs)
    return status, detail, ", ".join(outs[0][2]), ", ".join(outs[1][2])


# ----------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------

def rate_frame(hours, rates, t0=T0, unit=None):
    """Rate frame the way pta_learn's to_dataframe_rate builds it: Timestamp, Rate, Time [h]."""
    hours = np.asarray(hours, float)
    ts = t0 + pd.to_timedelta(np.round(hours * 3600e9).astype(np.int64), unit="ns")
    df = pd.DataFrame({"Timestamp": ts, "Rate": rates})
    if unit:
        df["Timestamp"] = df["Timestamp"].astype(f"datetime64[{unit}]")
    df["Time"] = (df["Timestamp"] - t0).dt.total_seconds() / 3600 if len(df) else pd.Series(dtype=float)
    return df[["Timestamp", "Rate", "Time"]]


def breakpoints_frame(hours, t0=T0, label="shutin_bp", unit=None):
    """Breakpoints the way ti_workflow builds them: Time [h], Timestamp, label."""
    hours = np.asarray(hours, float)
    ts = t0 + pd.to_timedelta(np.round(hours * 3600e9).astype(np.int64), unit="ns")
    df = pd.DataFrame({"Time": hours, "Timestamp": ts, "label": [label] * len(hours)})
    if unit:
        df["Timestamp"] = df["Timestamp"].astype(f"datetime64[{unit}]")
    return df


def _typical(n=500, seed=0):
    """Step-rate history with a shut-in: hourly samples with small jitter and noise."""
    rng = np.random.default_rng(seed)
    hours = np.arange(n) + rng.uniform(-0.2, 0.2, n) * (np.arange(n) > 0)
    level = np.select([hours < 100, hours < 220, hours < 300, hours < 400], [250.0, 0.0, 180.0, 320.0], 140.0)
    rates = level + rng.normal(0, 3, n) * (level != 0)
    return rate_frame(hours, rates)


def srt_style_breakpoints(hours, t0=T0):
    """Breakpoints built like SRT: concatenated onto an empty frame with object columns."""
    bp = pd.DataFrame(columns=["Time", "Timestamp", "label"])
    data = breakpoints_frame(hours, t0, label="multibp")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.concat([bp, data], ignore_index=True)


def named_cases():
    rate = _typical()
    n = len(rate)
    bp_h = [0, 100, 220, 300, 400, 499.5]
    bps = breakpoints_frame(bp_h)
    at = np.arange(n)
    rng = np.random.default_rng(5)

    def with_rate(values, base=rate):
        r = base.copy()
        r["Rate"] = values
        return r

    def shuffled(df, seed=1):
        return df.iloc[np.random.default_rng(seed).permutation(len(df))]

    obj_bps = bps.astype({"Timestamp": object})
    obj_time_bps = bps.astype({"Time": object})
    year = rate_frame(np.arange(0, 8760, 1 / 60), 200 + 50 * np.sin(np.arange(0, 8760, 1 / 60) / 50))
    cases = [
        # --- sizes
        ("typical step-rate history", "hourly samples, 5 intervals with a shut-in", rate, bps, {}),
        ("no breakpoints", "empty breakpoint table", rate, bps.iloc[:0], {}),
        ("one breakpoint", "no interval", rate, bps.iloc[:1], {}),
        ("two breakpoints", "one interval", rate, bps.iloc[:2], {}),
        ("empty rate data", "no samples: every interval empty, threshold NaN", rate.iloc[:0], bps, {}),
        ("empty rate data, threshold given", "no samples with an explicit threshold", rate.iloc[:0], bps,
         {"shutin_threshold": 5.0}),
        ("one sample", "a single rate sample", rate.iloc[:1], bps, {}),
        ("one sample per interval", "one sample in each interval", rate_frame([10, 150, 250, 350, 450], [1., 2, 3, 4, 5]),
         bps, {"shutin_threshold": 1e-9}),
        ("one year of 1-min samples", "525 600 samples, 400 intervals (the audit case)", year,
         breakpoints_frame(np.sort(np.random.default_rng(7).uniform(0, 8760, 400))), {}),
        # --- interval edges
        ("breakpoints on sample times", "a sample exactly at an interval start belongs to it, at the end it does not",
         rate_frame(np.arange(0, 50.0), np.arange(50.0)), breakpoints_frame([0, 10, 20, 30, 49]), {"shutin_threshold": 1e-9}),
        ("breakpoints between samples", "sub-second offsets from the samples",
         rate, breakpoints_frame(np.array(bp_h) + 1e-4), {}),
        ("breakpoints before and after the data", "intervals partly or fully outside the samples",
         rate, breakpoints_frame([-500, -100, 0, 250, 600, 900]), {}),
        ("interval inside a gap", "no samples between two breakpoints",
         rate[(rate["Time"] < 150) | (rate["Time"] > 260)].reset_index(drop=True), bps, {}),
        ("zero-length interval", "two equal breakpoints", rate, breakpoints_frame([0, 100, 100, 300]), {}),
        ("decreasing breakpoints", "end before start selects nothing", rate, breakpoints_frame([300, 100, 200, 0]), {}),
        ("unsorted breakpoints", "breakpoints in random order", rate, shuffled(bps), {}),
        ("NaT breakpoint", "missing breakpoint timestamp",
         rate, bps.assign(Timestamp=bps["Timestamp"].where(bps.index != 2)), {}),
        ("all breakpoints NaT", "every breakpoint missing", rate, bps.assign(Timestamp=pd.NaT), {}),
        # --- rate timestamps
        ("duplicate rate timestamps", "repeated samples", rate_frame(np.repeat(np.arange(0, 200.0), 2), np.arange(400.0)),
         bps, {"shutin_threshold": 1e-9}),
        ("unsorted rate samples", "samples out of time order (mask fallback)", shuffled(rate), bps, {}),
        ("one swapped pair", "almost sorted samples (mask fallback)", rate.iloc[np.r_[0:10, 11, 10, 12:n]], bps, {}),
        ("NaT in rate timestamps", "missing sample time (mask fallback)",
         rate.assign(Timestamp=rate["Timestamp"].where(at != 40)), bps, {}),
        ("sub-second sampling", "0.25 s samples (datetime64[s] truncation inside the formula)",
         rate_frame(np.arange(0, 0.05, 0.25 / 3600), 100 + np.arange(720.0)), breakpoints_frame([0, 0.01, 0.0333, 0.05]),
         {"shutin_threshold": 1e-9}),
        ("seconds resolution", "datetime64[s] rate timestamps", rate_frame(np.round(rate["Time"], 3), rate["Rate"], unit="s"),
         bps, {}),
        ("milliseconds breakpoints", "datetime64[ms] breakpoints, ns samples", rate, breakpoints_frame(bp_h, unit="ms"), {}),
        ("microseconds everywhere", "datetime64[us] samples and breakpoints", rate_frame(rate["Time"], rate["Rate"], unit="us"),
         breakpoints_frame(bp_h, unit="us"), {}),
        ("time-zone aware", "UTC timestamps on both sides (mask fallback)",
         rate.assign(Timestamp=rate["Timestamp"].dt.tz_localize("UTC")),
         bps.assign(Timestamp=bps["Timestamp"].dt.tz_localize("UTC")), {}),
        ("time-zone mismatch", "UTC samples, naive breakpoints: raises",
         rate.assign(Timestamp=rate["Timestamp"].dt.tz_localize("UTC")), bps, {}),
        ("rate timestamps as strings", "object column of text (mask fallback)",
         rate.assign(Timestamp=rate["Timestamp"].astype(str)), bps, {}),
        ("far-future dates", "year 2250, close to the nanosecond limit", rate_frame(rate["Time"], rate["Rate"],
                                                                                  t0=pd.Timestamp("2250-01-01")),
         breakpoints_frame(bp_h, t0=pd.Timestamp("2250-01-01")), {}),
        ("dates outside the ns range", "year 3000 in seconds resolution (mask fallback)",
         rate_frame(rate["Time"], rate["Rate"], t0=pd.Timestamp("2000-01-01"), unit="s").assign(
             Timestamp=lambda d: d["Timestamp"] + np.timedelta64(1000 * 365 * 86400, "s")),
         breakpoints_frame(bp_h, t0=pd.Timestamp("2000-01-01"), unit="s").assign(
             Timestamp=lambda d: d["Timestamp"] + np.timedelta64(1000 * 365 * 86400, "s")), {}),
        # --- breakpoint table types
        ("object Timestamp breakpoints", "Timestamps in an object column", rate, obj_bps, {}),
        ("object Time breakpoints", "Time in an object column", rate, obj_time_bps, {}),
        ("SRT-style breakpoints", "concatenated onto an empty frame like SRT does", rate, srt_style_breakpoints(bp_h), {}),
        ("integer Time", "Time as int64", rate, bps.assign(Time=np.round(bp_h).astype(np.int64)), {}),
        ("breakpoints as strings", "Timestamp column of text: raises or falls back",
         rate, bps.assign(Timestamp=bps["Timestamp"].astype(str)), {}),
        ("datetime.datetime breakpoints", "Python datetimes in an object column (mask fallback)",
         rate, bps.assign(Timestamp=pd.Series([t.to_pydatetime() for t in bps["Timestamp"]], dtype=object)), {}),
        ("numpy datetime64 objects", "np.datetime64 values in an object column (mask fallback)",
         rate, bps.assign(Timestamp=pd.Series(list(bps["Timestamp"].to_numpy()), dtype=object)), {}),
        ("breakpoints only Timestamp/Time", "no label column", rate, bps[["Timestamp", "Time"]], {}),
        ("breakpoints non-default index", "index 10..15", rate, bps.set_index(np.arange(10, 16)), {}),
        ("missing Time column", "raises KeyError", rate, bps.drop(columns="Time"), {}),
        ("missing Timestamp column", "raises KeyError", rate, bps.drop(columns="Timestamp"), {}),
        ("duplicate column names", "two Timestamp columns in the breakpoints (mask fallback)",
         rate, pd.concat([bps, bps[["Timestamp"]]], axis=1), {}),
        # --- rate values
        ("NaN rate", "missing rate value inside an interval", with_rate(np.where(at == 30, np.nan, rate["Rate"])), bps, {}),
        ("inf rate", "infinite rate value", with_rate(np.where(at == 30, np.inf, rate["Rate"])), bps, {}),
        ("all NaN rates", "threshold is NaN", with_rate(np.full(n, np.nan)), bps, {}),
        ("negative rates", "production sign convention", with_rate(-rate["Rate"]), bps, {}),
        ("integer rates", "int64 rate column", with_rate(np.round(rate["Rate"]).astype(np.int64)), bps, {}),
        ("float32 rates", "single precision rates", with_rate(rate["Rate"].astype(np.float32)), bps, {}),
        ("nullable Float64 rates", "pandas extension dtype (mask fallback)", with_rate(pd.array(
            [None] + list(rate["Rate"][1:]), dtype="Float64")), bps, {}),
        ("rates as text", "object strings: raises", with_rate(rate["Rate"].astype(str)), bps, {}),
        ("huge rates", "1e300: products overflow to inf", with_rate(rate["Rate"] * 1e298), bps, {}),
        ("tiny rates", "denormal values", with_rate(rate["Rate"] * 1e-320), bps, {"shutin_threshold": 1e-330}),
        ("constant rate", "every interval the same value", with_rate(np.full(n, 123.456)), bps, {}),
        # --- threshold and options
        ("threshold 0", "0 means: compute it from the data", rate, bps, {"shutin_threshold": 0}),
        ("threshold above every rate", "every interval set to 0", rate, bps, {"shutin_threshold": 1e6}),
        ("negative threshold", "nothing is zeroed", rate, bps, {"shutin_threshold": -1.0}),
        ("NaN threshold", "comparisons with NaN", rate, bps, {"shutin_threshold": float("nan")}),
        ("zero_q_frac 0.5", "higher automatic threshold", rate, bps, {"zero_q_frac": 0.5}),
        # --- frame layout
        ("rate non-default index", "index 1000..", rate.set_index(np.arange(1000, 1000 + n)), bps, {}),
        ("rate duplicate index labels", "every label twice", rate.set_index(np.repeat(np.arange(n // 2 + 1), 2)[:n]), bps, {}),
        ("rate extra columns", "unrelated columns", rate.assign(Other="x", Pressure=1.0), bps, {}),
        ("rate columns reordered", "Rate before Timestamp", rate[["Rate", "Time", "Timestamp"]], bps, {}),
        ("rate without Time column", "only Timestamp and Rate", rate[["Timestamp", "Rate"]], bps, {}),
        ("rate Timestamp as index only", "raises KeyError", rate.set_index("Timestamp"), bps, {}),
        ("random samples, many intervals", "2 000 irregular samples, 300 intervals",
         rate_frame(np.sort(rng.uniform(0, 500, 2000)), rng.normal(100, 30, 2000)),
         breakpoints_frame(np.sort(rng.uniform(-10, 510, 301))), {}),
    ]
    return [{"case": c, "description": d, "rate": r, "bps": b, "kwargs": k} for c, d, r, b, k in cases]


def fuzz_cases(count, seed=0):
    """Random mixes of sizes, sampling, gaps, duplicates, unsorted rows, NaN/NaT, units and dtypes."""
    rng = np.random.default_rng(seed)
    for k in range(count):
        n = int(rng.choice([0, 1, 2, 3, 5, 10, 30, 100, 300, 1000]))
        span = float(rng.choice([0.01, 1, 24, 500, 8760]))
        hours = np.sort(rng.uniform(0, span, n)) if rng.random() < 0.5 else np.linspace(0, span, n)
        if n and rng.random() < 0.3:                          # duplicates / coarse rounding
            hours = np.round(hours, int(rng.integers(0, 3)))
        if n > 5 and rng.random() < 0.2:                      # a gap
            a, b = sorted(rng.uniform(0, span, 2))
            hours = hours[(hours < a) | (hours > b)]
        m = len(hours)
        levels = rng.choice([0.0, 50, 100, 250, -80], size=4)
        rates = levels[np.minimum((hours / max(span, 1e-9) * 4).astype(int), 3)] + rng.normal(0, rng.choice([0, 0.1, 5]), m)
        if m and rng.random() < 0.08:
            rates[int(rng.integers(0, m))] = rng.choice([np.nan, np.inf, -np.inf])
        rate = rate_frame(hours, rates, unit=str(rng.choice(["ns", "ns", "us", "ms", "s"])))
        if m > 2 and rng.random() < 0.08:                     # unsorted rows
            i, j = rng.choice(m, 2, replace=False)
            rate = rate.iloc[np.r_[np.delete(np.arange(m), [i, j]), j, i]]
        if m and rng.random() < 0.04:                          # NaT sample
            rate = rate.assign(Timestamp=rate["Timestamp"].where(np.arange(m) != int(rng.integers(0, m))))
        r = rng.random()
        if r < 0.05:
            rate = rate.assign(Rate=rate["Rate"].astype(np.float32))
        elif r < 0.08 and np.isfinite(rate["Rate"]).all():
            rate = rate.assign(Rate=np.round(rate["Rate"]).astype(np.int64))

        nb = int(rng.choice([0, 1, 2, 3, 5, 10, 40]))
        bh = rng.uniform(-0.1 * span, 1.1 * span, nb)
        if rng.random() < 0.8:
            bh = np.sort(bh)
        if nb and m and rng.random() < 0.3:                   # on sample times
            bh[: nb // 2] = rng.choice(hours, nb // 2)
            bh = np.sort(bh)
        bps = breakpoints_frame(bh, unit=str(rng.choice(["ns", "ns", "us", "s"])))
        if nb and rng.random() < 0.05:
            bps = bps.assign(Timestamp=bps["Timestamp"].where(np.arange(nb) != int(rng.integers(0, nb))))
        r = rng.random()
        if r < 0.1:
            bps = bps.astype({"Timestamp": object})
        elif r < 0.15:
            bps = srt_style_breakpoints(bh)
        elif r < 0.2:
            bps = bps.astype({"Time": object})
        kwargs = {}
        r = rng.random()
        if r < 0.3:
            kwargs["shutin_threshold"] = float(rng.choice([1e-12, 1.0, 60.0, 1e6, 0.0]))
        elif r < 0.4:
            kwargs["zero_q_frac"] = float(rng.uniform(0, 1))
        yield {"case": f"random #{k}", "description": f"samples={m} breakpoints={nb} span={span:g} h",
               "rate": rate, "bps": bps, "kwargs": kwargs}


def run_cases(ref, cand, cases, log=None):
    rows = []
    for c in cases:
        status, detail, w_pub, w_repo = call_both(ref, cand, c["rate"], c["bps"], c["kwargs"])
        rows.append({"case": c["case"], "description": c["description"], "samples": len(c["rate"]),
                     "intervals": max(len(c["bps"]) - 1, 0), "path": cand.path(c["rate"], c["bps"]),
                     "status": status, "detail": detail, "warnings_public": w_pub, "warnings_repo": w_repo})
        if log:
            flag = "ok " if status.startswith("identical") else "FAIL"
            log(f"    [{flag}] {c['case']:<38} {detail[:70]}")
    return rows


def run_all(ref, cand, fuzz=3000, seed=0, log=print):
    """Named cases (one row each) and a fuzz summary (rows for any difference)."""
    named = run_cases(ref, cand, named_cases(), log=log)
    fuzz_rows = []
    for k, c in enumerate(fuzz_cases(fuzz, seed)):
        fuzz_rows += run_cases(ref, cand, [c])
        if log and (k + 1) % 500 == 0:
            log(f"    random inputs: {k + 1}/{fuzz}, "
                f"{sum(r['status'] == 'DIFFERENT' for r in fuzz_rows)} different so far")
    fz = pd.DataFrame(fuzz_rows)
    summary = {"count": len(fuzz_rows), "seed": seed}
    if len(fz):
        summary.update({
            "identical": int(fz["status"].str.startswith("identical").sum()),
            "different": int((fz["status"] == "DIFFERENT").sum()),
            "both_raise": int(fz["detail"].str.startswith("both raise").sum()),
            "binary_search": int((fz["path"] == "binary search").sum()),
            "mask_fallback": int((fz["path"] == "mask fallback").sum()),
            "no_interval": int((fz["path"] == "no interval").sum()),
            "warnings_differ": int((fz["status"] == "identical (warnings differ)").sum()),
        })
    failures = [r for r in fuzz_rows if r["status"] == "DIFFERENT"]
    return named, summary, failures
