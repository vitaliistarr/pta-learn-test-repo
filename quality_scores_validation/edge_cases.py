"""
Edge cases for the quality-score speed-up: public pta-learn vs this repository.

The speed-up changes three things in transient_quality_scores.py:

* every time window (``series[(index >= start) & (index < end)]``) is found with two binary searches on a
  sorted index (``_time_window``), falling back to the mask for anything else;
* the paired Wilcoxon test calls scipy's core test directly for plain finite float64 samples
  (``_wilcoxon_pvalue``), falling back to ``scipy.stats.wilcoxon`` for anything else;
* for 3 to 13 pairs with ties or zero differences, scipy's sign-flip permutation test is replaced by an
  exact count of the same null distribution (``_signed_rank_permutation_pvalue``).

Each case calls one public function (extract_pressure_features, extract_rate_features,
extract_stat_test_results, compute_features, compute_scores) on both implementations with the same input
and requires the same outcome: identical values (NaN-aware), dtypes, index and columns, or the same
exception type. A seeded random run adds hundreds of mixed inputs on top.
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd

T0 = pd.Timestamp("2030-01-01")


# ----------------------------------------------------------------------------------------
# Outcome capture and comparison (same rules as the other validation suites)
# ----------------------------------------------------------------------------------------

def _run(fn):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        try:
            return fn(), None
        except Exception as exc:  # noqa: BLE001 - recorded and compared
            return None, exc


def same_value(a, b):
    """(equal, detail) for frames, series, arrays, dicts, lists and scalars; exact, NaN-aware, dtype-aware."""
    if isinstance(a, (pd.DataFrame, pd.Series)) or isinstance(b, (pd.DataFrame, pd.Series)):
        if type(a) is not type(b):
            return False, "type differs"
        if a.shape != b.shape:
            return False, f"shape differs {a.shape} vs {b.shape}"
        if isinstance(a, pd.DataFrame):
            if list(a.columns) != list(b.columns):
                return False, "columns differ"
            if list(a.dtypes.astype(str)) != list(b.dtypes.astype(str)):
                return False, "dtypes differ"
        elif str(a.dtype) != str(b.dtype) or a.name != b.name:
            return False, "dtype or name differs"
        if not a.index.equals(b.index) or str(a.index.dtype) != str(b.index.dtype):
            return False, "index differs"
        if a.equals(b):
            return True, ""
        fa = a.to_frame() if isinstance(a, pd.Series) else a
        fb = b.to_frame() if isinstance(b, pd.Series) else b
        num = fa.select_dtypes("number")
        diff = (num - fb[num.columns]).abs().to_numpy(float)
        return False, f"values differ (max abs diff {np.nanmax(diff) if diff.size else float('nan'):.3g})"
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            return False, f"shape/dtype differ {a.shape} {a.dtype} vs {b.shape} {b.dtype}"
        if np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
            return True, ""
        return False, f"values differ (max abs diff {np.nanmax(np.abs(a.astype(float) - b.astype(float))):.3g})"
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a.keys()) != list(b.keys()):
            return False, f"keys differ {list(a)} vs {list(b)}"
        for k in a:
            ok, det = same_value(a[k], b[k])
            if not ok:
                return False, f"{k}: {det}"
        return True, ""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False, f"length differs {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            ok, det = same_value(x, y)
            if not ok:
                return False, f"[{i}] {det}"
        return True, ""
    if type(a) is not type(b):
        return False, f"type differs {type(a).__name__} vs {type(b).__name__}"
    try:
        eq = (a == b) or (a != a and b != b)
    except Exception:  # noqa: BLE001
        eq = False
    return bool(eq), "" if eq else f"{a!r} vs {b!r}"


def compare_outcomes(ref_out, cand_out):
    (a, ea), (b, eb) = ref_out, cand_out
    if ea or eb:
        if ea is not None and eb is not None and type(ea) is type(eb):
            return "identical (both raise)", f"{type(ea).__name__}: {str(ea)[:90]}"
        return "different", (f"public raised {type(ea).__name__ if ea else '-'}"
                             f" / repo raised {type(eb).__name__ if eb else '-'}: {str(ea or eb)[:120]}")
    ok, detail = same_value(a, b)
    return ("identical" if ok else "different"), detail


# ----------------------------------------------------------------------------------------
# The calls compared
# ----------------------------------------------------------------------------------------

def call(fn_name, *args, **kwargs):
    """A function of the implementation's transient_quality_scores module, called on copies of the input."""
    def make(impl):
        def fn():
            a = [x.copy() if isinstance(x, (pd.Series, pd.DataFrame)) else x for x in args]
            res = getattr(impl.qs, fn_name)(*a, **kwargs)
            return list(res) if isinstance(res, tuple) else res
        return fn
    return make


def series(n, freq="1h", seed=0, level=1000.0, noise=10.0, start=T0, name="x"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq=freq)
    return pd.Series(level + rng.normal(0, noise, n), index=idx, name=name)


def table(rows):
    """TI table from (start, end) Timestamps; duration from the difference unless given."""
    out = []
    for r in rows:
        s, e = r[0], r[1]
        d = r[2] if len(r) > 2 else (e - s).total_seconds() / 3600 if isinstance(e, pd.Timestamp) and \
            isinstance(s, pd.Timestamp) and s is not pd.NaT and e is not pd.NaT else float("nan")
        out.append({"start/timestamp": s, "end/timestamp": e, "duration/hr": d, "status": "shutin"})
    return pd.DataFrame(out)


def h(x):
    return pd.Timedelta(hours=x)


# ----------------------------------------------------------------------------------------
# Named cases
# ----------------------------------------------------------------------------------------

def named_cases():
    """[(group, case, description, n, make)]"""
    rate = series(24 * 20, "1h", seed=1, name="RATE")
    pres = series(12 * 24 * 20, "5min", seed=2, level=300, noise=0.5, name="BHP")
    s, e = T0 + h(100), T0 + h(130)
    cases = []

    def add(group, case, desc, make, n=None):
        cases.append((group, case, desc, n, make))

    # --- time windows: positions, bounds, index layouts
    for fn, extra in (("extract_pressure_features", ()), ("extract_rate_features", (30.0,)),
                      ("extract_stat_test_results", (30.0,))):
        sr = pres if fn == "extract_pressure_features" else rate
        kw_args = lambda a, b, x=sr: (a, b, *extra, x)  # noqa: E731
        g = f"window {fn.replace('extract_', '')}"
        add(g, "interior", "transient inside the data", call(fn, *kw_args(s, e)), len(sr))
        add(g, "on sample times", "bounds exactly on sample timestamps", call(fn, *kw_args(T0 + h(5), T0 + h(40))))
        add(g, "between samples", "bounds between samples (sub-second offsets)",
            call(fn, *kw_args(T0 + h(5) + pd.Timedelta(1, "ns"), T0 + h(40) - pd.Timedelta(1, "ns"))))
        add(g, "at start", "starts at the first sample", call(fn, *kw_args(T0, T0 + h(20))))
        add(g, "before data", "starts before the data", call(fn, *kw_args(T0 - h(50), T0 + h(10))))
        add(g, "after data", "lies after the data", call(fn, *kw_args(T0 + h(1000), T0 + h(1010))))
        add(g, "at end", "ends after the last sample", call(fn, *kw_args(T0 + h(470), T0 + h(600))))
        add(g, "zero length", "start == end", call(fn, *kw_args(s, s)))
        add(g, "reversed", "end before start", call(fn, *kw_args(e, s)))
        add(g, "one point", "window holds one sample", call(fn, *kw_args(T0 + h(10), T0 + h(10.5))))
        add(g, "two points", "window holds two samples", call(fn, *kw_args(T0 + h(10), T0 + h(11.5))))
        add(g, "unsorted index", "shuffled index (mask fallback)",
            call(fn, *kw_args(s, e, sr.sample(frac=1.0, random_state=3))))
        add(g, "decreasing index", "index in reverse order", call(fn, *kw_args(s, e, sr.iloc[::-1])))
        dup = sr.iloc[np.sort(np.r_[np.arange(len(sr)), np.arange(0, len(sr), 7)])]
        add(g, "duplicate times", "every 7th timestamp duplicated", call(fn, *kw_args(s, e, dup)))
        add(g, "duplicates at bound", "duplicated timestamp exactly at the start bound",
            call(fn, *kw_args(T0 + h(105), e, dup)))
        nat = sr.copy()
        nat.index = nat.index.where(np.arange(len(nat)) != 50, pd.NaT)
        add(g, "NaT in index", "one NaT timestamp (mask fallback)", call(fn, *kw_args(s, e, nat)))
        add(g, "tz-aware", "index and bounds in Asia/Dubai",
            call(fn, *kw_args(s.tz_localize("Asia/Dubai"), e.tz_localize("Asia/Dubai"), sr.tz_localize("Asia/Dubai"))))
        add(g, "tz mix zones", "UTC index, Asia/Dubai bounds",
            call(fn, *kw_args(s.tz_localize("Asia/Dubai"), e.tz_localize("Asia/Dubai"), sr.tz_localize("UTC"))))
        add(g, "tz-aware vs naive", "tz-aware index, naive bounds (raises)",
            call(fn, *kw_args(s, e, sr.tz_localize("UTC"))))
        add(g, "naive vs tz-aware", "naive index, tz-aware bounds (raises)",
            call(fn, *kw_args(s.tz_localize("UTC"), e.tz_localize("UTC"), sr)))
        us = sr.copy()
        us.index = us.index.as_unit("us")
        add(g, "microsecond index", "datetime64[us] index (mask fallback)", call(fn, *kw_args(s, e, us)))
        add(g, "second-unit bounds", "bounds with unit 's'", call(fn, *kw_args(s.as_unit("s"), e.as_unit("s"))))
        add(g, "string bounds", "bounds given as strings", call(fn, *kw_args(str(s), str(e))))
        add(g, "datetime64 bounds", "bounds given as numpy datetime64",
            call(fn, *kw_args(s.to_datetime64(), e.to_datetime64())))
        add(g, "python datetime bounds", "bounds given as datetime.datetime",
            call(fn, *kw_args(s.to_pydatetime(), e.to_pydatetime())))
        add(g, "NaT bound", "start is NaT", call(fn, *kw_args(pd.NaT, e)))
        add(g, "far bounds", "bounds near the Timestamp limits",
            call(fn, *kw_args(pd.Timestamp("1700-01-01"), pd.Timestamp("2250-01-01"))))
        add(g, "empty series", "no samples at all", call(fn, *kw_args(s, e, sr.iloc[:0])))
        add(g, "one-sample series", "series of one sample", call(fn, *kw_args(T0, e, sr.iloc[:1])))
        add(g, "integer index", "RangeIndex with integer bounds", call(fn, *kw_args(5, 40, sr.reset_index(drop=True))))
        add(g, "irregular index", "random sample times",
            call(fn, *kw_args(s, e, sr.iloc[np.sort(np.random.default_rng(4).choice(len(sr), len(sr) // 3, False))])))

    # --- values
    def with_values(base, values):
        out = base.copy()
        out[:] = values
        return out

    for fn, sr, extra in (("extract_pressure_features", pres, ()), ("extract_rate_features", rate, (30.0,)),
                          ("extract_stat_test_results", rate, (30.0,))):
        g = f"values {fn.replace('extract_', '')}"
        vals = sr.to_numpy()
        n = len(sr)
        variants = {
            "NaN inside": np.where(np.arange(n) % 9 == 0, np.nan, vals),
            "all NaN": np.full(n, np.nan),
            "inf inside": np.where(np.arange(n) % 13 == 0, np.inf, vals),
            "-inf and inf": np.where(np.arange(n) % 13 == 0, np.inf, np.where(np.arange(n) % 17 == 0, -np.inf, vals)),
            "constant": np.full(n, 500.0),
            "zeros": np.zeros(n),
            "ties": np.round(vals / 20) * 20,
            "huge values": vals * 1e300,
            "tiny values": vals * 1e-300,
            "negative": -vals,
            "step at start": np.where(sr.index >= s, vals + 400, vals),
        }
        for name, v in variants.items():
            add(g, name, name, call(fn, s, e, *extra, with_values(sr, v)))
        add(g, "float32", "float32 values", call(fn, s, e, *extra, sr.astype(np.float32)))
        add(g, "int64", "integer values", call(fn, s, e, *extra, sr.round().astype(np.int64)))
        add(g, "nullable Float64", "pandas nullable Float64 with <NA>",
            call(fn, s, e, *extra, sr.astype("Float64").mask(np.arange(n) % 11 == 0)))
        add(g, "object dtype", "object values", call(fn, s, e, *extra, sr.astype(object)))
        add(g, "DataFrame input", "single-column DataFrame instead of a Series", call(fn, s, e, *extra, sr.to_frame()))

    # --- durations and window sizes in extract_stat_test_results / extract_rate_features
    for fn in ("extract_rate_features", "extract_stat_test_results"):
        g = f"duration {fn.replace('extract_', '')}"
        for d in (0.0, 1.0, 2.5, 3.0, 4.0, 12.0, 13.0, 14.0, 52.0, 51.0, 200.0, 1e4, -5.0, float("nan"), float("inf")):
            add(g, f"{d} h", f"duration {d} h", call(fn, s, e, d, rate))
        add(g, "int duration", "duration as int", call(fn, s, e, 30, rate))
        add(g, "numpy duration", "duration as numpy float", call(fn, s, e, np.float64(30.0), rate))
    # Wilcoxon branches: exact (no ties, n <= 50), permutation (ties, n <= 13), asymptotic (n > 50 or ties > 13)
    g = "Wilcoxon paths"
    tie = rate.copy()
    tie[:] = np.round(tie.to_numpy() / 25) * 25
    add(g, "exact", "20 h windows, continuous rates", call("extract_stat_test_results", s, e, 20.0, rate))
    add(g, "permutation", "10 h windows, tied rates", call("extract_stat_test_results", s, e, 10.0, tie))
    add(g, "asymptotic ties", "40 h windows, tied rates", call("extract_stat_test_results", s, e, 40.0, tie))
    add(g, "asymptotic n>50", "80 h windows", call("extract_stat_test_results", s, e, 80.0, rate))
    flat = rate.copy()
    flat[:] = 700.0
    add(g, "all differences zero", "constant rate on both sides", call("extract_stat_test_results", s, e, 20.0, flat))
    step = rate.copy()
    step[:] = np.where(rate.index >= s, 900.0, 700.0)
    add(g, "clean step", "noise-free step at the start", call("extract_stat_test_results", s, e, 20.0, step))
    half = rate.copy()
    half[:] = np.where((rate.index >= s - h(3)) & (rate.index < s), 700.0, rate.to_numpy())
    add(g, "some zero differences", "constant before, noisy after", call("extract_stat_test_results", s, e, 6.0, half))
    # ties or zero differences with 3 to 13 pairs: scipy runs a sign-flip permutation test, which the repo
    # replaces by an exact count; every tie pattern below must give the same p-value class and SNR
    g = "Wilcoxon ties, 3-13 pairs"
    vals = rate.to_numpy()
    patterns = {
        "quantized 25": np.round(vals / 25) * 25,
        "quantized 1": np.round(vals),
        "two levels": np.where(np.arange(len(vals)) % 3 == 0, 701.0, 700.0),
        "step, flat sides": np.where(rate.index >= s, 750.0, 700.0),
        "flat before": np.where(rate.index < s, 700.0, np.round(vals / 10) * 10),
        "one change": np.where(rate.index == s + h(1), 705.0, 700.0),
        "negative tied": -np.round(vals / 50) * 50,
        "huge tied": np.round(vals / 25) * 25e12,
        "tiny tied": np.round(vals / 25) * 25e-12,
    }
    for pname, arr in patterns.items():
        r2 = rate.copy()
        r2[:] = arr
        for d in (3.0, 4.0, 6.0, 9.0, 13.0, 14.0, 26.0, 52.0):
            add(g, f"{pname}, {d:g} h", f"{pname} rates, {d:g} h windows", call("extract_stat_test_results", s, e, d, r2))

    # --- whole pipeline
    tr = table([(T0 + h(10 + 40 * k), T0 + h(10 + 40 * k + 8 + 3 * k)) for k in range(10)])
    g = "compute_scores"
    add(g, "ten transients", "ten transients, hourly rate, 5 min pressure", call("compute_scores", tr, rate, pres), 10)
    add(g, "merge=False", "scores only", call("compute_scores", tr, rate, pres, merge=False), 10)
    add(g, "compute_features", "features table", call("compute_features", tr, rate, pres), 10)
    add(g, "compute_features merge=False", "features only", call("compute_features", tr, rate, pres, merge=False), 10)
    add(g, "one transient", "a single transient (percentiles from one row)", call("compute_scores", tr.iloc[:1], rate, pres), 1)
    add(g, "no transients", "empty TI table (raises in public pta-learn)", call("compute_scores", tr.iloc[:0], rate, pres), 0)
    short = table([(T0 + h(5), T0 + h(5) + pd.Timedelta(minutes=4))] + [(T0 + h(60), T0 + h(80))])
    add(g, "first transient too short", "first transient has under 2 pressure points (other key name)",
        call("compute_scores", short, rate, pres), 2)
    outside = table([(T0 - h(100), T0 - h(50)), (T0 + h(2000), T0 + h(2010)), (T0 + h(60), T0 + h(80))])
    add(g, "transients outside data", "two transients outside the data", call("compute_scores", outside, rate, pres), 3)
    same = table([(T0 + h(60), T0 + h(80))] * 4)
    add(g, "identical transients", "the same transient four times (flat percentiles)", call("compute_scores", same, rate, pres), 4)
    tz = tr.copy()
    for c in ("start/timestamp", "end/timestamp"):
        tz[c] = tz[c].dt.tz_localize("Asia/Dubai")
    add(g, "tz-aware", "tz-aware inputs", call("compute_scores", tz, rate.tz_localize("Asia/Dubai"),
                                               pres.tz_localize("Asia/Dubai")), 10)
    stri = tr.copy()
    for c in ("start/timestamp", "end/timestamp"):
        stri[c] = stri[c].astype(str)
    add(g, "string timestamps", "TI timestamps as strings (as stored in state.json)",
        call("compute_scores", stri, rate, pres), 10)
    idx = tr.copy()
    idx.index = [f"t{k}" for k in range(len(idx))]
    add(g, "string row labels", "TI table with string index", call("compute_scores", idx, rate, pres), 10)
    nan_dur = tr.copy()
    nan_dur.loc[3, "duration/hr"] = np.nan
    add(g, "NaN duration", "one duration is NaN", call("compute_scores", nan_dur, rate, pres), 10)
    nat = tr.copy()
    nat.loc[2, "end/timestamp"] = pd.NaT
    add(g, "NaT end", "one end time is NaT", call("compute_scores", nat, rate, pres), 10)
    add(g, "unsorted series", "shuffled rate and pressure",
        call("compute_scores", tr, rate.sample(frac=1, random_state=1), pres.sample(frac=1, random_state=2)), 10)
    gaps = pres.copy()
    gaps.iloc[2000:2600] = np.nan
    add(g, "NaN bins", "a gap of NaN bins in the pressure", call("compute_scores", tr, rate, gaps), 10)
    big = table([(T0 + h(k * 1.5), T0 + h(k * 1.5 + 6)) for k in range(300)])
    add(g, "300 overlapping transients", "6 h transients every 1.5 h", call("compute_scores", big, rate, pres), 300)
    return cases


def run_named(ref, cand, log=print):
    rows = []
    cases = named_cases()
    log(f"  {len(cases)} named cases")
    for group, case, desc, n, make in cases:
        status, detail = compare_outcomes(_run(make(ref)), _run(make(cand)))
        rows.append({"group": group, "case": case, "description": desc, "n": n, "status": status, "detail": detail})
        if not status.startswith("identical"):
            log(f"    [FAIL] {group} / {case}: {detail}")
    log(f"    {sum(r['status'].startswith('identical') for r in rows)}/{len(rows)} identical")
    return rows


# ----------------------------------------------------------------------------------------
# Random inputs
# ----------------------------------------------------------------------------------------

def _random_series(rng, name):
    n = int(rng.choice([0, 1, 2, 3, 5, 10, 30, 100, 400, 2000]))
    freq = str(rng.choice(["1min", "5min", "1h", "90min"]))
    idx = pd.date_range(T0 + pd.Timedelta(seconds=int(rng.integers(0, 3600))), periods=n, freq=freq)
    if rng.random() < 0.2 and n:
        idx = pd.DatetimeIndex(np.sort(idx.to_numpy() + rng.integers(-1e11, 1e11, n).astype("timedelta64[ns]")))
    v = rng.normal(rng.choice([300.0, 1000.0, 0.0]), rng.choice([0.0, 0.01, 1.0, 50.0]), n)
    if rng.random() < 0.3:
        v = np.round(v / rng.choice([0.1, 1.0, 25.0])) * 0.1
    if rng.random() < 0.25 and n:
        v[rng.random(n) < rng.uniform(0.01, 0.6)] = np.nan
    if rng.random() < 0.05 and n:
        v[rng.integers(0, n)] = np.inf
    s = pd.Series(v, index=idx, name=name)
    r = rng.random()
    if r < 0.08 and n:
        s = s.iloc[rng.permutation(n)]
    elif r < 0.16 and n:
        s = s.iloc[np.sort(rng.integers(0, n, n + n // 5))]
    elif r < 0.20:
        s = s.astype(np.float32)
    return s


def _random_bounds(rng, s):
    if len(s) and rng.random() < 0.85:
        lo, hi = s.index.min(), s.index.max()
        span = max((hi - lo).total_seconds(), 3600.0)
        a = lo + pd.Timedelta(seconds=float(rng.uniform(-0.2, 1.1)) * span)
        if rng.random() < 0.2:
            a = s.index[int(rng.integers(0, len(s)))]
    else:
        a = T0 + pd.Timedelta(hours=float(rng.uniform(-100, 500)))
    d = float(rng.choice([rng.uniform(0, 3), rng.uniform(3, 60), rng.uniform(60, 400), -rng.uniform(0, 10), 0.0]))
    return a.floor("s") if rng.random() < 0.3 else a, d


def fuzz_cases(count, seed):
    rng = np.random.default_rng(seed)
    kinds = ["pressure", "rate", "stat test", "compute_scores"]
    for k in range(count):
        kind = kinds[k % len(kinds)]
        if kind == "compute_scores":
            r, p = _random_series(rng, "RATE"), _random_series(rng, "BHP")
            ref = r if len(r) else p
            rows = []
            for _ in range(int(rng.integers(1, 12))):
                a, d = _random_bounds(rng, ref)
                rows.append((a, a + pd.Timedelta(hours=d), d))
            tr = table(rows)
            yield (k, kind, f"{len(tr)} transients, {len(r)} rate / {len(p)} pressure points", len(tr),
                   call("compute_scores", tr, r, p, merge=bool(rng.random() < 0.7)))
            continue
        s = _random_series(rng, "x")
        a, d = _random_bounds(rng, s)
        e = a + pd.Timedelta(hours=d)
        desc = f"{len(s)} points, window {d:.2f} h"
        if kind == "pressure":
            yield k, kind, desc, len(s), call("extract_pressure_features", a, e, s, window=int(rng.choice([1, 3, 12, 50])))
        elif kind == "rate":
            yield k, kind, desc, len(s), call("extract_rate_features", a, e, d, s)
        else:
            yield k, kind, desc, len(s), call("extract_stat_test_results", a, e, d, s)


def run_fuzz(ref, cand, count, seed, log=print):
    summary = {"count": 0, "identical": 0, "both_raise": 0, "different": 0, "seed": seed, "by_kind": {}}
    failures = []
    for k, kind, desc, n, make in fuzz_cases(count, seed):
        status, detail = compare_outcomes(_run(make(ref)), _run(make(cand)))
        summary["count"] += 1
        bk = summary["by_kind"].setdefault(kind, {"count": 0, "identical": 0})
        bk["count"] += 1
        if status.startswith("identical"):
            summary["identical"] += 1
            bk["identical"] += 1
            summary["both_raise"] += status == "identical (both raise)"
        else:
            summary["different"] += 1
            failures.append({"group": f"random {kind}", "case": f"#{k}", "description": desc, "n": n,
                             "status": status, "detail": detail})
        if (k + 1) % 500 == 0:
            log(f"    random inputs: {k + 1}/{count}, {summary['different']} different so far")
    return summary, failures
