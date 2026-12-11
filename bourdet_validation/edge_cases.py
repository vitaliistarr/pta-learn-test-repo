"""
Edge cases for the Bourdet derivative: public pta-learn vs this repository.

Each case runs ``der`` (or the full ``cal_loglog_*`` call) with both implementations and requires the
exact same outcome: identical frames (values, NaN positions, dtypes, index) or the same exception type.
Warnings are recorded too. A seeded random fuzz run adds thousands of mixed inputs on top.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

COLUMNS = ["Superposition", "Delta_Pressure", "Delta_Time"]


def _frame(ts, dp, dt, dtype=None):
    df = pd.DataFrame({"Superposition": ts, "Delta_Pressure": dp, "Delta_Time": dt})
    return df.astype(dtype) if dtype else df


def _typical(n=60, seed=0):
    """Superposition/pressure/time like super_time_inj gives for a radial-flow drawdown."""
    rng = np.random.default_rng(seed)
    dt = np.cumsum(rng.uniform(0.05, 1.0, n)) * np.geomspace(1, 50, n)
    ts = np.log10(dt) + 0.5
    dp = 20 * np.log(dt) + 100 + rng.normal(0, 0.05, n)
    return ts, dp, dt


VECTORIZED_MIN_POINTS = 24      # same threshold as pta_learn.bourdet_derivative._VECTORIZED_MIN_POINTS


def der_path(df):
    """Which branch of pta_learn.bourdet_derivative.der an input takes (mirrors its conditions)."""
    if len(df) < VECTORIZED_MIN_POINTS:
        return "loop (short input)"
    if not all(c in df and df[c].dtype == np.float64 for c in COLUMNS):
        return "loop fallback"
    dt = df["Delta_Time"].to_numpy()
    return "vectorized" if np.all(dt[1:] >= dt[:-1]) else "loop fallback"


def der_cases():
    ts, dp, dt = _typical()
    n = len(dt)
    at = np.arange(n)
    cases = [
        ("empty input", "no rows at all", _frame([], [], []), 0.2),
        ("1 point", "fewer than 3 points", _frame(ts[:1], dp[:1], dt[:1]), 0.2),
        ("2 points", "fewer than 3 points", _frame(ts[:2], dp[:2], dt[:2]), 0.2),
        ("3 points", "smallest input that can give a row", _frame(ts[:3], dp[:3], dt[:3]), 0.01),
        ("no neighbours in window", "points too close for the L window: empty result",
         _frame([0.0, 1, 2], [0.0, 1, 2], [1.0, 1.01, 1.02]), 0.2),
        ("no neighbours, 30 points", "vectorized path with an empty result",
         _frame(np.arange(30.0), np.arange(30.0), 1 + np.arange(30) * 1e-4), 0.2),
        ("24 points", "smallest input on the vectorized path", _frame(ts[:24], dp[:24], dt[:24]), 0.2),
        ("23 points", "largest input on the short-input loop", _frame(ts[:23], dp[:23], dt[:23]), 0.2),
        ("typical drawdown", "smooth radial-flow data", _frame(ts, dp, dt), 0.2),
        ("typical build-up L=0.1", "shut-in smoothing factor", _frame(ts, dp, dt), 0.1),
        ("half-window fallback at the tail", "large L forces the exp(L/2) branch near the end",
         _frame(ts, dp, dt), 1.5),
        ("uniform sampling", "equal time steps", _frame(np.log10(np.arange(1, 200.0)), np.log(np.arange(1, 200.0)),
                                                      np.arange(1, 200.0)), 0.2),
        ("duplicate Delta_Time (ties)", "repeated timestamps", _frame(ts, dp, np.repeat(dt[::2], 2)), 0.2),
        ("zero Delta_Time at start", "first sample at the transient start", _frame(ts, dp, np.r_[0.0, dt[1:]]), 0.2),
        ("decreasing pressure", "build-up style |dp|", _frame(ts, -dp, dt), 0.2),
        ("constant pressure", "zero pressure change: derivative 0", _frame(ts, np.full(n, 5.0), dt), 0.2),
        ("decreasing superposition", "superposition running backwards", _frame(-ts, dp, dt), 0.2),
        ("repeated superposition -> ZeroDivisionError", "two neighbours with the same superposition time",
         _frame(np.r_[ts[:1], ts[:1], ts[2:]], dp, np.r_[1.0, 2, dt[2:] + 2]), 0.2),
        ("NaN in Delta_Pressure", "missing pressure", _frame(ts, np.where(at == 10, np.nan, dp), dt), 0.2),
        ("NaN in Superposition", "missing superposition time", _frame(np.where(at == 10, np.nan, ts), dp, dt), 0.2),
        ("inf in Superposition", "log10(0) style value", _frame(np.where(at == 10, np.inf, ts), dp, dt), 0.2),
        ("overflow", "denormal superposition gaps, huge pressures",
         _frame([0.0, 1e-320, 2e-320, 3e-320], [0.0, 1e300, 2e300, 3e300], [1.0, 2, 4, 8]), 0.2),
        ("unsorted Delta_Time", "times out of order (loop fallback)",
         _frame(ts, dp, np.random.default_rng(1).permutation(dt)), 0.2),
        ("NaN in Delta_Time", "missing time (loop fallback)", _frame(ts, dp, np.where(at == 10, np.nan, dt)), 0.2),
        ("negative Delta_Time", "times before the transient start", _frame(ts, dp, -dt[::-1]), 0.2),
        ("int64 columns", "integer inputs keep integer outputs (loop fallback)",
         _frame(np.arange(40), np.arange(40) * 3, np.arange(1, 41)), 0.2),
        ("float32 columns", "single precision inputs (loop fallback)", _frame(ts, dp, dt, "float32"), 0.2),
        ("nullable Float64 with NA", "pandas extension dtype (loop fallback)",
         _frame(pd.array(list(ts), dtype="Float64"), pd.array([None] + list(dp[1:]), dtype="Float64"),
                pd.array(list(dt), dtype="Float64")), 0.2),
        ("object strings", "non-numeric input raises",
         _frame(["1", "2", "3", "4"], ["1", "2", "3", "4"], ["1", "2", "4", "8"]), 0.2),
        ("non-default index", "index 100..159", _frame(ts, dp, dt).set_index(np.arange(100, 100 + n)), 0.2),
        ("extra columns", "unrelated columns are ignored", _frame(ts, dp, dt).assign(Other=1.0), 0.2),
        ("L = 0", "zero smoothing", _frame(ts, dp, dt), 0.0),
        ("L negative", "window below 1", _frame(ts, dp, dt), -0.5),
        ("L NaN", "invalid smoothing factor", _frame(ts, dp, dt), float("nan")),
        ("L huge", "window larger than the data", _frame(ts, dp, dt), 50.0),
        ("long transient", "200 000 points", _frame(*_typical(200_000, 3)), 0.1),
    ]
    return [{"case": c, "description": d, "df": df, "L": L} for c, d, df, L in cases]


def fuzz_cases(count, seed=0):
    """Random mixes of sizes, sampling, ties, NaN/inf, repeats, dtypes and L values."""
    rng = np.random.default_rng(seed)
    for k in range(count):
        n = int(rng.choice([0, 1, 2, 3, 8, 13, 23, 24, 25, 30, 40, 60, 80, 120, 250, 600]))
        steps = rng.choice([rng.uniform(0.001, 1, n), rng.exponential(1, n), np.ones(n)])
        dt = np.cumsum(steps) * (rng.uniform(0.5, 2) if n else 1)
        if n and rng.random() < 0.3:                       # ties
            dt = np.round(dt, int(rng.integers(0, 2)))
        if n and rng.random() < 0.1:                       # zero first time
            dt[0] = 0.0
        ts = np.log10(np.maximum(dt, 1e-12)) + rng.normal(0, 0.01 if rng.random() < 0.3 else 0, n)
        if n > 3 and rng.random() < 0.1:                   # repeated superposition
            j = int(rng.integers(1, n))
            ts[j] = ts[j - 1]
        dp = rng.choice([1, -1]) * (10 * np.log1p(dt) + rng.normal(0, rng.choice([0, 0.01, 1]), n))
        for arr in (dt, ts, dp):                           # occasional NaN / inf
            if n and rng.random() < 0.05:
                arr[int(rng.integers(0, n))] = rng.choice([np.nan, np.inf, -np.inf])
        if n > 2 and rng.random() < 0.08:                  # unsorted times
            i, j = rng.choice(n, 2, replace=False)
            dt[i], dt[j] = dt[j], dt[i]
        df = _frame(ts, dp, dt)
        r = rng.random()
        if r < 0.05:
            df = df.astype("float32")
        elif r < 0.08 and n:
            df = _frame(np.round(ts * 100).astype(np.int64) if np.isfinite(ts).all() else ts,
                        np.round(dp).astype(np.int64) if np.isfinite(dp).all() else dp,
                        np.round(dt * 10).astype(np.int64) if np.isfinite(dt).all() else dt)
        L = float(rng.choice([0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 0.0, -0.2, rng.uniform(0.01, 1.5)]))
        yield {"case": f"fuzz #{k}", "description": f"n={n}", "df": df, "L": L}


def _run(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result, error = fn(), None
        except Exception as exc:  # noqa: BLE001 - the exception is the result being compared
            result, error = None, exc
    return result, error, sorted({w.category.__name__ for w in caught})


def compare_outcomes(ref_out, cand_out):
    (a, ea, wa), (b, eb, wb) = ref_out, cand_out
    if ea is not None or eb is not None:
        if ea is not None and eb is not None and type(ea) is type(eb):
            return "identical", f"both raise {type(ea).__name__}"
        return "DIFFERENT", (f"public: {type(ea).__name__ if ea else f'{len(a)} rows'}; "
                             f"repo: {type(eb).__name__ if eb else f'{len(b)} rows'}")
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    except AssertionError as exc:
        return "DIFFERENT", " ".join(str(exc).split())[:200]
    note = f"{len(a)} rows, bit-identical"
    if wa != wb:
        return "identical (warnings differ)", note + f"; warnings public {wa or '-'} vs repo {wb or '-'}"
    return "identical", note


def run_der_cases(ref, cand, cases):
    rows = []
    for c in cases:
        df, L = c["df"], c["L"]
        out_ref = _run(lambda: ref.der(df.copy(), L))
        out_cand = _run(lambda: cand.der(df.copy(), L))
        status, detail = compare_outcomes(out_ref, out_cand)
        rows.append({"case": c["case"], "description": c["description"], "L": L, "n": len(df),
                     "path": der_path(df),
                     "status": status, "detail": detail, "warnings_public": ", ".join(out_ref[2]),
                     "warnings_repo": ", ".join(out_cand[2])})
    return rows


def pipeline_cases():
    """Full cal_loglog_* calls on small hand-made series (transient selection + superposition + der)."""
    def series(times, pressures):
        times = np.asarray(times, float)
        ts = pd.Timestamp("2024-01-01") + pd.to_timedelta(times * 3600, unit="s")
        return pd.DataFrame({"Timestamp": ts, "Pressure": np.asarray(pressures, float), "Time": times})

    def tables(start, end, rates, bp_times, status):
        sel = pd.DataFrame([{"start/hr": start, "end/hr": end, "duration/hr": end - start, "status": status,
                             "start/timestamp": "", "end/timestamp": ""}])
        bps = pd.DataFrame({"Time": bp_times})
        wr = pd.DataFrame({"Weighted Averaged Rate": rates})
        return sel, bps, wr

    t_inj = np.r_[0, np.geomspace(0.01, 100, 120)]
    p_inj = 300 + 10 * np.log1p(t_inj * 100)
    t2 = np.r_[t_inj, 100 + np.geomspace(0.01, 200, 150)]
    p2 = np.r_[p_inj, p_inj[-1] - 10 * np.log1p(np.geomspace(0.01, 200, 150) * 100)]
    rate = pd.DataFrame({"Timestamp": pd.to_datetime(["2024-01-01"]), "Rate": [-1000.0], "Time": [0.0]})
    dup = np.sort(np.r_[t_inj, t_inj[10:20]])
    out = [
        ("pipeline: injection", "cal_loglog_inj on a clean drawdown", "flowing",
         series(t_inj, p_inj), tables(0, 100, [-1000], [0], "flowing")),
        ("pipeline: shut-in after injection", "cal_loglog_shut with one prior rate", "shutin",
         series(t2, p2), tables(100, 300, [-1000, 0], [0, 100], "shutin")),
        ("pipeline: 3-sample transient", "shortest selectable transient", "flowing",
         series(t_inj[:3], p_inj[:3]), tables(0, t_inj[2], [-1000], [0], "flowing")),
        ("pipeline: duplicate timestamps", "repeated samples inside the transient", "flowing",
         series(dup, 300 + 10 * np.log1p(dup * 100)), tables(0, 100, [-1000], [0], "flowing")),
        ("pipeline: unsorted samples", "pressure series not in time order", "flowing",
         series(t_inj[np.random.default_rng(2).permutation(len(t_inj))], p_inj),
         tables(0, 100, [-1000], [0], "flowing")),
    ]
    cases = []
    for name, desc, status, df_bhp, (sel, bps, wr) in out:
        cases.append({"case": name, "description": desc, "status_": status,
                      "args": (df_bhp, rate, sel, bps, wr, 0, 0.1 if status == "shutin" else 0.2)})
    return cases


def run_pipeline_cases(ref, cand):
    rows = []
    for c in pipeline_cases():
        out_ref = _run(lambda: ref.cal_loglog(c["status_"], *c["args"])[0])
        out_cand = _run(lambda: cand.cal_loglog(c["status_"], *c["args"])[0])
        status, detail = compare_outcomes(out_ref, out_cand)
        rows.append({"case": c["case"], "description": c["description"], "L": c["args"][-1],
                     "n": len(c["args"][0]), "path": "pipeline", "status": status, "detail": detail,
                     "warnings_public": ", ".join(out_ref[2]), "warnings_repo": ", ".join(out_cand[2])})
    return rows


def run_all(ref, cand, fuzz=3000, seed=0):
    """Named cases + pipeline cases (one row each) and a fuzz summary (rows for any difference)."""
    named = run_der_cases(ref, cand, der_cases()) + run_pipeline_cases(ref, cand)
    fuzz_rows = run_der_cases(ref, cand, fuzz_cases(fuzz, seed)) if fuzz else []
    fz = pd.DataFrame(fuzz_rows)
    summary = {"count": len(fuzz_rows), "seed": seed}
    if len(fz):
        summary.update({
            "identical": int(fz["status"].str.startswith("identical").sum()),
            "different": int((fz["status"] == "DIFFERENT").sum()),
            "both_raise": int(fz["detail"].str.startswith("both raise").sum()),
            "vectorized_path": int((fz["path"] == "vectorized").sum()),
            "loop_short": int((fz["path"] == "loop (short input)").sum()),
            "loop_fallback": int((fz["path"] == "loop fallback").sum()),
            "warnings_differ": int((fz["status"] == "identical (warnings differ)").sum()),
        })
    failures = [r for r in fuzz_rows if r["status"] == "DIFFERENT"]
    return named, summary, failures
