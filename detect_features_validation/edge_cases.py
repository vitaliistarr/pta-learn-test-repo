"""
Edge cases for the detect_features speed-up: public pta-learn vs this repository.

The speed-up replaces three pieces of PTAClassifier (feature_extraction.py) with compiled kernels in utils.py:

* ``detect_boundary``: one TheilSenRegressor fit per rolling window  ->  ``theil_sen_rolling_slopes``;
* ``distance_calculation_logic``: per-window distances  ->  ``distance_calculation_kernel``;
* ``regime_detection``: per-window accumulation  ->  ``accumulate_windows_kernel``;

and adds ``n_jobs`` to ``PatternRecognition.detect_features``.

Each case calls the same method on both implementations with the same input and requires the same outcome:
identical arrays and frames (values, NaN positions, dtypes, index, columns), identical parameters and
smoothing window, or the same exception type. A seeded random run adds hundreds of mixed inputs on top.
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd

from synthetic import slope_transient


# ----------------------------------------------------------------------------------------
# Outcome capture and comparison
# ----------------------------------------------------------------------------------------

def _run(fn):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        try:
            return fn(), None
        except Exception as exc:  # noqa: BLE001 - recorded and compared
            return None, exc


def same_value(a, b):
    """(equal, detail) for frames, arrays, dicts, lists and scalars; exact, NaN-aware, dtype-aware."""
    if isinstance(a, pd.DataFrame) or isinstance(b, pd.DataFrame):
        if not (isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame)):
            return False, "type differs"
        if list(a.columns) != list(b.columns) or a.shape != b.shape:
            return False, f"shape/columns differ {a.shape} vs {b.shape}"
        if list(a.dtypes.astype(str)) != list(b.dtypes.astype(str)):
            return False, "dtypes differ"
        if not a.index.equals(b.index):
            return False, "index differs"
        if a.equals(b):
            return True, ""
        num = a.select_dtypes("number")
        diff = (num - b[num.columns]).abs().to_numpy(float)
        return False, f"values differ (max abs diff {np.nanmax(diff) if diff.size else float('nan'):.3g})"
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False, f"shape differs {a.shape} vs {b.shape}"
        if a.dtype != b.dtype:
            return False, f"dtype differs {a.dtype} vs {b.dtype}"
        eq = np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
        if eq:
            return True, ""
        d = np.abs(a.astype(float) - b.astype(float))
        return False, f"values differ in {int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)) if a.dtype.kind in 'fc' else (a == b))))} element(s), max abs diff {np.nanmax(d):.3g}"
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False, "keys differ"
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
# The calls compared (each returns a dict of everything the method produced)
# ----------------------------------------------------------------------------------------

def call_detect_boundary(impl, t, p, window, slope_threshold=0.7, dsw=25):
    def fn():
        c = impl.fe.PTAClassifier(bdw=max(int(window), 1) if window else 10, slope_threshold=slope_threshold, dsw=dsw)
        c.time_log_scale = np.array(t, dtype=float)
        c.pressure_derivative_log_scale = np.array(p, dtype=float)
        c.inliers = np.ones(len(t))
        c.detect_boundary(window=window)
        return {"inliers": c.inliers, "dsw": c.dsw}
    return fn


def call_regime_detection(impl, t, p, inliers, params, add_wbs_boundary=True, smooth=False):
    def fn():
        c = impl.fe.PTAClassifier(**params)
        c.time_log_scale = np.array(t, dtype=float)
        c.pressure_derivative_log_scale = np.array(p, dtype=float)
        c.inliers = np.array(inliers, dtype=float)
        regime, avg = c.regime_detection(add_wbs_boundary=add_wbs_boundary, smooth=smooth)
        return {"regime": regime, "avg_dist": avg, "dsw": c.dsw, "number": getattr(c, "number", None)}
    return fn


def call_fit_predict(impl, values, params):
    def fn():
        c = impl.fe.PTAClassifier(**params)
        out, dist = c.fit_predict(np.array(values, dtype=float) if not isinstance(values, np.ndarray) else values)
        return {"output_data": out, "distance_data": dist, "params": c.get_params(), "inliers": c.inliers,
                "dsw": c.dsw}
    return fn


def call_predict_optimize(impl, values, kwargs):
    def fn():
        c = impl.fe.PTAClassifier()
        c.fit(values)
        out, dist, _ = c.predict_optimize(**kwargs)
        return {"output_data": out, "distance_data": dist, "params": c.get_params(), "dsw": c.dsw}
    return fn


def call_detect_features(impl, frames, n_jobs=1, **kwargs):
    def fn():
        import matplotlib.pyplot as plt
        pr = impl.pr.PatternRecognition()
        pr.fit([f.copy() for f in frames])
        try:
            if n_jobs == 1:
                pr.detect_features(**kwargs)
            else:
                pr.detect_features(n_jobs=n_jobs, **kwargs)
        finally:
            plt.close("all")
        return {"output": pr.output, "distance": pr.distance, "params": pr.params}
    return fn


# ----------------------------------------------------------------------------------------
# Named cases
# ----------------------------------------------------------------------------------------

def _curve(n, seed=0, slope=0.0):
    """Smoothed log-log derivative-like curve: unit slope, hump, flat, then a slope."""
    rng = np.random.default_rng(seed)
    t = np.linspace(-4.5, 3.0, n)
    p = np.where(t < -2, t + 2.5, 0.5 - 0.4 * np.tanh(t + 1.5)) + slope * np.clip(t - 1.0, 0, None)
    return t, p + rng.normal(0, 0.01, n)


def named_cases(ref_impl, data_frames):
    """[(group, case, description, n, callable(impl) -> fn)]"""
    cases = []
    T, P = _curve(500)

    # detect_boundary (Theil-Sen kernel), arbitrary lengths and windows
    for n in (0, 1, 2, 5, 9, 10, 11, 12, 20, 21, 29, 30, 31, 60, 99, 100, 101, 500):
        t, p = _curve(n, seed=n) if n else (np.array([]), np.array([]))
        cases.append(("detect_boundary", f"{n} points, window 10", "lengths around the window, dsw and savgol limits",
                      n, lambda impl, t=t, p=p: call_detect_boundary(impl, t, p, 10)))
    for w in (1, 2, 3, 5, 25, 50, 499, 500, 600):
        cases.append(("detect_boundary", f"500 points, window {w}", "window from 1 to longer than the series", 500,
                      lambda impl, w=w: call_detect_boundary(impl, T, P, w)))
    ramp_t = np.linspace(-4, 3, 300)
    cases += [
        ("detect_boundary", "steep late rise", "boundary at the end must be flagged", 300,
         lambda impl: call_detect_boundary(impl, ramp_t, np.where(ramp_t > 2, 3 * (ramp_t - 2), 0.0), 10)),
        ("detect_boundary", "steep late fall", "falling boundary (negative slope, absolute value)", 300,
         lambda impl: call_detect_boundary(impl, ramp_t, np.where(ramp_t > 2, -3 * (ramp_t - 2), 0.0), 10)),
        ("detect_boundary", "whole series steep", "every window above the threshold", 300,
         lambda impl: call_detect_boundary(impl, ramp_t, 2 * ramp_t, 10)),
        ("detect_boundary", "constant derivative", "all slopes zero", 300,
         lambda impl: call_detect_boundary(impl, ramp_t, np.full(300, 1.3), 10)),
        ("detect_boundary", "exact straight line", "Theil-Sen ties: every pairwise slope equal", 300,
         lambda impl: call_detect_boundary(impl, ramp_t, 0.7 * ramp_t + 1, 10, slope_threshold=0.7)),
        ("detect_boundary", "slope exactly at threshold", "mean slope == slope_threshold", 300,
         lambda impl: call_detect_boundary(impl, ramp_t, 0.5 * ramp_t, 10, slope_threshold=0.5)),
        ("detect_boundary", "duplicate times", "pairs with equal x (sklearn's min-norm fallback)", 40,
         lambda impl: call_detect_boundary(impl, np.repeat(np.linspace(0, 1, 20), 2), np.linspace(0, 3, 40), 6)),
        ("detect_boundary", "all times equal", "every pair has equal x", 40,
         lambda impl: call_detect_boundary(impl, np.zeros(40), np.linspace(0, 1, 40), 10)),
        ("detect_boundary", "unsorted times", "time not ascending", 200,
         lambda impl: call_detect_boundary(impl, np.random.default_rng(3).permutation(ramp_t[:200]), P[:200], 10)),
        ("detect_boundary", "NaN in derivative", "a NaN reaches the regression", 200,
         lambda impl: call_detect_boundary(impl, ramp_t[:200], np.where(np.arange(200) == 150, np.nan, P[:200]), 10)),
        ("detect_boundary", "inf in derivative", "an inf reaches the regression", 200,
         lambda impl: call_detect_boundary(impl, ramp_t[:200], np.where(np.arange(200) == 190, np.inf, P[:200]), 10)),
        ("detect_boundary", "huge values", "1e150 scale (overflow in squared distances)", 200,
         lambda impl: call_detect_boundary(impl, ramp_t[:200] * 1e150, P[:200] * 1e150, 10)),
        ("detect_boundary", "mean slope near threshold", "noisy line whose window means sit within 1e-4 of the threshold", 300,
         lambda impl: call_detect_boundary(impl, ramp_t, 0.7 * ramp_t + np.random.default_rng(8).normal(0, 1e-5, 300), 10)),
        ("detect_boundary", "float32 input", "float32 arrays (scikit-learn keeps float32)", 300,
         lambda impl: call_detect_boundary(impl, ramp_t.astype(np.float32), P[:300].astype(np.float32), 10)),
        ("detect_boundary", "NaN in the last point", "the last point is never fitted", 200,
         lambda impl: call_detect_boundary(impl, ramp_t[:200], np.where(np.arange(200) == 199, np.nan, P[:200]), 10)),
        ("detect_boundary", "window 0", "zero-length windows", 100,
         lambda impl: call_detect_boundary(impl, ramp_t[:100], P[:100], 0)),
        ("detect_boundary", "dsw 5 on long series", "smaller smoothing window set by the caller", 500,
         lambda impl: call_detect_boundary(impl, T, P, 10, dsw=5)),
        ("detect_boundary", "threshold 0", "every non-flat window is a boundary", 500,
         lambda impl: call_detect_boundary(impl, T, P, 10, slope_threshold=0.0)),
    ]

    # regime_detection (distance and accumulation kernels)
    base = dict(window_length=0.5, window_step=0.02, filter_value=0.0)
    ones = np.ones(500)
    tail = ones.copy()
    tail[-40:] = 2
    for label, params in [
        ("defaults", base),
        ("short window 0.05", {**base, "window_length": 0.05}),
        ("window covers transient", {**base, "window_length": 20.0}),
        ("window_step 0.005", {**base, "window_step": 0.005}),
        ("window_step not dividing", {**base, "window_length": 0.37, "window_step": 0.03}),
        ("window_step > window_length", {**base, "window_length": 0.1, "window_step": 0.3}),
        ("filter -3", {**base, "filter_value": -3.0}),
        ("filter 2.5 (few points left)", {**base, "filter_value": 2.5}),
        ("filter 2.99 (1-2 points left)", {**base, "filter_value": 2.99}),
        ("filter past the end", {**base, "filter_value": 5.0}),
        ("fragment window 0.1", {**base, "fragment_window": 0.1}),
        ("dsw 5", {**base, "dsw": 5}),
    ]:
        cases.append(("regime_detection", label, "distance + accumulation kernels", 500,
                      lambda impl, params=params: call_regime_detection(impl, T, P, ones, params)))
    cases += [
        ("regime_detection", "boundary tail", "40 points flagged as boundary are left out", 500,
         lambda impl: call_regime_detection(impl, T, P, tail, base)),
        ("regime_detection", "smooth=True", "regime smoothing after detection", 500,
         lambda impl: call_regime_detection(impl, T, P, ones, base, smooth=True)),
        ("regime_detection", "no WBS/boundary", "add_wbs_boundary=False", 500,
         lambda impl: call_regime_detection(impl, T, P, ones, base, add_wbs_boundary=False)),
        ("regime_detection", "uneven log spacing", "clustered times (gaps between windows)", 300,
         lambda impl: call_regime_detection(impl, np.sort(np.r_[np.linspace(-4, -3, 150), np.linspace(1, 3, 150)]),
                                            _curve(300, 5)[1], np.ones(300), base)),
        ("regime_detection", "NaN in derivative", "NaN inside one window", 500,
         lambda impl: call_regime_detection(impl, T, np.where(np.arange(500) == 400, np.nan, P), ones, base)),
        ("regime_detection", "inf in derivative", "inf inside one window", 500,
         lambda impl: call_regime_detection(impl, T, np.where(np.arange(500) == 420, np.inf, P), ones, base)),
        ("regime_detection", "float32 input", "float32 time and derivative", 500,
         lambda impl: call_regime_detection(impl, T.astype(np.float32), P.astype(np.float32), ones, base)),
        ("regime_detection", "2 points", "smallest input that runs the kernels", 2,
         lambda impl: call_regime_detection(impl, np.array([0.1, 0.2]), np.array([1.0, 1.1]), np.ones(2), base)),
        ("regime_detection", "1 point", "early return", 1,
         lambda impl: call_regime_detection(impl, np.array([0.1]), np.array([1.0]), np.ones(1), base)),
        ("regime_detection", "0 points", "early return", 0,
         lambda impl: call_regime_detection(impl, np.array([]), np.array([]), np.ones(0), base)),
    ]

    # fit_predict on raw transients
    ref_vals = data_frames[0].to_numpy(float) if data_frames else slope_transient(np.random.default_rng(0), 0, 0.5, 0.8, 2.0).to_numpy(float)
    rng = np.random.default_rng(11)
    tr = slope_transient(rng, 0.25, -0.5, 0.6, 1.9).to_numpy(float)
    neg = tr.copy()
    neg[60:65, 2] = -neg[60:65, 2]
    zero = tr.copy()
    zero[30:33, 2] = 0.0
    nan = tr.copy()
    nan[70, 2] = np.nan
    dup = np.repeat(tr[::2], 2, axis=0)
    cases += [
        ("fit_predict", "reference transient", "data/Stable_Pattern_loglog_transient1.csv, defaults", len(ref_vals),
         lambda impl: call_fit_predict(impl, ref_vals, {})),
        ("fit_predict", "reference, long window", "window_length 1.0, filter -0.5", len(ref_vals),
         lambda impl: call_fit_predict(impl, ref_vals, {"window_length": 1.0, "filter_value": -0.5})),
        ("fit_predict", "reference, bdw 3", "boundary window 3", len(ref_vals),
         lambda impl: call_fit_predict(impl, ref_vals, {"bdw": 3})),
        ("fit_predict", "reference, bdw 50", "boundary window 50", len(ref_vals),
         lambda impl: call_fit_predict(impl, ref_vals, {"bdw": 50})),
        ("fit_predict", "2 raw points", "fit() resamples to 500 points anyway", 2,
         lambda impl: call_fit_predict(impl, tr[[10, 100]], {})),
        ("fit_predict", "negative derivative", "log10 of negative values (NaN -> 0)", len(tr),
         lambda impl: call_fit_predict(impl, neg, {})),
        ("fit_predict", "zero derivative", "log10(0) = -inf -> 0", len(tr),
         lambda impl: call_fit_predict(impl, zero, {})),
        ("fit_predict", "NaN derivative", "NaN in the raw data", len(tr),
         lambda impl: call_fit_predict(impl, nan, {})),
        ("fit_predict", "duplicate times", "each sample twice", len(dup),
         lambda impl: call_fit_predict(impl, dup, {})),
        ("fit_predict", "int values", "integer array input", len(tr),
         lambda impl: call_fit_predict(impl, np.maximum(np.round(tr * 1e4), 1).astype(np.int64), {})),
        ("fit_predict", "float32 values", "float32 array input", len(tr),
         lambda impl: call_fit_predict(impl, tr.astype(np.float32), {})),
        ("fit_predict", "5000 raw points", "dense raw transient", 5000,
         lambda impl: call_fit_predict(impl, slope_transient(np.random.default_rng(4), -0.25, 1.0, 0.7, 2.1,
                                                              n_points=5000).to_numpy(float), {})),
    ]

    # predict_optimize (Bayesian search on top of the kernels)
    late = tr[tr[:, 0] <= 10.0]
    cases += [
        ("predict_optimize", "reference transient", "defaults, adjust_filter=True", len(ref_vals),
         lambda impl: call_predict_optimize(impl, ref_vals, {})),
        ("predict_optimize", "deep_search", "deep_search=True, adjust_filter=False", len(tr),
         lambda impl: call_predict_optimize(impl, tr, {"deep_search": True, "adjust_filter": False})),
        ("predict_optimize", "late window (dsw 5)", "transient cut at 10 hr", len(late),
         lambda impl: call_predict_optimize(impl, late, {})),
    ]

    # detect_features with n_jobs: the parallel path against public pta-learn's sequential loop
    g = [slope_transient(np.random.default_rng(20 + k), 0.176, -0.5, 0.7, 2.0) for k in range(4)]
    cut = [f[f["Time"] <= 5.0].reset_index(drop=True) for f in g]
    for label, frames, n_jobs in [
        ("1 transient, n_jobs=-1", g[:1], -1),
        ("2 transients, n_jobs=2", g[:2], 2),
        ("dsw drops on 1st transient", [cut[0], g[1], g[2]], 2),
        ("dsw drops on 2nd transient", [g[0], cut[1], g[2], g[3]], -1),
        ("dsw drops on last transient", [g[0], g[1], cut[2]], 3),
        ("all transients cut", cut[:3], -1),
    ]:
        cases.append(("detect_features", label, "repo with n_jobs vs public sequential", sum(map(len, frames)),
                      lambda impl, frames=frames, n_jobs=n_jobs:
                      call_detect_features(impl, frames, n_jobs=1 if impl is ref_impl else n_jobs)))
    return cases


def run_named(ref, cand, data_frames, log=print):
    rows = []
    for group, case, desc, n, make in named_cases(ref, data_frames):
        status, detail = compare_outcomes(_run(make(ref)), _run(make(cand)))
        rows.append({"group": group, "case": case, "description": desc, "n": n, "status": status, "detail": detail})
        flag = "ok " if status.startswith("identical") else "FAIL"
        log(f"    [{flag}] {group:<17} {case:<34} {detail[:70]}")
    return rows


# ----------------------------------------------------------------------------------------
# Random inputs
# ----------------------------------------------------------------------------------------

def fuzz_cases(count, seed):
    rng = np.random.default_rng(seed)
    for k in range(count):
        kind = rng.choice(["detect_boundary", "regime_detection", "fit_predict"], p=[0.45, 0.4, 0.15])
        if kind == "detect_boundary":
            n = int(rng.integers(0, 220))
            t = np.sort(rng.uniform(-5, 3, n)) if rng.random() < 0.8 else rng.uniform(-5, 3, n)
            if rng.random() < 0.2 and n:
                t = np.round(t, 1)                                   # duplicate times
            p = np.cumsum(rng.normal(0, rng.choice([0.01, 0.05, 0.3]), n)) + rng.uniform(-1, 1) * t
            if rng.random() < 0.05 and n:
                p[rng.integers(0, n)] = np.nan
            window = int(rng.choice([1, 2, 3, 5, 10, 10, 10, 15, 30]))
            thr = float(rng.choice([0.0, 0.3, 0.7, 0.7, 1.5]))
            desc = f"n={n} window={window} threshold={thr}"
            yield k, kind, desc, n, (lambda impl, t=t, p=p, w=window, thr=thr: call_detect_boundary(impl, t, p, w, thr))
        elif kind == "regime_detection":
            n = int(rng.integers(0, 600))
            t = np.sort(rng.uniform(-5, 3, n))
            p = np.cumsum(rng.normal(0, 0.03, n)) + 0.3 * np.sin(t)
            inl = np.ones(n)
            if n and rng.random() < 0.3:
                inl[-int(rng.integers(1, max(2, n // 5))):] = 2
            params = {"window_length": float(rng.uniform(0.05, 3.0)), "window_step": float(rng.uniform(0.005, 0.5)),
                      "filter_value": float(rng.uniform(-4, 3)), "fragment_window": float(rng.uniform(0.1, 1.0)),
                      "dsw": int(rng.choice([5, 25]))}
            wbs, smooth = bool(rng.random() < 0.8), bool(rng.random() < 0.3)
            desc = (f"n={n} L={params['window_length']:.3g} step={params['window_step']:.3g} "
                    f"filter={params['filter_value']:.3g} wbs={wbs} smooth={smooth}")
            yield k, kind, desc, n, (lambda impl, t=t, p=p, i=inl, pr=params, w=wbs, s=smooth:
                                     call_regime_detection(impl, t, p, i, pr, add_wbs_boundary=w, smooth=s))
        else:
            n = int(rng.integers(2, 400))
            f = slope_transient(rng, float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-1, 1)),
                                float(rng.uniform(0.2, 1.2)), float(rng.uniform(1.4, 2.6)), n_points=n,
                                noise=float(rng.uniform(0, 0.08)), t_end=float(rng.uniform(0.0, 4.0)))
            params = {"window_length": float(rng.uniform(0.1, 1.5)), "filter_value": float(rng.uniform(-1, 1.5)),
                      "bdw": int(rng.choice([3, 5, 10, 20])), "slope_threshold": float(rng.uniform(0.3, 1.2))}
            desc = f"n={n} " + " ".join(f"{a}={b:.3g}" for a, b in params.items())
            vals = f.to_numpy(float)
            yield k, kind, desc, n, (lambda impl, v=vals, pr=params: call_fit_predict(impl, v, pr))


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
        if (k + 1) % 100 == 0:
            log(f"    random inputs: {k + 1}/{count}, {summary['different']} different so far")
    return summary, failures


# ----------------------------------------------------------------------------------------
# Theil-Sen kernel against scikit-learn (accuracy of the compiled estimator itself)
# ----------------------------------------------------------------------------------------

def theil_sen_accuracy(cand, count, seed, threshold=0.7, window=10):
    """Max |slope difference| between utils.theil_sen_rolling_slopes and TheilSenRegressor, and how many
    window means it moves across the boundary threshold. Informational: the pass/fail check is the
    end-to-end comparison of detect_boundary above."""
    from sklearn.linear_model import TheilSenRegressor
    rng = np.random.default_rng(seed)
    max_diff, flips, windows = 0.0, 0, 0
    for _ in range(count):
        n = int(rng.integers(window + 2, 160))
        t = np.sort(rng.uniform(-5, 3, n))
        p = np.cumsum(rng.normal(0, rng.choice([0.01, 0.1, 0.5]), n)) + rng.uniform(-2, 2) * t
        fast = cand.utils.theil_sen_rolling_slopes(t, p, window)
        slow = np.array([abs(TheilSenRegressor().fit(t[o:o + window].reshape(-1, 1), p[o:o + window]).coef_[0])
                         for o in range(n - window)])
        max_diff = max(max_diff, float(np.max(np.abs(fast - slow))))
        mf = np.array([fast[i:i + window].mean() for i in range(len(fast) - window)])
        ms = np.array([slow[i:i + window].mean() for i in range(len(slow) - window)])
        flips += int(np.sum((mf > threshold) != (ms > threshold)))
        windows += len(fast)
    return {"inputs": count, "windows": windows, "max_abs_slope_diff": max_diff, "threshold_flips": flips}
