"""
Edge cases for the faster hyper-parameter search: public pta-learn vs this repository.

The change adds ``fast_search`` to PTAClassifier.bayesian_optimization / predict_optimize and
PatternRecognition.detect_features, backed by pta_learn/hyperparam_search.py:

* ``initial_points``: the random points gp_minimize evaluates first, reproduced without fitting a model;
* ``fast_minimize``: gp_minimize's steps when those points give different values (without its last, unused
  model fit); on a flat start,
  space-filling points instead of Gaussian-process steps (and back to gp_minimize if one of them finds a
  different value).

Named cases check, each against a stated requirement:

1. ``initial_points`` equals gp_minimize's first points for many bounds and sizes;
2. ``fast_minimize`` equals gp_minimize exactly whenever the start is not flat, returns the first point on a
   flat surface, keeps to the call budget, and raises the same errors;
3. PTAClassifier.predict_optimize and detect_features with default settings stay identical to public on odd
   transients (2 points, very short, cut early, negative and zero derivative, duplicates, deep search);
4. the same inputs with ``fast_search=True`` never raise an error public does not raise.

Random cases add objective surfaces shaped like pta-learn's (a flat fragmentation penalty with holes of random
size and position) and smooth ones, on random bounds.
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
from skopt import gp_minimize
from skopt.space import Real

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
        if np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
            return True, ""
        d = np.abs(a.astype(float) - b.astype(float))
        return False, f"values differ, max abs diff {np.nanmax(d):.3g}"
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


def _result_fields(res):
    return {"x": list(res.x), "fun": float(res.fun), "x_iters": [list(x) for x in res.x_iters],
            "func_vals": np.asarray(res.func_vals, dtype=float)}


GP = dict(random_state=0, acq_func="EI")


def _dims(b):
    return [Real(b[0], b[1], name="window_length"), Real(b[2], b[3], name="filter_value")]


# ----------------------------------------------------------------------------------------
# Objective surfaces (cheap stand-ins for PTAClassifier.objective)
# ----------------------------------------------------------------------------------------

def smooth_surface(b, seed):
    rng = np.random.default_rng(seed)
    c = [rng.uniform(b[0], b[1]), rng.uniform(b[2], b[3])]
    s = [max(b[1] - b[0], 1e-9), max(b[3] - b[2], 1e-9)]

    def f(x):
        return float(0.02 + ((x[0] - c[0]) / s[0]) ** 2 + 0.5 * ((x[1] - c[1]) / s[1]) ** 2)
    return f


def penalty_surface(b, seed, hole, penalty=0.1):
    """Flat ``penalty`` except inside an ellipse covering about ``hole`` of the box (0 = no hole)."""
    rng = np.random.default_rng(seed)
    c = [rng.uniform(b[0], b[1]), rng.uniform(b[2], b[3])]
    r = np.sqrt(max(hole, 0.0) / np.pi)
    s = [max(b[1] - b[0], 1e-9), max(b[3] - b[2], 1e-9)]

    def f(x):
        d2 = ((x[0] - c[0]) / s[0]) ** 2 + ((x[1] - c[1]) / s[1]) ** 2
        return float(0.01 + 0.05 * d2) if hole > 0 and d2 <= r * r else penalty
    return f


class Counter:
    def __init__(self, f, raise_at=None, exc=ValueError):
        self.f, self.n, self.raise_at, self.exc = f, 0, raise_at, exc

    def __call__(self, x):
        self.n += 1
        if self.raise_at is not None and self.n == self.raise_at:
            raise self.exc("raised on purpose")
        return self.f(x)


# ----------------------------------------------------------------------------------------
# Checks of the search code (candidate only; gp_minimize is the reference)
# ----------------------------------------------------------------------------------------

def check_initial_points(hs, b, n_init):
    dims = _dims(b)
    f = smooth_surface(b, 0)
    ref = gp_minimize(f, dims, n_calls=n_init, n_initial_points=n_init, **GP)
    got = hs.initial_points(dims, n_init)
    ok, det = same_value([list(x) for x in ref.x_iters[:n_init]], [list(x) for x in got])
    return ok, det or f"{n_init} points identical"


def check_fast_minimize(hs, b, f_factory, n_calls, n_init, require):
    """Run fast_minimize and gp_minimize on the same surface; ``require`` decides what must hold."""
    dims = _dims(b)
    fr, fc = Counter(f_factory()), Counter(f_factory())
    (ref, ref_exc) = _run(lambda: gp_minimize(fr, dims, n_calls=n_calls, n_initial_points=n_init, **GP))
    out, exc = _run(lambda: hs.fast_minimize(fc, dims, n_calls, n_init))
    if ref_exc or exc:
        same = ref_exc is not None and exc is not None and type(ref_exc) is type(exc)
        return same, (f"both raise {type(exc).__name__}" if same else
                      f"public raised {type(ref_exc).__name__ if ref_exc else '-'} / fast raised "
                      f"{type(exc).__name__ if exc else '-'}")
    res, how = out
    if fc.n > n_calls:
        return False, f"{fc.n} objective calls for a budget of {n_calls}"
    if how == "gp" or require == "identical":
        ok, det = same_value(_result_fields(ref), _result_fields(res))
        return ok and how == "gp", (f"path {how}; " + (det or "x, fun, x_iters, func_vals identical to gp_minimize"))
    if require == "first point":
        ok = list(res.x) == list(ref.x_iters[0]) and res.fun == ref.fun and list(res.x) == list(ref.x)
        return ok, f"path {how}; x {'=' if ok else '!='} gp_minimize x (first point), fun {res.fun:g} vs {ref.fun:g}"
    if require == "valid":
        ok = res.fun == min(res.func_vals) and list(res.x) in [list(v) for v in res.x_iters]
        return ok, f"path {how}; fun {res.fun:.4g} (gp_minimize {ref.fun:.4g}), {fc.n} calls"
    raise ValueError(require)


BOUNDS = {"typical": (0.0612, 1.0, -0.5, 0.5), "narrow window": (0.95, 1.0, -0.5, 0.5),
          "tiny box": (0.0999, 0.1, -0.001, 0.001), "wide filter": (0.05, 3.0, -3.0, 3.0),
          "positive filter": (0.2, 5.0, 0.0, 0.01)}


def search_cases(hs):
    """[(group, case, description, n, fn() -> (ok, detail))]"""
    cases = []
    for bname, b in BOUNDS.items():
        for n_init in (15, 30):
            cases.append(("initial_points", f"{bname}, {n_init} points",
                          f"window [{b[0]}, {b[1]}], filter [{b[2]}, {b[3]}]", n_init,
                          lambda b=b, n=n_init: check_initial_points(hs, b, n)))
    for n_init in (1, 2, 5):
        cases.append(("initial_points", f"typical, {n_init} point(s)", "small n_initial_points", n_init,
                      lambda n=n_init: check_initial_points(hs, BOUNDS["typical"], n)))
    b = BOUNDS["typical"]
    for n_calls, n_init, label in ((20, 15, "default"), (50, 30, "deep_search")):
        cases += [
            ("fast_minimize", f"smooth surface, {label}", "values differ from the start: must equal gp_minimize",
             n_calls, lambda nc=n_calls, ni=n_init: check_fast_minimize(hs, b, lambda: smooth_surface(b, 1), nc, ni,
                                                                         "identical")),
            ("fast_minimize", f"penalty with a large hole, {label}",
             "some random points already below the penalty: must equal gp_minimize", n_calls,
             lambda nc=n_calls, ni=n_init: check_fast_minimize(hs, b, lambda: penalty_surface(b, 3, 0.4), nc, ni,
                                                                "identical")),
            ("fast_minimize", f"flat 0.1 everywhere, {label}",
             "no hole: result must be gp_minimize's (the first random point)", n_calls,
             lambda nc=n_calls, ni=n_init: check_fast_minimize(hs, b, lambda: penalty_surface(b, 0, 0.0), nc, ni,
                                                                "first point")),
            ("fast_minimize", f"flat 7.0 everywhere, {label}", "flat at another value: same rule", n_calls,
             lambda nc=n_calls, ni=n_init: check_fast_minimize(hs, b, lambda: penalty_surface(b, 0, 0.0, 7.0), nc, ni,
                                                                "first point")),
            ("fast_minimize", f"flat 0 everywhere, {label}", "flat at zero: same rule", n_calls,
             lambda nc=n_calls, ni=n_init: check_fast_minimize(hs, b, lambda: penalty_surface(b, 0, 0.0, 0.0), nc, ni,
                                                                "first point")),
            ("fast_minimize", f"penalty with a small hole, {label}",
             "flat start, hole only the exploration can find: valid result within budget", n_calls,
             lambda nc=n_calls, ni=n_init: check_fast_minimize(hs, b, lambda: penalty_surface(b, 5, 0.02), nc, ni,
                                                                "valid")),
            ("fast_minimize", f"NaN everywhere, {label}", "same outcome as gp_minimize (error or result)", n_calls,
             lambda nc=n_calls, ni=n_init: check_fast_minimize(hs, b, lambda: (lambda x: float("nan")), nc, ni,
                                                                "identical")),
        ]
    for at in (1, 8, 15):
        cases.append(("fast_minimize", f"objective raises on call {at}", "same exception type as gp_minimize", 20,
                      lambda at=at: _raise_case(hs, b, at)))
    cases.append(("fast_minimize", "objective raises during exploration", "error propagates (call 17 of 20)", 20,
                  lambda: _raise_case(hs, b, 17, flat=True)))
    cases.append(("fast_minimize", "n_calls equals n_initial_points", "no steps left: random points only", 15,
                  lambda: check_fast_minimize(hs, b, lambda: penalty_surface(b, 0, 0.0), 15, 15, "first point")))
    return cases


def _raise_case(hs, b, at, flat=False):
    dims = _dims(b)
    fac = (lambda: penalty_surface(b, 0, 0.0)) if flat else (lambda: smooth_surface(b, 2))
    _, e1 = _run(lambda: gp_minimize(Counter(fac(), at), dims, n_calls=20, n_initial_points=15, **GP))
    _, e2 = _run(lambda: hs.fast_minimize(Counter(fac(), at), dims, 20, 15))
    if flat:
        ok = isinstance(e2, ValueError)
        return ok, f"fast raised {type(e2).__name__ if e2 else 'nothing'}"
    ok = e1 is not None and e2 is not None and type(e1) is type(e2)
    return ok, f"public {type(e1).__name__ if e1 else '-'} / fast {type(e2).__name__ if e2 else '-'}"


# ----------------------------------------------------------------------------------------
# PTAClassifier on odd transients
# ----------------------------------------------------------------------------------------

def _odd_transients(data_frames):
    rng = np.random.default_rng(11)
    base = slope_transient(rng, 0.0, 0.5, 0.6, 1.8)
    out = {
        "two points": base.iloc[[0, -1]],
        "ten points": base.iloc[::13].head(10),
        "cut at 1 hr": base[base["Time"] <= 1.0],
        "cut at 3 hr": base[base["Time"] <= 3.0],
        "starts late (no WBS)": base[base["Time"] >= 0.05],
        "flat derivative": base.assign(Derivative=1.0),
        "zero derivative tail": base.assign(Derivative=np.where(base["Time"] > 50, 0.0, base["Derivative"])),
        "negative derivative points": base.assign(Derivative=np.where(np.arange(len(base)) % 9 == 0,
                                                                      -base["Derivative"], base["Derivative"])),
        "duplicate times": pd.concat([base, base.iloc[40:60]]).sort_values("Time", kind="stable"),
        "noisy (20%)": base.assign(Derivative=base["Derivative"] * np.exp(rng.normal(0, 0.2, len(base)))),
        "dense (5000 points)": pd.DataFrame({c: np.interp(np.linspace(0, len(base) - 1, 5000), np.arange(len(base)),
                                                          base[c].to_numpy(float)) for c in base.columns}),
    }
    for k, f in enumerate(data_frames[:3]):
        out[f"reference transient {k + 1}"] = f
    return {k: v.reset_index(drop=True) for k, v in out.items()}


def _predict(impl, frame, **kw):
    def fn():
        c = impl.fe.PTAClassifier()
        c.fit(frame.to_numpy(float))
        out, dist, res = c.predict_optimize(**kw)
        return {"output_data": out, "distance_data": dist, "params": c.get_params(), "dsw": c.dsw,
                "fun": float(res.fun)}
    return fn


def classifier_cases(ref, cand, data_frames):
    cases = []
    for name, frame in _odd_transients(data_frames).items():
        for deep in (False, True):
            if deep and not name.startswith(("reference", "cut", "two")):
                continue
            label = name + (", deep_search" if deep else "")
            cases.append(("predict_optimize default", label, "repo default must equal public", len(frame),
                          lambda f=frame, d=deep: _compare_default(ref, cand, f, d)))
            cases.append(("predict_optimize fast_search", label, "no error public does not raise", len(frame),
                          lambda f=frame, d=deep: _compare_fast(ref, cand, f, d)))
    # group runs where the smoothing window changes between transients (state carried by detect_features)
    rng = np.random.default_rng(5)
    long_ = [slope_transient(rng, 0.25, -0.5, 0.7, 1.9) for _ in range(3)]
    short = [f[f["Time"] <= 10 ** rng.uniform(0.0, 0.6)].reset_index(drop=True) for f in long_]
    for label, frames in (("short transient first", [short[0], long_[1], long_[2]]),
                          ("short transient in the middle", [long_[0], short[1], long_[2]]),
                          ("short transient last", [long_[0], long_[1], short[2]])):
        cases.append(("detect_features default", label, "repo default must equal public", len(frames),
                      lambda fr=frames: _compare_group(ref, cand, fr, False)))
        cases.append(("detect_features fast_search", label, "no error public does not raise", len(frames),
                      lambda fr=frames: _compare_group(ref, cand, fr, True)))
    return cases


def _compare_default(ref, cand, frame, deep):
    a, b = _run(_predict(ref, frame, deep_search=deep)), _run(_predict(cand, frame, deep_search=deep))
    return _strict(a, b)


def _strict(a, b):
    (ra, ea), (rb, eb) = a, b
    if ea or eb:
        ok = ea is not None and eb is not None and type(ea) is type(eb)
        return ok, (f"both raise {type(ea).__name__}" if ok else
                    f"public raised {type(ea).__name__ if ea else '-'} / repo raised {type(eb).__name__ if eb else '-'}")
    ok, det = same_value(ra, rb)
    return ok, det or "identical"


def _compare_fast(ref, cand, frame, deep):
    (ra, ea) = _run(_predict(ref, frame, deep_search=deep))
    (rb, eb) = _run(_predict(cand, frame, deep_search=deep, fast_search=True))
    if eb and not ea:
        return False, f"fast_search raised {type(eb).__name__}: {str(eb)[:80]}; public did not"
    if ea and eb:
        return True, f"both raise ({type(ea).__name__} / {type(eb).__name__})"
    if ea:
        return True, f"public raised {type(ea).__name__}; fast_search returned a result"
    same = same_value(ra, rb)[0]
    return True, "identical" if same else f"differs (objective {ra['fun']:.4g} public, {rb['fun']:.4g} fast)"


def _compare_group(ref, cand, frames, fast):
    def run(impl, fast_):
        def fn():
            import matplotlib.pyplot as plt
            pr = impl.pr.PatternRecognition()
            pr.fit([f.copy() for f in frames])
            try:
                pr.detect_features(**({"fast_search": True} if fast_ else {}))
            finally:
                plt.close("all")
            return {"output": pr.output, "distance": pr.distance, "params": pr.params}
        return _run(fn)
    a, b = run(ref, False), run(cand, fast)
    if not fast:
        return _strict(a, b)
    if b[1] and not a[1]:
        return False, f"fast_search raised {type(b[1]).__name__}; public did not"
    return True, "identical" if (not a[1] and not b[1] and same_value(a[0], b[0])[0]) else "differs, no new error"


# ----------------------------------------------------------------------------------------
# Running
# ----------------------------------------------------------------------------------------

def run_named(ref, cand, data_frames, log=print):
    rows = []
    cases = [(g, c, d, n, fn) for g, c, d, n, fn in search_cases(cand.hs)] + classifier_cases(ref, cand, data_frames)
    for grp, case, desc, n, fn in cases:
        out, exc = _run(fn)
        if exc is not None:
            ok, detail = False, f"check crashed: {type(exc).__name__}: {str(exc)[:100]}"
        else:
            ok, detail = out
        rows.append({"group": grp, "case": case, "description": desc, "n": n,
                     "status": "ok" if ok else "NOT AS REQUIRED", "detail": detail})
    by = pd.DataFrame(rows).groupby("group", sort=False)["status"].apply(lambda s: f"{(s == 'ok').sum()}/{len(s)}")
    for g, v in by.items():
        log(f"    {g:<30} {v} as required")
    for r in rows:
        if r["status"] != "ok":
            log(f"    [FAIL] {r['group']} / {r['case']}: {r['detail']}")
    return rows


def run_fuzz(cand, count, seed, log=print):
    """Random bounds, budgets and surfaces (smooth, or penalty with a hole of 0-40% of the box)."""
    rng = np.random.default_rng(seed + 77)
    summary = {"count": 0, "ok": 0, "flat_starts": 0, "gp_found_fast_missed": 0, "fast_found_gp_missed": 0,
               "seed": seed}
    failures = []
    for i in range(count):
        lo_w = float(rng.uniform(0.02, 0.9))
        b = (lo_w, float(lo_w + rng.uniform(0.01, 2.0)), float(rng.uniform(-1.5, 0.0)), 0.0)
        b = (b[0], b[1], b[2], float(b[2] + rng.uniform(0.01, 2.0)))
        n_calls, n_init = ((20, 15), (50, 30), (12, 6), (8, 8))[int(rng.integers(0, 4))]
        kind = "smooth" if rng.random() < 0.2 else "penalty"
        hole = float(rng.choice([0.0, 0.005, 0.02, 0.05, 0.1, 0.4]))
        s = int(rng.integers(0, 10 ** 6))
        fac = (lambda: smooth_surface(b, s)) if kind == "smooth" else (lambda: penalty_surface(b, s, hole))
        dims = _dims(b)
        fr, fc = Counter(fac()), Counter(fac())
        ref, e1 = _run(lambda: gp_minimize(fr, dims, n_calls=n_calls, n_initial_points=n_init, **GP))
        out, e2 = _run(lambda: cand.hs.fast_minimize(fc, dims, n_calls, n_init))
        summary["count"] += 1
        detail, ok = "", True
        if e1 or e2:
            ok = e1 is not None and e2 is not None and type(e1) is type(e2)
            detail = f"public {type(e1).__name__ if e1 else '-'} / fast {type(e2).__name__ if e2 else '-'}"
        else:
            res, how = out
            ok = fc.n <= n_calls and list(res.x[:]) in [list(v) for v in res.x_iters] and res.fun == min(res.func_vals)
            ok &= list(ref.x_iters[0]) == list(res.x_iters[0])
            if how == "gp":
                same, detail = same_value(_result_fields(ref), _result_fields(res))
                ok &= same
            else:
                summary["flat_starts"] += 1
                summary["gp_found_fast_missed"] += int(ref.fun < res.fun)
                summary["fast_found_gp_missed"] += int(res.fun < ref.fun)
                if how == "flat":
                    ok &= list(res.x) == list(ref.x_iters[0])
                detail = f"path {how}: fun {res.fun:.4g} vs gp_minimize {ref.fun:.4g}"
        summary["ok"] += int(ok)
        if not ok:
            failures.append({"group": "random surface", "case": f"#{i}", "description":
                             f"{kind} hole={hole} bounds={tuple(round(v, 3) for v in b)} calls={n_calls}/{n_init}",
                             "n": n_calls, "status": "NOT AS REQUIRED", "detail": detail})
    return summary, failures
