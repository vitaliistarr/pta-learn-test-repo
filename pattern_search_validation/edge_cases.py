"""
Edge cases for the pattern-search speed-up: public pta-learn vs this repository.

The speed-up replaces the per-subset loop of ``PatternRecognition.get_interval`` (every subset of transients
that leaves k of them out, resampled with a pandas frame and scanned row by row) with ``_SubsetSearch``, which
scores all subsets of a level together with NumPy. Inputs it does not cover go through the original loop.

Each case gives both implementations the same detect_features output (regime labels per point) and calls
``get_interval`` or ``get_stable_pattern``. Everything they produce must be the same: the recognized flag, the
stable-pattern table (values, NaN, dtypes), the per-transient confidence, and the printed log (drop levels,
every detection with its duration, the max_durations array), or both must raise the same exception type.
A seeded random run adds hundreds of mixed inputs on top.
"""
from __future__ import annotations

import contextlib
import io
import re
import warnings

import numpy as np
import pandas as pd

from synthetic import DISTANCE_COLUMNS, label_frame

TIMING_LINE = re.compile(r"^time to recognize interval .*$", re.M)


# ----------------------------------------------------------------------------------------
# Outcome capture and comparison
# ----------------------------------------------------------------------------------------

def _run(fn):
    with warnings.catch_warnings():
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
        try:
            diff = np.abs(a.to_numpy(float) - b.to_numpy(float))
            return False, f"values differ (max abs diff {np.nanmax(diff) if diff.size else float('nan'):.3g})"
        except (TypeError, ValueError):
            return False, "values differ"
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False, f"shape differs {a.shape} vs {b.shape}"
        if a.dtype != b.dtype:
            return False, f"dtype differs {a.dtype} vs {b.dtype}"
        if np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
            return True, ""
        return False, f"values differ, max abs diff {np.nanmax(np.abs(a.astype(float) - b.astype(float))):.3g}"
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False, f"keys differ {sorted(map(str, a))} vs {sorted(map(str, b))}"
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
    if isinstance(a, str) and isinstance(b, str):
        if a == b:
            return True, ""
        k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return False, f"text differs at char {k}: {a[max(0, k - 30):k + 40]!r} vs {b[max(0, k - 30):k + 40]!r}"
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

def make_pr(impl, pairs):
    """PatternRecognition holding copies of detect_features output (output, distance) pairs."""
    pr = impl.pr.PatternRecognition()
    pr.output = [o.copy() for o, _ in pairs]
    pr.distance = [d.copy() for _, d in pairs]
    return pr


def pattern_state(pr, log):
    """Everything get_interval / get_stable_pattern leave behind, with the elapsed-time line removed."""
    return {"recognized": getattr(pr, "pattern_recognized", None),
            "intervals": pr.stable_pattern_intervals,
            "confidence": dict(getattr(pr, "confidence", {}) or {}),
            "log": TIMING_LINE.sub("", log)}


def call_get_interval(impl, pairs, minimum_interval_length=0.3, max_drop=None, search=None, prepare=None, twice=None):
    """get_interval as get_stable_pattern calls it (max drop N - 2) unless max_drop is given."""
    def fn():
        pr = make_pr(impl, pairs)
        if prepare:
            prepare(pr)
        md = len(pairs) - 2 if max_drop is None else max_drop
        kw = {} if search is None else {"search": search}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pr.get_interval(minimum_interval_length, md, **kw)
            if twice is not None:                     # second call on the same object (state carried over)
                pr.output = [o.copy() for o, _ in twice]
                pr.distance = [d.copy() for _, d in twice]
                pr.get_interval(minimum_interval_length, len(twice) - 2, **kw)
        return pattern_state(pr, buf.getvalue())
    return fn


def call_get_stable_pattern(impl, pairs, minimum_interval_length=0.3):
    def fn():
        import matplotlib.pyplot as plt
        pr = make_pr(impl, pairs)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                pr.get_stable_pattern(minimum_interval_length)
        finally:
            plt.close("all")
        return pattern_state(pr, buf.getvalue())
    return fn


# ----------------------------------------------------------------------------------------
# Named cases
# ----------------------------------------------------------------------------------------

def _pair(seed, segments, t0=-3.0, t1=3.0, n=500):
    return label_frame(np.random.default_rng(seed), segments, t0, t1, n)


def _shared(n_tr, seed=0, n=500, t0=-3.0, t1=3.0):
    """n_tr transients that share a radial run (about 1.2 log cycles), with different other regimes."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_tr):
        a = rng.uniform(-0.6, -0.3)
        out.append(_pair(seed * 100 + k, [(t0, -1.5, 4), (-1.5, a, 1), (a, a + 1.2, 0), (1.2, t1, 1 + k % 2)],
                         t0 + rng.uniform(0, 0.2), t1 - rng.uniform(0, 0.2), n))
    return out


def _fragmented(n_tr, seed=0):
    """No regime run reaches 0.3 log cycles anywhere: the search runs to the last level."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_tr):
        segs, a, prev = [(-3.0, -2.5, 4)], -2.5, 4
        while a < 3:
            b = a + rng.uniform(0.08, 0.25)
            r = int(rng.choice([x for x in range(4) if x != prev]))
            segs.append((a, b, r))
            a, prev = b, r
        out.append(_pair(seed * 100 + k, segs, -3.0 + rng.uniform(-0.3, 0.3), 3.0 + rng.uniform(-0.3, 0.3)))
    return out


def _longest_common_run(pairs, keep, regime=0):
    """Duration of the longest run of `regime` shared by the kept transients, computed as get_interval does."""
    from scipy.interpolate import interp1d
    outs = [pairs[i][0] for i in keep]
    t_min = max(o["Time"].values[0] for o in outs)
    t_max = min(o["Time"].values[-1] for o in outs)
    grid = np.logspace(np.log10(t_min), np.log10(t_max), num=500)
    ok = np.ones(500, bool)
    for o in outs:
        ok &= interp1d(o["Time"].values, o["Regime"].values, kind="linear", fill_value="extrapolate")(grid) == regime
    best, start = 0.0, None
    for i, v in enumerate(list(ok) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            best = max(best, np.log10(grid[i - 1]) - np.log10(grid[start]))
            start = None
    return best


def _edit(pairs, k, fn):
    """Copy of pairs with fn applied to transient k's output frame."""
    out = [(o.copy(), d.copy()) for o, d in pairs]
    out[k] = (fn(out[k][0]), out[k][1])
    return out


def _set(col, idx, value):
    def f(o):
        o = o.copy()
        o.loc[o.index[idx], col] = value
        return o
    return f


def named_cases():
    """(group, case, description, number of transients, factory(impl) -> callable)"""
    base = _shared(4, seed=1)
    frag = _fragmented(6, seed=2)
    cases = []

    def add(group, case, desc, pairs, **kw):
        cases.append((group, case, desc, len(pairs),
                      lambda impl, p=pairs, k=kw: call_get_interval(impl, p, **k)))

    # sizes and drop limits
    add("sizes", "shared radial, 4 transients", "found at the first level", base)
    add("sizes", "no transients", "empty group (public raises)", [], max_drop=0)
    add("sizes", "2 transients", "smallest group get_stable_pattern drops nothing from", base[:2])
    add("sizes", "1 transient, max drop 2", "a level that keeps no transient (public raises)", frag[:1], max_drop=2)
    add("sizes", "1 transient with a pattern", "found before any drop", base[:1], max_drop=2)
    add("sizes", "3 transients, max drop 3", "the last level keeps no transient", frag[:3], max_drop=3)
    add("sizes", "3 transients, max drop 6", "levels past N have no subsets", frag[:3] + [], max_drop=6)
    add("sizes", "max drop 0", "only the full group", frag, max_drop=0)
    add("sizes", "max drop -1", "negative limit", frag, max_drop=-1)
    add("sizes", "6 fragmented, full search", "nothing found down to 2 transients", frag)
    add("sizes", "10 fragmented, full search", "1,013 subsets, nothing found", _fragmented(10, seed=3))
    mixed = _fragmented(3, seed=4) + _shared(5, seed=5)
    add("sizes", "found after dropping 3 of 8", "56 subsets compete at the last level", mixed)

    # minimum interval length
    for v, label in ((0.0, "0 (single grid points count)"), (-1.0, "negative"), (float("nan"), "NaN"),
                     (float("inf"), "inf"), (6.0, "6 log cycles (whole range)"), (1e-12, "1e-12")):
        add("minimum length", f"minimum {label}", "on the shared group", base, minimum_interval_length=v)
    add("minimum length", "minimum 0 on fragmented", "every run counts", frag, minimum_interval_length=0.0)
    # minimum exactly at a detected duration, and one float step above it (the comparison and the pruning bound)
    d = _longest_common_run(base, range(len(base)))
    add("minimum length", "minimum = longest run", f"exactly the shared run's duration ({d:.6g})", base,
        minimum_interval_length=float(d))
    add("minimum length", "minimum just above longest run", "one float step longer: nothing at the first level",
        base, minimum_interval_length=float(np.nextafter(d, np.inf)), max_drop=1)
    pairs_frag = [(i, j) for i in range(len(frag)) for j in range(i + 1, len(frag))]
    d2 = max(_longest_common_run(frag, keep, r) for keep in pairs_frag for r in range(3))
    add("minimum length", "minimum = best pair run", f"found only at the last level ({d2:.6g})", frag,
        minimum_interval_length=float(d2))
    add("minimum length", "minimum just above best pair run", "one float step longer: nothing found", frag,
        minimum_interval_length=float(np.nextafter(d2, np.inf)))

    # malformed transients
    empty = (base[0][0].iloc[:0].copy(), base[0][1])
    add("malformed", "empty transient", "no rows (public raises)", [empty] + base[1:])
    add("malformed", "one-point transient", "interp1d needs 2 points", _edit(base, 1, lambda o: o.iloc[:1].copy()))
    add("malformed", "two-point transient", "two samples", _edit(base, 1, lambda o: o.iloc[[0, -1]].copy()))
    add("malformed", "missing Regime column", "KeyError", _edit(base, 2, lambda o: o.drop(columns="Regime")))
    add("malformed", "missing Time column", "KeyError", _edit(base, 2, lambda o: o.drop(columns="Time")))
    add("malformed", "NaN first time", "non-finite common start (original loop)", _edit(base, 0, _set("Time", 0, np.nan)))
    add("malformed", "NaN last time", "non-finite common end (original loop)", _edit(base, 3, _set("Time", -1, np.nan)))
    add("malformed", "NaN time inside", "inside the series", _edit(base, 2, _set("Time", 250, np.nan)))
    add("malformed", "inf last time", "infinite common end", _edit(base, 1, _set("Time", -1, np.inf)))
    add("malformed", "zero first time", "log10(0) = -inf", _edit(base, 1, _set("Time", 0, 0.0)))
    add("malformed", "negative first time", "log10 of a negative time", _edit(base, 1, _set("Time", 0, -1.0)))
    add("malformed", "NaN regimes", "a block of NaN labels inside the shared run",
        _edit(base, 2, _set("Regime", slice(240, 260), np.nan)))
    add("malformed", "all regimes NaN", "no label at all", _edit(base, 2, lambda o: o.assign(Regime=np.nan)))
    add("malformed", "unsorted times", "rows shuffled", _edit(base, 1, lambda o: o.sample(frac=1, random_state=0)))
    add("malformed", "reversed times", "rows in reverse order", _edit(base, 1, lambda o: o.iloc[::-1].copy()))
    add("malformed", "duplicate times", "every row twice (interp1d divides by zero)",
        _edit(base, 1, lambda o: pd.concat([o, o]).sort_values("Time", kind="stable")))
    add("malformed", "duplicate times, reset index", "every row twice, new index",
        _edit(base, 1, lambda o: pd.concat([o, o]).sort_values("Time", kind="stable").reset_index(drop=True)))

    # time ranges
    late = [_pair(40 + k, [(-1, 4, 0)], 1.0, 4.0) for k in range(2)]
    add("time ranges", "non-overlapping ranges", "common start after common end (decreasing grid)",
        [_pair(30, [(-3, 0, 0), (0, 3, 1)], -3.0, 0.0)] + late, max_drop=1)
    add("time ranges", "touching ranges", "common start = common end (500 equal grid points)",
        [_pair(31, [(-3, 3, 0)], -3.0, 0.0), _pair(32, [(-3, 3, 0)], 0.0, 3.0)], max_drop=0,
        minimum_interval_length=0.0)
    add("time ranges", "identical ranges", "every subset shares one grid", [_pair(33 + k, [(-1, 1, 0)]) for k in range(5)])
    add("time ranges", "tiny range", "1e-9 log cycles wide", [_pair(36 + k, [(-1, 1, 0)], 0.0, 1e-9, 50) for k in range(3)],
        minimum_interval_length=0.0)
    add("time ranges", "huge times", "1e200 to 1e300", [_pair(37 + k, [(220, 280, 0)], 200, 300) for k in range(3)])
    add("time ranges", "tiny times", "1e-300 to 1e-200", [_pair(38 + k, [(-280, -220, 0)], -300, -200) for k in range(3)])
    add("time ranges", "staggered ranges", "each transient starts and ends at its own time",
        [_pair(39 + k, [(-3, 3, 0)], -3.0 + 0.3 * k, 3.0 - 0.2 * k) for k in range(6)], minimum_interval_length=8.0)

    # dtypes
    add("dtypes", "int regimes", "Regime as int64", [(o.assign(Regime=o["Regime"].astype(np.int64)), d) for o, d in base])
    add("dtypes", "float32 regimes", "Regime as float32",
        [(o.assign(Regime=o["Regime"].astype(np.float32)), d) for o, d in base])
    add("dtypes", "mixed regime dtypes", "int, float32 and float64 in one group",
        [(base[0][0].assign(Regime=base[0][0]["Regime"].astype(np.int32)), base[0][1]),
         (base[1][0].assign(Regime=base[1][0]["Regime"].astype(np.float32)), base[1][1])] + base[2:])
    add("dtypes", "float32 time", "Time as float32 (original loop)",
        [(o.assign(Time=o["Time"].astype(np.float32)), d) for o, d in base])
    add("dtypes", "nullable Float64 regimes", "pandas extension dtype (original loop)",
        [(o.assign(Regime=o["Regime"].astype("Float64")), d) for o, d in base])
    add("dtypes", "bool regimes", "Regime as bool (original loop)",
        [(o.assign(Regime=o["Regime"] == 0), d) for o, d in base])
    add("dtypes", "int time", "Time as int64 (original loop)",
        [(o.assign(Time=np.maximum(np.round(o["Time"] * 1e6), 1).astype(np.int64)), d) for o, d in base])

    # labels and ties
    add("labels", "fractional regimes", "labels 0.5 and 1.5", _edit(base, 0, lambda o: o.assign(Regime=o["Regime"] + 0.5)))
    add("labels", "0 to 2 step", "linear interpolation gives exactly 1 between neighbours",
        [_pair(50 + k, [(-3, 0.0 + 0.001 * k, 0), (0.0 + 0.001 * k, 3, 2)], n=60) for k in range(3)],
        minimum_interval_length=0.0)
    add("labels", "only boundary and WBS", "regimes 3 and 4 are never searched",
        [_pair(55 + k, [(-3, 0, 4), (0, 3, 3)]) for k in range(4)], max_drop=2)
    add("labels", "regime 7", "a label outside pta-learn's five", _edit(base, 0, lambda o: o.assign(Regime=7.0)))
    add("labels", "identical transients", "every subset gives the same duration (argmax ties)", [base[0]] * 5)
    two_runs = [_pair(60 + k, [(-2, -1, 0), (-1, 0, 1), (0, 1, 0), (1, 3, 2)]) for k in range(3)]
    add("labels", "two equal runs", "the first of two equally long runs is kept", two_runs)
    add("labels", "all radial", "one run over the whole range", [_pair(65 + k, [(-4, 4, 0)]) for k in range(4)])
    add("labels", "three regimes shared", "radial, linear-up and linear-down all shared",
        [_pair(70 + k, [(-3, -1, 0), (-1, 1, 1), (1, 3, 2)]) for k in range(4)])

    # object state
    add("state", "called twice", "second call finds nothing: the first call's table stays (public behaviour)",
        base, twice=frag)
    add("state", "four regime columns", "stable_pattern_intervals with a Boundary column (original loop)", base,
        prepare=lambda pr: pr.stable_pattern_intervals.insert(3, "Boundary", np.nan))
    add("state", "two regime columns", "stable_pattern_intervals without Linear-down (original loop)", base,
        prepare=lambda pr: pr.stable_pattern_intervals.drop(columns="Linear-down", inplace=True))

    # get_stable_pattern (search + plot)
    for label, pairs in (("shared radial", base), ("fragmented", frag[:5]), ("found after drop", mixed)):
        cases.append(("get_stable_pattern", label, "full public entry point, plot included", len(pairs),
                      lambda impl, p=pairs: call_get_stable_pattern(impl, p)))
    return cases


def run_named(ref, cand, log=print):
    rows = []
    for group, case, desc, n, make in named_cases():
        status, detail = compare_outcomes(_run(make(ref)), _run(make(cand)))
        rows.append({"group": group, "case": case, "description": desc, "n": n, "status": status, "detail": detail})
        flag = "ok " if status.startswith("identical") else "FAIL"
        log(f"    [{flag}] {group:<18} {case:<34} {detail[:70]}")
    return rows


# ----------------------------------------------------------------------------------------
# Random inputs
# ----------------------------------------------------------------------------------------

def _random_pairs(rng):
    n_tr = int(rng.integers(1, 9))
    pairs, notes = [], []
    style = rng.choice(["random", "shared", "fragmented"], p=[0.5, 0.25, 0.25])
    for k in range(n_tr):
        t0, t1 = rng.uniform(-4, -1), rng.uniform(1, 4)
        if rng.random() < 0.1:
            t0, t1 = rng.uniform(-1, 3), rng.uniform(-3, 1)                      # may not overlap
            t0, t1 = min(t0, t1), max(t0, t1) + 1e-6
        n = int(rng.choice([2, 3, 10, 60, 300, 500, 800], p=[0.03, 0.03, 0.09, 0.15, 0.3, 0.3, 0.1]))
        if style == "shared" and rng.random() < 0.8:
            a = rng.uniform(-1, 0)
            segs = [(t0, a, 4), (a, a + rng.uniform(0.2, 1.5), int(rng.integers(0, 3))), (a + 1.5, t1, 1)]
        elif style == "fragmented":
            segs, a = [], t0
            while a < t1:
                b = a + rng.uniform(0.05, 0.4)
                segs.append((a, b, int(rng.integers(0, 5))))
                a = b
        else:
            cuts = np.sort(rng.uniform(t0, t1, int(rng.integers(0, 6))))
            edges = [t0, *cuts, t1]
            segs = [(edges[i], edges[i + 1], int(rng.integers(0, 5))) for i in range(len(edges) - 1)]
        o, d = label_frame(rng, segs, t0, t1, n)
        r = rng.random()
        if r < 0.03:
            o.loc[o.index[int(rng.integers(0, n))], "Regime"] = np.nan; notes.append("NaN regime")
        elif r < 0.05:
            o.loc[o.index[int(rng.integers(0, n))], "Time"] = np.nan; notes.append("NaN time")
        elif r < 0.08:
            o = pd.concat([o, o.iloc[::7]]).sort_values("Time", kind="stable"); notes.append("duplicate times")
        elif r < 0.10:
            o = o.sample(frac=1, random_state=int(rng.integers(0, 1000))); notes.append("unsorted")
        elif r < 0.13:
            o["Regime"] = o["Regime"].astype(np.int64); notes.append("int regimes")
        elif r < 0.15:
            o["Regime"] = o["Regime"].astype(np.float32); notes.append("float32 regimes")
        elif r < 0.16:
            o["Time"] = o["Time"].astype(np.float32); notes.append("float32 time")
        elif r < 0.18:
            o["Time"] = np.round(o["Time"], 3); notes.append("rounded times")
        pairs.append((o, d))
    if style == "shared" and rng.random() < 0.3 and n_tr > 1:
        pairs[int(rng.integers(0, n_tr))] = pairs[0]                                 # an identical copy
        notes.append("identical copy")
    return pairs, f"{style}" + (f" ({', '.join(sorted(set(notes)))})" if notes else "")


def fuzz_cases(count, seed):
    rng = np.random.default_rng(seed)
    for k in range(count):
        pairs, desc = _random_pairs(rng)
        n_tr = len(pairs)
        ml = float(rng.choice([0.0, 0.05, 0.1, 0.3, 0.3, 0.3, 0.6, 1.0, 2.0]))
        md = int(rng.choice([n_tr - 2, n_tr - 2, n_tr - 2, 0, 1, 2, n_tr]))
        if rng.random() < 0.1:
            kind = "get_stable_pattern"
            make = (lambda impl, p=pairs, m=ml: call_get_stable_pattern(impl, p, m))
        else:
            kind = "get_interval"
            make = (lambda impl, p=pairs, m=ml, d=md: call_get_interval(impl, p, m, d))
        yield k, kind, f"{n_tr} transients, {desc}, min {ml:g}, max drop {md}", n_tr, make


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


__all__ = ["DISTANCE_COLUMNS", "call_get_interval", "call_get_stable_pattern", "compare_outcomes", "fuzz_cases",
           "make_pr", "named_cases", "pattern_state", "run_fuzz", "run_named", "same_value"]
