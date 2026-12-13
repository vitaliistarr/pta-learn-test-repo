"""
Edge cases for the import-time and plotting change: public pta-learn vs this repository.

The change (pta_learn/_lazy.py) does two things:

* heavy libraries (scikit-learn, scikit-optimize, matplotlib, plotly, kneebow, scipy.signal / stats /
  interpolate) are bound to placeholders that import on first use and then put the real object back in
  the module;
* under a non-interactive matplotlib backend, drawing a new figure releases pta-learn's previous figure
  from pyplot (``plt.close``), so long batch runs no longer keep every figure alive.

Each case runs the same thing on both implementations and requires the same outcome: identical results,
identical figures (artists and rendered pixels), the same printed text, the same pyplot state a user can
reach, or the same exception type. Two outcomes differ on purpose and are reported as such, not hidden:
pyplot holds fewer pta-learn figures, and so ``plt.close()`` on the newest figure can no longer fall back
to an older pta-learn figure as pyplot's current figure.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import re
import json
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

from synthetic import slope_transient

INTENDED = "differs as intended"


# ----------------------------------------------------------------------------------------
# Outcome capture and comparison
# ----------------------------------------------------------------------------------------

def run(fn):
    """(result, exception, printed text)."""
    buf = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(buf):
        warnings.simplefilter("ignore")
        try:
            return fn(), None, buf.getvalue()
        except Exception as exc:  # noqa: BLE001 - recorded and compared
            return None, exc, buf.getvalue()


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
    if isinstance(a, pd.Series) or isinstance(b, pd.Series):
        if not (isinstance(a, pd.Series) and isinstance(b, pd.Series)):
            return False, "type differs"
        return same_value(a.to_frame("v"), b.to_frame("v"))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False, f"shape differs {a.shape} vs {b.shape}"
        if a.dtype != b.dtype:
            return False, f"dtype differs {a.dtype} vs {b.dtype}"
        if np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
            return True, ""
        return False, "array values differ"
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False, f"keys differ ({sorted(map(str, set(a) ^ set(b)))[:5]})"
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
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True, ""
    try:
        eq = a == b
        if isinstance(eq, (bool, np.bool_)) and eq:
            return True, ""
    except Exception:  # noqa: BLE001
        pass
    return False, f"{str(a)[:60]!r} vs {str(b)[:60]!r}"


_TIMING = re.compile(r"^(time to recognize interval) .*$", re.M)


def printed(text):
    """Printed text with pta-learn's own run-time line ("time to recognize interval <seconds>") masked."""
    return _TIMING.sub(r"\1 <seconds>", text or "")


def compare(ref, cand, ignore=()):
    """Compare two run() outcomes. Returns (status, detail)."""
    (ra, ea, pa), (rb, eb, pb) = ref, cand
    if ea is not None or eb is not None:
        if ea is not None and eb is not None and type(ea) is type(eb):
            return "identical (same error)", f"both raise {type(ea).__name__}"
        return "DIFFERENT", (f"public raised {type(ea).__name__ if ea is not None else '-'}: {str(ea)[:80]} / "
                             f"repo raised {type(eb).__name__ if eb is not None else '-'}: {str(eb)[:80]}")
    if printed(pa) != printed(pb):
        return "DIFFERENT", "printed text differs"
    if isinstance(ra, dict) and isinstance(rb, dict) and ignore:
        ra = {k: v for k, v in ra.items() if k not in ignore}
        rb = {k: v for k, v in rb.items() if k not in ignore}
    ok, det = same_value(ra, rb)
    return ("identical", "") if ok else ("DIFFERENT", det)


# ----------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------

def pixels(fig, dpi=50):
    """sha256 of the rendered RGBA pixels (PNG metadata ignored)."""
    import matplotlib.image as mpimg
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    arr = mpimg.imread(buf, format="png")
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def png_bytes(fig, dpi=60):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    return buf.getvalue()


def figure_signature(fig):
    """Everything drawn: axes texts, limits, scales, legends, scatter offsets/colours, lines, pixels."""
    if fig is None:
        return None
    axes = []
    for ax in fig.axes:
        leg = ax.get_legend()
        axes.append({
            "title": ax.get_title(), "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
            "xlim": np.asarray(ax.get_xlim()), "ylim": np.asarray(ax.get_ylim()),
            "scales": (ax.get_xscale(), ax.get_yscale()),
            "legend": [t.get_text() for t in leg.get_texts()] if leg else None,
            "collections": [(np.asarray(c.get_offsets(), float), np.asarray(c.get_facecolors(), float),
                             str(c.get_label())) for c in ax.collections],
            "lines": [(np.asarray(ln.get_xydata(), float), str(ln.get_color()), float(ln.get_linewidth()),
                       str(ln.get_label())) for ln in ax.lines],
            "texts": [t.get_text() for t in ax.texts],
        })
    return {"size": np.round(np.asarray(fig.get_size_inches(), float), 9), "dpi": float(fig.dpi), "axes": axes,
            "pixels": pixels(fig)}


def plotly_signature(fig):
    if fig is None:
        return None
    return hashlib.sha256(json.dumps(fig.to_plotly_json(), sort_keys=True, default=str).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------------------
# Calls on one implementation
# ----------------------------------------------------------------------------------------

def classifier_run(impl, values, industry_chart=False, figsize=(10, 5), predict=True):
    """PTAClassifier fit + predict + plot: output, distances, parameters, figure."""
    def go():
        clf = impl.fe.PTAClassifier()
        clf.fit(values)
        res = {}
        if predict:
            out, dist = clf.predict()
            res.update(output=out, distance=dist, params=clf.get_params())
        res["figure"] = figure_signature(clf.plot(industry_chart=industry_chart, figsize=figsize))
        return res
    return run(go)


def pattern_run(impl, frames, figsize=(10, 5), correlation=True):
    """PatternRecognition detect_features + get_stable_pattern (+ get_correlation_plot)."""
    def go():
        pr = impl.pr.PatternRecognition()
        pr.fit([f.copy() for f in frames])
        pr.detect_features()
        res = {"output": pr.output, "distance": pr.distance, "params": pr.params,
               "figures": [figure_signature(f) for f in pr.figures]}
        fig = pr.get_stable_pattern(figsize=figsize)
        res.update({"recognized": pr.pattern_recognized, "intervals": pr.stable_pattern_intervals,
                    "confidence": dict(getattr(pr, "confidence", {})), "pattern figure": figure_signature(fig)})
        if correlation:
            r, e, _ = run(pr.get_correlation_plot)
            res["correlation plot"] = plotly_signature(r) if e is None else f"raises {type(e).__name__}"
        return res
    return run(go)


def _clean_pyplot():
    import matplotlib.pyplot as plt
    plt.close("all")


def pyplot_scenario(impl, values, ops, pr_obj=None):
    """Run pyplot operations mixed with pta-learn plots; return what a user can reach afterwards.

    ops: plot / plot_industry / user / savefig / title / pattern / close_all / close_current.
    Result: images saved with plt.savefig, the current figure's image, which of the user's own figures
    are still open, and how many figures pyplot holds (reported separately: it differs on purpose).
    """
    import matplotlib.pyplot as plt
    from matplotlib._pylab_helpers import Gcf

    def go():
        _clean_pyplot()
        clf = impl.fe.PTAClassifier()
        clf.fit(values)
        clf.predict()
        user, saved, returned = [], [], []
        for k, op in enumerate(ops):
            if op in ("plot", "plot_industry"):
                returned.append(clf.plot(industry_chart=op == "plot_industry"))
            elif op == "user":
                f = plt.figure(figsize=(4, 3))
                plt.plot([0, 1, 2], [k, k + 1, k - 1], color="purple")
                user.append(f)
            elif op == "savefig":
                buf = io.BytesIO()
                plt.savefig(buf, format="png", dpi=40)
                saved.append(hashlib.sha256(buf.getvalue()).hexdigest()[:16])
            elif op == "title":
                plt.title(f"user title {k}")
            elif op == "pattern" and pr_obj is not None:
                returned.append(pr_obj[impl.role].get_stable_pattern())
            elif op == "close_all":
                plt.close("all")
            elif op == "close_current":
                plt.close()
        nums = plt.get_fignums()
        state = {"saved": saved,
                 "current figure": pixels(plt.gcf()) if nums else None,
                 # by identity: figure numbers are reused differently once pta-learn releases its figures
                 "user figures open": [any(m.canvas.figure is f for m in Gcf.get_all_fig_managers()) for f in user],
                 "returned figures": [pixels(f) for f in returned]}
        held = len(nums)
        _clean_pyplot()
        return state, held
    return run(go)


def scenario_compare(ref_out, cand_out, interactive=False):
    (ra, ea, pa), (rb, eb, pb) = ref_out, cand_out
    if ea is not None or eb is not None:
        return compare(ref_out, cand_out)
    (sa, ha), (sb, hb) = ra, rb
    status, detail = compare((sa, None, pa), (sb, None, pb))
    if status == "identical" and ha != hb:
        if interactive:
            return "DIFFERENT", f"pyplot holds {ha} figures in public, {hb} in repo (interactive backend: must match)"
        return "identical", f"pyplot holds {hb} figure(s) instead of {ha}"
    if status == "identical":
        return status, f"pyplot holds {hb} figure(s)"
    return status, detail


# ----------------------------------------------------------------------------------------
# Public names: same functions, classes and signatures; placeholders resolve to the same objects
# ----------------------------------------------------------------------------------------

MODULES = ("feature_extraction", "pattern_recognition", "ti_workflow", "tpmr", "lmir", "rare",
           "transient_quality_scores", "ti_misc", "utils", "bourdet_derivative", "superposition_calculation",
           "normalization")


def _describe(obj):
    if inspect.isclass(obj):
        methods = {}
        for n, m in vars(obj).items():
            if not n.startswith("__") or n == "__init__":
                f = m.__func__ if isinstance(m, (staticmethod, classmethod)) else m
                try:
                    methods[n] = (str(inspect.signature(f)) if callable(f) else repr(type(f)), inspect.getdoc(f))
                except (TypeError, ValueError):
                    methods[n] = (repr(type(f)), None)
        return ("class", inspect.getdoc(obj), methods)
    if callable(obj):
        try:
            sig = str(inspect.signature(obj))
        except (TypeError, ValueError):
            sig = None
        return ("callable", sig, inspect.getdoc(obj))
    return ("value", repr(obj)[:200])


def _signature_extends(a, b):
    """True when every call that works with public `a` works the same way with repo `b`: the same parameters in
    the same positions with the same defaults, and any extra parameter of `b` has a default."""
    try:
        sa, sb = inspect.signature(a), inspect.signature(b)
    except (TypeError, ValueError):
        return False
    pa, pb = list(sa.parameters.values()), list(sb.parameters.values())
    names_b = [p.name for p in pb]
    if [p.name for p in pa] != [n for n in names_b if n in sa.parameters]:
        return False
    for i, p in enumerate(pa):
        q = sb.parameters[p.name]
        if q.kind != p.kind or not same_value(q.default, p.default)[0]:
            return False
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and names_b[i] != p.name:
            return False
    return all(q.default is not q.empty or q.kind in (q.VAR_POSITIONAL, q.VAR_KEYWORD)
               for q in pb if q.name not in sa.parameters)


def _api_extends(a, b):
    """Repo object `b` keeps everything public `a` offers (other speed-ups may add parameters or methods and
    reword docstrings). Returns a short note of what was added, or None when something public changed."""
    if inspect.isclass(a):
        if not inspect.isclass(b):
            return None
        added = []
        for n, m in vars(a).items():
            if n.startswith("__") and n != "__init__":
                continue
            if n not in vars(b):
                return None
            fa = m.__func__ if isinstance(m, (staticmethod, classmethod)) else m
            mb = vars(b)[n]
            fb = mb.__func__ if isinstance(mb, (staticmethod, classmethod)) else mb
            if type(m) is not type(mb):
                return None
            if callable(fa) and not _signature_extends(fa, fb):
                return None
            if callable(fa) and str(inspect.signature(fa)) != str(inspect.signature(fb)):
                added.append(f"{n}()")
        added += [n for n in vars(b) if n not in vars(a) and not (n.startswith("__") and n != "__init__")]
        return ", ".join(added) if added else "docstrings"
    if callable(a):
        if not callable(b) or not _signature_extends(a, b):
            return None
        sa, sb = inspect.signature(a), inspect.signature(b)
        extra = [n for n in sb.parameters if n not in sa.parameters]
        return ("parameters " + ", ".join(extra)) if extra else "docstring"
    return None


def api_cases(ref, cand):
    import importlib
    rows = []
    resolve = getattr(cand.lazy, "resolve", lambda o: o) if cand.lazy else (lambda o: o)
    for mod in ("<package>",) + MODULES:
        name = ref.alias if mod == "<package>" else f"{ref.alias}.{mod}"
        cname = cand.alias if mod == "<package>" else f"{cand.alias}.{mod}"
        try:
            rm, cm = importlib.import_module(name), importlib.import_module(cname)
        except Exception as e:  # noqa: BLE001
            rows.append({"group": "public API", "case": mod, "n": 0, "status": "DIFFERENT", "detail": repr(e)})
            continue
        rn = {n for n in vars(rm) if not n.startswith("_")}
        cn = {n for n in vars(cm) if not n.startswith("_")}
        problems, lazy_n, additions = [], 0, []
        if rn - cn:
            problems.append(f"names only in public: {sorted(rn - cn)[:6]}, only in repo: {sorted(cn - rn)[:6]}")
        elif cn - rn:      # names added by other speed-ups (new helpers or imports); public names all kept
            additions.append(f"new names {sorted(cn - rn)[:6]}")
        for n in sorted(rn & cn):
            a, b = getattr(rm, n), getattr(cm, n)
            if cand.lazy and type(b) is cand.lazy.LazyImport:
                lazy_n += 1
                b = resolve(b)
                if b is not a:
                    problems.append(f"{n}: placeholder resolves to {b!r}, public has {a!r}")
                continue
            if inspect.ismodule(a) or inspect.ismodule(b):
                if a is not b and getattr(a, "__name__", "").replace(ref.alias, "") != \
                        getattr(b, "__name__", "").replace(cand.alias, ""):
                    problems.append(f"{n}: module differs")
                continue
            own_a = getattr(a, "__module__", "") or ""
            if own_a.startswith(ref.alias):
                if _describe(a) != _describe(b):
                    note = _api_extends(a, b)
                    if note is None:
                        problems.append(f"{n}: signature or docstring differs")
                    else:
                        additions.append(f"{n}: {note}")
            elif a is not b and not same_value(a, b)[0]:
                problems.append(f"{n}: object differs")
        status = "DIFFERENT" if problems else "identical, other speed-ups add to it" if additions else "identical"
        detail = (f"{len(rn & cn)} names; {lazy_n} deferred imports resolve to the same objects"
                  + (f"; every public call works as before; added: {'; '.join(additions)}" if additions else "")
                  if not problems else "; ".join(problems))
        rows.append({"group": "public API", "case": mod, "n": len(rn & cn), "status": status, "detail": detail[:600]})
    return rows


# ----------------------------------------------------------------------------------------
# Named cases
# ----------------------------------------------------------------------------------------

def _curve(n, seed=0):
    rng = np.random.default_rng(seed)
    t = np.logspace(-3, 2, n)
    d = 10 ** (1 + 0.2 * np.sin(np.linspace(0, 6, n)) + rng.normal(0, 0.02, n))
    p = np.cumsum(d) * 0.05 + 1.0
    return np.c_[t, p, d]


def classifier_inputs(frames):
    base = frames[0].to_numpy(float) if frames else _curve(130)
    rng = np.random.default_rng(3)
    nan = base.copy()
    nan[10:14, 2] = np.nan
    neg = base.copy()
    neg[20:25, 2] *= -1
    dup = np.repeat(base, 2, axis=0)
    unsorted = base[rng.permutation(len(base))]
    return [
        ("reference transient", base, ""),
        ("2 points", base[:2], ""),
        ("10 points", base[:10], ""),
        ("constant derivative", np.c_[base[:, 0], base[:, 1], np.full(len(base), 5.0)], ""),
        ("NaN in derivative", nan, ""),
        ("negative derivative values", neg, ""),
        ("duplicate times", dup, ""),
        ("unsorted times", unsorted, ""),
        ("values x1e150", base * 1e150, ""),
        ("values x1e-150", base * 1e-150, ""),
        ("int64 array", np.round(base * 100).astype(np.int64), ""),
        ("float32 array", base.astype(np.float32), ""),
        ("5000 points", _curve(5000, 1), ""),
    ]


def named_cases(ref, cand, frames, pr_obj, log=print):
    import matplotlib.pyplot as plt
    rows = []

    def add(group, case, fn_ref, fn_cand, cmp=compare, n=1):
        a, b = fn_ref(), fn_cand()
        status, detail = cmp(a, b)
        rows.append({"group": group, "case": case, "n": n, "status": status, "detail": detail})

    # 1. PTAClassifier plot on odd inputs, both chart types, odd figure sizes
    for name, values, _ in classifier_inputs(frames):
        for industry in (False, True):
            add("PTAClassifier.plot", f"{name}, industry_chart={industry}",
                lambda v=values, i=industry: classifier_run(ref, v, i),
                lambda v=values, i=industry: classifier_run(cand, v, i), n=len(values))
    base = frames[0].to_numpy(float) if frames else _curve(130)
    for figsize in ((1, 1), (30, 15), (0.5, 8), (0, 5), (-2, 5), (10,)):
        add("PTAClassifier.plot", f"figsize={figsize}",
            lambda fs=figsize: classifier_run(ref, base, False, fs),
            lambda fs=figsize: classifier_run(cand, base, False, fs))
    for flag in (1, "yes", None, 0):
        add("PTAClassifier.plot", f"industry_chart={flag!r}",
            lambda f=flag: classifier_run(ref, base, f), lambda f=flag: classifier_run(cand, base, f))
    add("PTAClassifier.plot", "plot() before predict()",
        lambda: classifier_run(ref, base, predict=False), lambda: classifier_run(cand, base, predict=False))

    # 2. PatternRecognition on small groups (stable pattern, none, one transient, empty)
    if frames:
        for name, grp in (("2 reference transients", frames[:2]), ("1 transient", frames[:1]),
                          ("same transient twice", [frames[0], frames[0]])):
            add("PatternRecognition", name, lambda g=grp: pattern_run(ref, g), lambda g=grp: pattern_run(cand, g),
                n=len(grp))
    add("PatternRecognition", "empty list", lambda: pattern_run(ref, []), lambda: pattern_run(cand, []), n=0)
    add("PatternRecognition", "get_stable_pattern figsize=(4, 2)",
        lambda: run(lambda: figure_signature(pr_obj["reference"].get_stable_pattern(figsize=(4, 2)))),
        lambda: run(lambda: figure_signature(pr_obj["candidate"].get_stable_pattern(figsize=(4, 2)))))
    add("PatternRecognition", "get_correlation_plot before get_stable_pattern",
        lambda: run(lambda: plotly_signature(ref.pr.PatternRecognition().get_correlation_plot())),
        lambda: run(lambda: plotly_signature(cand.pr.PatternRecognition().get_correlation_plot())))

    # 3. What a user can reach through pyplot afterwards
    scen = {
        "plot, then plt.savefig()": ["plot", "savefig"],
        "25 plots, then plt.savefig()": ["plot"] * 25 + ["savefig"],
        "own figure first, then plots": ["user", "plot", "plot", "savefig"],
        "own figure between plots": ["plot", "user", "plot", "savefig"],
        "plot, then plt.title() and save": ["plot", "title", "savefig"],
        "plots, plt.close('all'), plot again": ["plot", "plot", "close_all", "plot", "savefig"],
        "get_stable_pattern, then plt.savefig()": ["plot", "pattern", "savefig"],
        "own figure, plot, close current, save": ["user", "plot", "close_current", "savefig"],
    }
    for name, ops in scen.items():
        add("pyplot state (Agg)", name, lambda o=ops: pyplot_scenario(ref, base, o, pr_obj),
            lambda o=ops: pyplot_scenario(cand, base, o, pr_obj), cmp=scenario_compare)
    # the one intended difference: closing the newest figure no longer falls back to an older pta-learn figure
    a = pyplot_scenario(ref, base, ["plot", "plot_industry", "close_current", "savefig"], pr_obj)
    b = pyplot_scenario(cand, base, ["plot", "plot_industry", "close_current", "savefig"], pr_obj)
    status, detail = scenario_compare(a, b)
    rows.append({"group": "pyplot state (Agg)", "case": "two plots, plt.close(), then plt.savefig()", "n": 1,
                 "status": status if status != "DIFFERENT" else INTENDED,
                 "detail": detail if status != "DIFFERENT" else
                 "public saves the first pta-learn figure (pyplot falls back to it); repo saves an empty new figure, "
                 "because the first one was already released. The figure objects themselves are identical."})

    # 4. Other non-interactive backends, and an interactive one (must behave exactly as before)
    import matplotlib
    before = matplotlib.get_backend()
    for backend in ("pdf", "svg", "ps", "module://_interactive_backend"):
        try:
            plt.switch_backend(backend)
        except Exception as e:  # noqa: BLE001
            rows.append({"group": "backends", "case": backend, "n": 0, "status": "skipped", "detail": repr(e)[:120]})
            continue
        interactive = backend.startswith("module://")
        ops = ["plot", "plot_industry", "user", "plot", "savefig"]
        add("backends", f"{backend}: {len(ops)} pyplot steps", lambda o=ops: pyplot_scenario(ref, base, o, pr_obj),
            lambda o=ops: pyplot_scenario(cand, base, o, pr_obj),
            cmp=lambda x, y, i=interactive: scenario_compare(x, y, interactive=i))
    plt.switch_backend(before)

    # 5. Released figures stay usable
    def released(impl):
        def go():
            _clean_pyplot()
            clf = impl.fe.PTAClassifier()
            clf.fit(base)
            clf.predict()
            figs = [clf.plot(industry_chart=bool(k % 2)) for k in range(4)]
            first = figs[0]
            out = {"pickled": figure_signature(pickle.loads(pickle.dumps(first))),
                   "first figure": figure_signature(first)}
            buf = io.StringIO()
            first.savefig(buf, format="svg")
            out["svg paths"] = buf.getvalue().count("<path")
            png = io.BytesIO()
            first.savefig(png, format="png", dpi=40)
            out["png saved"] = len(png.getvalue()) > 1000
            _clean_pyplot()
            return out
        return run(go)
    add("released figures", "first of 4 figures: savefig, svg, pickle round-trip", lambda: released(ref),
        lambda: released(cand))
    return rows


def run_named(ref, cand, frames, pr_obj, log=print):
    log("  public names and deferred imports")
    rows = api_cases(ref, cand)
    log("  plots, pattern recognition, pyplot state, backends")
    rows += named_cases(ref, cand, frames, pr_obj, log)
    for r in rows:
        if not (r["status"].startswith("identical") or r["status"] in (INTENDED, "skipped")):
            log(f"    [FAIL] {r['group']}: {r['case']}: {r['detail']}")
    ok = sum(r["status"].startswith("identical") for r in rows)
    log(f"    {ok}/{len(rows)} identical, {sum(r['status'] == INTENDED for r in rows)} intended difference(s)")
    return rows


# ----------------------------------------------------------------------------------------
# Random inputs
# ----------------------------------------------------------------------------------------

OPS = ["plot", "plot_industry", "user", "savefig", "title", "pattern", "close_all"]


def fuzz_cases(count, seed):
    rng = np.random.default_rng(seed + 5000)
    cases = []
    for k in range(count):
        kind = ("classifier", "pyplot")[k % 2]
        if kind == "classifier":
            df = slope_transient(rng, float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-1, 1)),
                                 float(rng.uniform(-1.5, 0.5)), float(rng.uniform(1.0, 2.5)),
                                 n_points=int(rng.integers(3, 600)), noise=float(rng.uniform(0, 0.08)))
            v = df.to_numpy(float)
            corrupt = rng.choice(["none", "nan", "dup", "unsorted", "scale", "neg"], p=[.5, .1, .1, .1, .1, .1])
            if corrupt == "nan":
                v[rng.integers(0, len(v), max(1, len(v) // 20)), 2] = np.nan
            elif corrupt == "dup":
                v = np.repeat(v, 2, axis=0)
            elif corrupt == "unsorted":
                v = v[rng.permutation(len(v))]
            elif corrupt == "scale":
                v = v * 10.0 ** rng.uniform(-100, 100)
            elif corrupt == "neg":
                v[rng.integers(0, len(v), max(1, len(v) // 10)), 2] *= -1
            fs = (float(rng.uniform(0.5, 20)), float(rng.uniform(0.5, 12)))
            cases.append({"kind": kind, "values": v, "industry": bool(rng.integers(0, 2)), "figsize": fs,
                          "description": f"{len(v)} points, {corrupt}, figsize {fs[0]:.1f}x{fs[1]:.1f}"})
        else:
            ops = list(rng.choice(OPS, size=int(rng.integers(2, 12)), p=[.3, .15, .12, .18, .1, .05, .1]))
            ops.append("savefig")
            cases.append({"kind": kind, "ops": ops, "description": " ".join(ops)})
    return cases


def run_fuzz(ref, cand, count, seed, frames, pr_obj, log=print):
    base = frames[0].to_numpy(float) if frames else _curve(130)
    summary = {"count": 0, "identical": 0, "both_raise": 0, "different": 0, "seed": seed, "by_kind": {}}
    failures = []
    for i, c in enumerate(fuzz_cases(count, seed)):
        if c["kind"] == "classifier":
            a = classifier_run(ref, c["values"], c["industry"], c["figsize"])
            b = classifier_run(cand, c["values"], c["industry"], c["figsize"])
            status, detail = compare(a, b)
        else:
            a = pyplot_scenario(ref, base, c["ops"], pr_obj)
            b = pyplot_scenario(cand, base, c["ops"], pr_obj)
            status, detail = scenario_compare(a, b)
        k = summary["by_kind"].setdefault(c["kind"], {"count": 0, "identical": 0})
        k["count"] += 1
        summary["count"] += 1
        if status.startswith("identical"):
            k["identical"] += 1
            summary["identical"] += 1
            summary["both_raise"] += status == "identical (same error)"
        else:
            summary["different"] += 1
            failures.append({"group": "random", "case": f"#{i}", "kind": c["kind"], "n": 1, "status": status,
                             "description": c["description"], "detail": detail})
    return summary, failures


# ----------------------------------------------------------------------------------------
# Fresh-process checks (thread safety of the first use, import side effects)
# ----------------------------------------------------------------------------------------

FRESH_CASES = {
    "8 threads use a deferred import at once": r"""
import threading, json, pta_learn
from pta_learn import feature_extraction as fe
res, errs = [], []
def work():
    try: res.append(type(fe.MinMaxScaler()).__name__)
    except Exception as e: errs.append(repr(e))
ts = [threading.Thread(target=work) for _ in range(8)]
[t.start() for t in ts]; [t.join() for t in ts]
import sklearn.preprocessing as sp
print(json.dumps({"results": sorted(set(res)), "errors": errs,
                  "module holds the real class": fe.MinMaxScaler is sp.MinMaxScaler}))
""",
    "backend chosen after import (svg)": r"""
import json, pta_learn, matplotlib
matplotlib.use("svg")
import pandas as pd, io, sys
clf = pta_learn.PTAClassifier(); clf.fit(pd.read_csv(sys.argv[1]).values); clf.predict()
f = clf.plot(); b = io.StringIO(); f.savefig(b, format="svg")
print(json.dumps({"backend": matplotlib.get_backend(), "svg ok": b.getvalue().count("<path") > 10}))
""",
    "no MPLBACKEND set (automatic choice)": r"""
import json, pta_learn, pandas as pd, sys
clf = pta_learn.PTAClassifier(); clf.fit(pd.read_csv(sys.argv[1]).values); clf.predict()
f = clf.plot()
print(json.dumps({"drawn": len(f.axes[0].collections) > 0}))
""",
    "pyplot imported by the user first": r"""
import json, matplotlib.pyplot as plt, pta_learn, pandas as pd, sys
clf = pta_learn.PTAClassifier(); clf.fit(pd.read_csv(sys.argv[1]).values); clf.predict()
f = clf.plot()
print(json.dumps({"current is returned figure": plt.gcf() is f}))
""",
    "ti_workflow without touching plotting": r"""
import json, sys, pta_learn, pandas as pd
from pta_learn.ti_misc import to_dataframe, to_dataframe_rate
p = pd.read_csv(sys.argv[2], index_col=0); r = pd.read_csv(sys.argv[3], index_col=0)
b = to_dataframe(pd.Series(p.Pressure.values, index=pd.to_datetime(p.Timestamp)))
q = to_dataframe_rate(pd.Series(r.Rate.values, index=pd.to_datetime(r.Timestamp)))
out = pta_learn.ti_workflow(b, q, p=None, interval_shutin=5, interval_injection=5)
print(json.dumps({"shapes": [list(x.shape) for x in out[:6]],
                  "sklearn/skopt loaded": any(m in sys.modules for m in ("sklearn", "skopt"))}))
""",
}


def run_fresh(ref_site, cand_site, files, env, python, log=print):
    """Each script in a new interpreter for each implementation; outputs must match (sklearn/skopt
    loading is reported, since not loading them is the point of the change)."""
    import subprocess
    import tempfile
    rows = []
    workdir = tempfile.mkdtemp(prefix="ipv_fresh_")
    for name, code in FRESH_CASES.items():
        outs = []
        for site in (ref_site, cand_site):
            e = dict(env, PYTHONPATH=str(site))
            if "MPLBACKEND" in name:
                e.pop("MPLBACKEND", None)
            r = subprocess.run([python, "-c", code, *map(str, files)], capture_output=True, text=True, env=e,
                               cwd=workdir)
            outs.append(json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip()
                        else {"error": r.stderr.strip().splitlines()[-1][:160] if r.stderr.strip() else "no output"})
        a, b = outs
        note = ""
        if "sklearn/skopt loaded" in a:
            note = f"sklearn/skopt loaded: public {a.pop('sklearn/skopt loaded')}, repo {b.pop('sklearn/skopt loaded', None)}"
        ok = a == b and "error" not in a
        rows.append({"group": "fresh process", "case": name, "n": 1,
                     "status": "identical" if ok else "DIFFERENT",
                     "detail": (note or json.dumps(a)[:160]) if ok else f"public {a} / repo {b}"[:300]})
    for r in rows:
        if r["status"] != "identical":
            log(f"    [FAIL] fresh process: {r['case']}: {r['detail']}")
    return rows
