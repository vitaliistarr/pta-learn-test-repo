#!/usr/bin/env python
"""
Validate the faster hyper-parameter search (fast_search) in PatternRecognition.detect_features against public
pta-learn.

Runs public pta-learn (latest PyPI release by default) and this repository side by side on the same transient
groups, three ways: public, repo with default settings, and repo with ``fast_search=True``.

* Repo default must be identical to public (every output frame, distance frame, optimized parameter set and
  stable-pattern result): this is the PASS/FAIL check.
* ``fast_search=True`` changes the optimizer path on purpose. For every transient the report measures whether
  its result is identical to public and, where it is not, by how much: share of points with another regime
  label, whether the sequence of regimes is the same, how far regime boundaries moved (log time), the change in
  filter value and window length, and the objective value each search reached. It never may raise an error
  where public does not.
* Times: detect_features per group and the parameter search alone (predict_optimize) per transient.

Inputs: the reference transients in data/*_loglog_transient*.csv, optional folders given on the command line
(CSV groups or app datasets with _aw/loglog_transients/), synthetic slope-profile and well-test-model groups
for one or more seeds, stress variants and deep-search re-runs (synthetic.py), and edge cases plus random
objective surfaces on the new search code (edge_cases.py).

Writes hyperparam_search_validation_report.html, hyperparam_search_validation_summary.md, CSV tables and run_info.json; see README.md. Exit code 0 when every check
passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib
import importlib.metadata
import inspect
import io
import json
import os
import pickle
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
# numba's on-disk cache stores the module name a kernel was compiled under; the two implementations are
# imported under other names than pta_learn, so they get a cache folder of their own (before numba loads).
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path("~/.cache/pta-learn-hyperparam-search-validation/numba").expanduser()))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import edge_cases  # noqa: E402
import report_html  # noqa: E402
import synthetic  # noqa: E402

COLUMNS = ["Time", "Pressure", "Derivative"]
CHANGED_FILES = ("feature_extraction.py", "pattern_recognition.py")
OUTPUT_MARKER = "HYPERPARAM_SEARCH_VALIDATION_OUTPUT"
REGIME_NAMES = ["Radial", "Linear-up", "Linear-down", "Boundary", "WBS"]
SMALL_SHIFT = 0.1          # log-time cycles: boundary moves up to this count as "small"


# ----------------------------------------------------------------------------------------
# Loading the two pta-learn implementations side by side
# ----------------------------------------------------------------------------------------

class Implementation:
    """One pta-learn source tree imported as ``_pta_learn_<role>``.

    A stub package in ``stub_root`` points its ``__path__`` at the source folder, so pta-learn's own
    ``__init__`` is not run and both trees load in one process.
    """

    def __init__(self, role, src, version, origin, stub_root):
        self.role = role
        self.src = Path(src).resolve()
        self.version = version
        self.origin = origin
        self.alias = f"_pta_learn_{role}"
        pkg = Path(stub_root) / self.alias
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text(f"__path__[:] = [{str(self.src)!r}]\n", encoding="utf-8")
        self.stub_root = str(stub_root)
        self.fe = importlib.import_module(f"{self.alias}.feature_extraction")
        self.pr = importlib.import_module(f"{self.alias}.pattern_recognition")
        try:
            self.hs = importlib.import_module(f"{self.alias}.hyperparam_search")
        except ImportError:
            self.hs = None
        self.has_fast = "fast_search" in inspect.signature(self.pr.PatternRecognition.detect_features).parameters
        h = hashlib.sha256()
        for f in CHANGED_FILES + (("hyperparam_search.py",) if self.hs else ()):
            h.update((self.src / f).read_bytes())
        self.sha256 = h.hexdigest()
        self.kind = "fast_search option" if self.has_fast else "gp_minimize search"
        self.label = f"{'public' if role == 'reference' else 'repo'} pta-learn {version} ({self.kind})"
        self.calls = []
        _instrument(self)

    def info(self):
        return {"role": self.role, "version": self.version, "origin": self.origin, "src": str(self.src),
                "search": self.kind, "sha256 (changed files)": self.sha256}


def _instrument(impl):
    """Record time, best objective value and search path of every predict_optimize call (results unchanged)."""
    cls = impl.fe.PTAClassifier
    original = cls.predict_optimize

    def predict_optimize(self, *a, **k):
        t0 = time.perf_counter()
        out = original(self, *a, **k)
        dt = time.perf_counter() - t0
        res = out[2]
        impl.calls.append({"search_s": dt, "objective": float(res.fun), "calls": len(res.func_vals),
                           "path": getattr(self, "search_path", "gp")})
        return out

    predict_optimize.__wrapped__ = original
    cls.predict_optimize = predict_optimize


def _src_version(src):
    pyproject = Path(src).parent / "pyproject.toml"
    if pyproject.is_file():
        for line in pyproject.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("version"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    for dist_info in Path(src).parent.glob("pta_learn-*.dist-info"):
        return dist_info.name[len("pta_learn-"):-len(".dist-info")]
    return "unknown"


def _git_describe():
    try:
        sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no",
                                "--", "pta_learn"], capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _latest_pypi_version():
    with urllib.request.urlopen("https://pypi.org/pypi/pta-learn/json", timeout=15) as r:
        return json.load(r)["info"]["version"]


def resolve_reference(args, candidate_src):
    """Public pta-learn sources: --reference-src, an installed release, or a PyPI download."""
    if args.reference_src:
        src = Path(args.reference_src).resolve()
        return src, _src_version(src), f"--reference-src {src}"
    wanted = args.reference_version
    if wanted == "latest":
        try:
            wanted = _latest_pypi_version()
        except Exception as exc:  # offline: fall back to whatever release is installed
            print(f"  ! could not query PyPI for the latest pta-learn ({exc}); using the installed release")
            wanted = None
    try:
        dist = importlib.metadata.distribution("pta-learn")
        loc = Path(dist.locate_file("pta_learn")).resolve()
        inside_repo = loc == candidate_src or REPO_ROOT in loc.parents
        if (wanted is None or dist.version == wanted) and (loc / "pattern_recognition.py").is_file() and not inside_repo:
            return loc, dist.version, f"installed distribution ({loc})"
    except importlib.metadata.PackageNotFoundError:
        pass
    if wanted is None:
        sys.exit("Cannot locate a public pta-learn release: install it (pip install pta-learn) "
                 "or pass --reference-src / --reference-version.")
    cache = Path(args.cache_dir).expanduser() / f"pta-learn-{wanted}"
    if not (cache / "pta_learn" / "pattern_recognition.py").is_file():
        download = cache.parent / f".download-{wanted}"
        print(f"  downloading pta-learn=={wanted} from PyPI into {cache}")
        subprocess.run([sys.executable, "-m", "pip", "download", f"pta-learn=={wanted}", "--no-deps",
                        "--only-binary=:all:", "--ignore-requires-python", "-q", "-d", str(download)], check=True)
        wheel = next(download.glob("pta_learn-*.whl"))
        with zipfile.ZipFile(wheel) as zf:
            zf.extractall(cache, [m for m in zf.namelist() if m.startswith("pta_learn/")])
        shutil.rmtree(download, ignore_errors=True)
    return cache / "pta_learn", wanted, f"PyPI wheel pta-learn=={wanted} (cached in {cache})"


# ----------------------------------------------------------------------------------------
# Inputs: groups of transients (Time, Pressure, Derivative)
# ----------------------------------------------------------------------------------------

class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in ("numpy", "pandas") or (module, name) == ("builtins", "slice"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a dataset pickle")


def safe_read_pickle(path):
    with open(path, "rb") as f, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return _SafeUnpickler(f).load()


def _as_transient(df, where):
    """Time, Pressure, Derivative in that order (PatternRecognition uses DataFrame.values)."""
    rename = {"Delta_Time": "Time", "Delta_Pressure": "Pressure", "Pressure_derivative": "Derivative"}
    df = df.rename(columns=rename)
    if not set(COLUMNS) <= set(df.columns):
        raise ValueError(f"{where}: needs columns {COLUMNS} (or Delta_Time, Delta_Pressure, Derivative), "
                         f"found {list(df.columns)}")
    return df[COLUMNS].astype(float).reset_index(drop=True)


def group(name, kind, scenario, frames, description="", expected="", source="", manifest=None, deep=False):
    return {"name": name, "kind": kind, "scenario": scenario, "frames": frames, "description": description,
            "expected": expected, "source": source, "manifest": manifest or [], "deep_search": deep}


def repo_groups():
    out = []
    for case, expected in (("Stable_Pattern", "stable pattern"), ("Changing_Pattern", "changing pattern")):
        files = sorted((REPO_ROOT / "data").glob(f"{case}_loglog_transient*.csv"))
        if files:
            out.append(group(f"repo_{case}", "reference", "original", [_as_transient(pd.read_csv(f), f) for f in files],
                             f"data/{case}_loglog_transient*.csv from the repository", expected,
                             ", ".join(f"data/{f.name}" for f in files)))
    return out


def _app_dataset_group(folder):
    """<dataset>/_aw/loglog_transients/*.pkl in _info.csv order (or file-name order)."""
    lt = folder / "loglog_transients"
    info = lt / "_info.csv"
    files = []
    if info.is_file():
        tab = pd.read_csv(info)
        col = next((c for c in ("source file", "file", "name") if c in tab.columns), None)
        if col:
            files = [lt / str(v) for v in tab[col] if (lt / str(v)).is_file()]
    files = files or sorted(lt.glob("*.pkl"))
    frames = []
    for f in files:
        obj = safe_read_pickle(f)
        if isinstance(obj, pd.DataFrame):
            frames.append(_as_transient(obj, f))
    name = (folder.parent.name if folder.name == "_aw" else folder.name)
    return group(f"data_{name}", "real", "original", frames, f"app dataset {name}: {len(frames)} loglog transients",
                 "", str(lt))


def path_groups(paths):
    out = []
    for p in map(Path, paths):
        if not p.exists():
            sys.exit(f"Not found: {p}")
        if p.is_file() and p.suffix == ".csv":
            out.append(group(f"data_{p.stem}", "real", "original", [_as_transient(pd.read_csv(p), p)], str(p), "", str(p)))
            continue
        aws = ([p] if (p / "loglog_transients").is_dir() else []) + \
              [lt.parent for lt in sorted(p.rglob("loglog_transients")) if lt.parent != p]
        aws = [a for a in aws if not any((parent / OUTPUT_MARKER).exists() for parent in a.parents)]
        if aws:
            out += [_app_dataset_group(a) for a in aws]
            continue
        csvs = sorted(p.glob("*.csv"))
        if csvs:
            frames = [_as_transient(pd.read_csv(f), f) for f in csvs if f.name != "manifest.csv"]
            out.append(group(f"data_{p.name}", "real", "original", frames, f"CSV folder {p}", "", str(p)))
            continue
        for sub in sorted(d for d in p.iterdir() if d.is_dir()):
            csvs = [f for f in sorted(sub.glob("*.csv")) if f.name != "manifest.csv"]
            if csvs:
                out.append(group(f"data_{p.name}_{sub.name}", "real", "original",
                                 [_as_transient(pd.read_csv(f), f) for f in csvs], f"CSV folder {sub}", "", str(sub)))
    for g in out:
        if not g["frames"]:
            sys.exit(f"{g['source']}: no transients found")
    return out


def synthetic_groups(args):
    out = []
    for seed in args.seeds:
        sfx = f"_s{seed}" if len(args.seeds) > 1 else ""
        if args.synthetic_groups:
            for name, desc, exp, frames, rows in synthetic.slope_groups(args.synthetic_groups, args.per_group, seed):
                out.append(group(name + sfx, "synthetic", "slopes", frames, desc, exp,
                                 f"synthetic.slope_groups seed {seed}", rows))
        if args.models:
            for name, desc, exp, frames, rows in synthetic.model_groups(args.models, args.per_group, seed):
                out.append(group(name + sfx, "synthetic", "models", frames, desc, exp,
                                 f"synthetic.model_groups seed {seed}", rows))
    return out


def stress_groups(args, base):
    if not args.stress:
        return []
    sources = [(g["name"], g["frames"]) for g in base[:args.stress_sources]]
    return [group(name, "stress", name.split("__")[0].replace("stress_", ""), frames, desc, exp,
                  name.split("__", 1)[1], rows)
            for name, desc, exp, frames, rows in synthetic.stress_groups(sources, args.stress, args.seeds[0])]


def deep_groups(args, pool):
    """The first --deep-groups groups again with deep_search=True (30 random points + 20 GP steps)."""
    return [group(f"deep__{g['name']}", "deep search", "deep_search", g["frames"],
                  f"{g['name']} with deep_search=True", g["expected"], g["name"], g["manifest"], deep=True)
            for g in pool[:args.deep_groups]]


def write_inputs(groups, dest):
    """Generated groups as CSV folders (Time, Pressure, Derivative), reusable as inputs."""
    for g in groups:
        if g["kind"] not in ("synthetic", "stress"):
            continue
        d = dest / g["name"]
        d.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(g["frames"], 1):
            f.to_csv(d / f"transient_{k:02d}.csv", index=False)
        if g["manifest"]:
            pd.DataFrame(g["manifest"]).to_csv(d / "manifest.csv", index=False)


# ----------------------------------------------------------------------------------------
# Running detect_features
# ----------------------------------------------------------------------------------------

def detect(impl, frames, deep, fast, stable_max):
    """detect_features (and get_stable_pattern for small groups). Returns ((result, exception), seconds)."""
    import matplotlib.pyplot as plt
    pr = impl.pr.PatternRecognition()
    pr.fit([f.copy() for f in frames])
    kwargs = {"deep_search": deep}
    if fast:
        kwargs["fast_search"] = True
    res, exc, dt = {}, None, float("nan")
    impl.calls.clear()
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        gc.collect()
        t0 = time.perf_counter()
        try:
            pr.detect_features(**kwargs)
            dt = time.perf_counter() - t0
            res = {"output": pr.output, "distance": pr.distance, "params": pr.params, "search": list(impl.calls)}
            if len(frames) <= stable_max:
                try:
                    pr.get_stable_pattern()
                    res["stable pattern"] = {"recognized": pr.pattern_recognized,
                                             "intervals": pr.stable_pattern_intervals,
                                             "confidence": dict(pr.confidence)}
                except Exception as e:  # noqa: BLE001 - compared like any result
                    res["stable pattern"] = {"error": f"{type(e).__name__}"}
        except Exception as e:  # noqa: BLE001
            exc = e
        finally:
            plt.close("all")
    return (res, exc), dt


def compare_runs(a, b, checks):
    (ra, ea), (rb, eb) = a, b
    rows = []
    if ea or eb:
        same = ea is not None and eb is not None and type(ea) is type(eb)
        detail = f"public raised {type(ea).__name__ if ea else '-'} / repo raised {type(eb).__name__ if eb else '-'}"
        return [{"check": c, "equal": same, "detail": detail} for c in checks]
    for c in checks:
        if c not in ra and c not in rb:
            continue
        ok, detail = edge_cases.same_value(ra.get(c), rb.get(c))
        rows.append({"check": c, "equal": ok, "detail": "identical" if ok else detail})
    return rows


def _segments(out):
    """[(regime, start log time, end log time)] of consecutive runs in one output frame."""
    reg = out["Regime"].to_numpy()
    lt = out["Log_time"].to_numpy()
    seg, start = [], 0
    for i in range(1, len(reg) + 1):
        if i == len(reg) or reg[i] != reg[start]:
            seg.append((int(reg[start]), float(lt[start]), float(lt[i - 1])))
            start = i
    return seg


def _name(r):
    return REGIME_NAMES[r] if 0 <= r < len(REGIME_NAMES) else str(r)


def regime_summary(out):
    """'WBS [-4.60, -2.10] → Radial [...]' from one output frame."""
    if not isinstance(out, pd.DataFrame) or "Regime" not in out or out.empty:
        return ""
    return " → ".join(f"{_name(r)} [{a:.2f}, {b:.2f}]" for r, a, b in _segments(out))


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def transient_difference(ro, fo, rd, fd, rp, fp):
    """How the fast-search result of one transient differs from public's."""
    identical = (edge_cases.same_value(ro, fo)[0] and edge_cases.same_value(rd, fd)[0]
                 and edge_cases.same_value(rp, fp)[0])
    rs, fs = _segments(ro), _segments(fo)
    seq_same = [r for r, _, _ in rs] == [r for r, _, _ in fs]
    if len(ro) == len(fo):
        labels = float(np.mean(ro["Regime"].to_numpy() != fo["Regime"].to_numpy()))
    else:
        labels = float("nan")
    # boundaries: where one regime ends and the next starts (midpoint between the two samples)
    shift = float("nan")
    if seq_same:
        edges_r = [(a[2] + b[1]) / 2 for a, b in zip(rs, rs[1:])]
        edges_f = [(a[2] + b[1]) / 2 for a, b in zip(fs, fs[1:])]
        shift = float(max((abs(x - y) for x, y in zip(edges_r, edges_f)), default=0.0))
    if identical:
        cat = "identical"
    elif seq_same and labels == 0:
        cat = "same labels, other values"
    elif seq_same and shift <= SMALL_SHIFT:
        cat = f"same regimes, boundaries within {SMALL_SHIFT} log"
    elif seq_same:
        cat = f"same regimes, boundaries moved > {SMALL_SHIFT} log"
    else:
        cat = "different regimes"
    return {"result": cat, "labels differ %": 100 * labels, "same regime sequence": seq_same,
            "max boundary shift (log t)": shift,
            "filter change": _num(fp.get("Filter value")) - _num(rp.get("Filter value")),
            "window change": _num(fp.get("Window length")) - _num(rp.get("Window length"))}


STATE_NOTE = report_html.STATE_NOTE

CATEGORIES = ["identical", "same labels, other values", f"same regimes, boundaries within {SMALL_SHIFT} log",
              f"same regimes, boundaries moved > {SMALL_SHIFT} log", "different regimes", "error only with fast_search",
              "error in both", "error only in public"]


def run_group(g, ref, cand, args, timing_rows, equality_rows, transient_rows):
    frames, deep = g["frames"], g["deep_search"]
    times = {"ref": [], "cand": [], "fast": []}
    first = {}
    for r in range(args.repeats):
        order = [("ref", ref, False), ("cand", cand, False), ("fast", cand, True)]
        if r % 2:
            order.reverse()
        for key, impl, fast in order:
            outcome, dt = detect(impl, frames, deep, fast, args.stable_pattern_max)
            times[key].append(dt)
            first.setdefault(key, outcome)
        if np.nansum(times["ref"]) > args.max_repeat_seconds:
            break
    checks = ("output", "distance", "params", "stable pattern")
    base = {"group": g["name"], "kind": g["kind"], "scenario": g["scenario"], "transients": len(frames)}
    for row in compare_runs(first["ref"], first["cand"], checks):
        equality_rows.append({**base, "comparison": "repo default vs public", **row})
    med = {k: float(np.median(v)) for k, v in times.items()}
    (rres, rexc), (fres, fexc) = first["ref"], first["fast"]
    rsearch = sum(c["search_s"] for c in rres.get("search", [])) if rres else float("nan")
    fsearch = sum(c["search_s"] for c in fres.get("search", [])) if fres else float("nan")
    stable_same = None
    if rres and fres and "stable pattern" in rres:
        stable_same = edge_cases.same_value(rres["stable pattern"], fres.get("stable pattern"))[0]
    n_points = int(sum(len(f) for f in frames))
    timing_rows.append({**base, "n_points": n_points, "ref_s": med["ref"], "cand_s": med["cand"],
                        "fast_s": med["fast"], "ref_search_s": rsearch, "fast_search_s": fsearch,
                        "speedup_default": med["ref"] / med["cand"], "speedup_fast": med["ref"] / med["fast"],
                        "speedup_search": rsearch / fsearch if fsearch else float("nan"),
                        "saved_s": med["ref"] - med["fast"], "stable pattern same with fast_search": stable_same})
    for k in range(len(frames)):
        row = {"group": g["name"], "kind": g["kind"], "scenario": g["scenario"], "transient": k + 1,
               "points": len(frames[k])}
        if rexc or fexc:
            cat = ("error in both" if rexc and fexc else "error only with fast_search" if fexc
                   else "error only in public")
            row.update({"result": cat, "public error": type(rexc).__name__ if rexc else "",
                        "fast_search error": type(fexc).__name__ if fexc else ""})
            transient_rows.append(row)
            continue
        rs, fs = rres["search"][k], fres["search"][k]
        rp, fp = rres["params"][k], fres["params"][k]
        row.update(transient_difference(rres["output"][k], fres["output"][k], rres["distance"][k],
                                        fres["distance"][k], rp, fp))
        row.update({"search path": fs["path"], "public filter": rp.get("Filter value"),
                    "fast filter": fp.get("Filter value"), "public window": rp.get("Window length"),
                    "fast window": fp.get("Window length"), "public objective": rs["objective"],
                    "fast objective": fs["objective"], "public calls": rs["calls"], "fast calls": fs["calls"],
                    "public search s": rs["search_s"], "fast search s": fs["search_s"],
                    "public regimes": regime_summary(rres["output"][k]),
                    "fast regimes": regime_summary(fres["output"][k])})
        transient_rows.append(row)
    return first


def plot_payload(g, first, transients=None):
    (rres, _), (fres, _) = first["ref"], first["fast"]
    if not rres or not fres:
        return None
    ks = transients if transients is not None else range(len(rres["output"]))
    return {"name": g["name"], "description": g["description"], "expected": g["expected"],
            "titles": [f"transient {k + 1}" for k in ks],
            "ref": [rres["output"][k][["Log_time", "Log_pressure_derivative", "Regime"]] for k in ks],
            "cand": [fres["output"][k][["Log_time", "Log_pressure_derivative", "Regime"]] for k in ks]}


# ----------------------------------------------------------------------------------------
# Text report
# ----------------------------------------------------------------------------------------

def timing_totals(timing):
    if timing.empty:
        return timing
    t = timing.groupby(["kind", "scenario"], sort=False).agg(
        groups=("group", "size"), transients=("transients", "sum"), n_points=("n_points", "sum"),
        ref_s=("ref_s", "sum"), cand_s=("cand_s", "sum"), fast_s=("fast_s", "sum"),
        ref_search_s=("ref_search_s", "sum"), fast_search_s=("fast_search_s", "sum")).reset_index()
    t["speedup_fast"] = t["ref_s"] / t["fast_s"]
    t["speedup_search"] = t["ref_search_s"] / t["fast_search_s"]
    t["saved_s"] = t["ref_s"] - t["fast_s"]
    return t


def agreement_summary(transients):
    """Counts and headline numbers for fast_search vs public."""
    if transients.empty:
        return {}
    n = len(transients)
    ok = transients[~transients["result"].str.startswith("error")]
    diff = ok[ok["result"] != "identical"]
    s = {"transients": n, "identical": int((transients["result"] == "identical").sum()),
         "differ": int(len(diff)),
         "errors only with fast_search": int((transients["result"] == "error only with fast_search").sum()),
         "errors only in public": int((transients["result"] == "error only in public").sum()),
         "errors in both": int((transients["result"] == "error in both").sum()),
         "by result": transients["result"].value_counts().reindex(CATEGORIES).dropna().astype(int).to_dict()}
    if len(diff):
        s["mean labels differ % (differing)"] = float(diff["labels differ %"].mean())
        s["max labels differ %"] = float(diff["labels differ %"].max())
        sh = diff["max boundary shift (log t)"].dropna()
        s["max boundary shift (log t)"] = float(sh.max()) if len(sh) else float("nan")
        s["different regime sequences"] = int((~diff["same regime sequence"].astype(bool)).sum())
        better = (diff["fast objective"] < diff["public objective"]).sum()
        worse = (diff["fast objective"] > diff["public objective"]).sum()
        s["fast objective lower / higher"] = [int(better), int(worse)]
    if "search path" in ok:
        s["search paths"] = ok["search path"].value_counts().to_dict()
        s["identical by path"] = ok.groupby("search path")["result"].apply(lambda r: f"{(r == 'identical').sum()}/{len(r)}").to_dict()
    return s


def _md_table(df, floatfmt=".2f"):
    if df.empty:
        return "_none_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
                                       for v in r) + " |")
    return "\n".join(lines) + "\n"


def write_summary(out, run_info, timing, totals, equality, transients, agree, edge_rows, fuzz_summary):
    ref_i, cand_i = run_info["implementations"]
    n_eq, n_ok = len(equality), int(equality["equal"].sum()) if len(equality) else 0
    lines = [f"# Hyper-parameter search validation: {'PASS' if run_info['passed'] else 'FAIL'}\n",
             f"Public pta-learn {ref_i['version']} vs repo {cand_i['version']} ({cand_i['search']}), "
             f"{run_info['started']}.\n",
             f"- Repo default vs public: {n_ok}/{n_eq} result checks identical.",
             f"- Edge cases: {sum(r['status'].startswith('ok') for r in edge_rows)}/{len(edge_rows)} as required."]
    if fuzz_summary.get("count"):
        lines.append(f"- Random objective surfaces: {fuzz_summary['ok']}/{fuzz_summary['count']} as required.")
    if agree:
        lines.append(f"- fast_search vs public: {agree['identical']}/{agree['transients']} transients identical, "
                     f"{agree['differ']} differ, {agree['errors only with fast_search']} errors only with fast_search, "
                     f"{agree['errors only in public']} errors only in public.")
        if agree.get("differ"):
            lines.append(f"- Where they differ: {agree['mean labels differ % (differing)']:.1f}% of points relabelled on "
                         f"average (max {agree['max labels differ %']:.1f}%), "
                         f"{agree['different regime sequences']} with another regime sequence, largest boundary move "
                         f"{agree['max boundary shift (log t)']:.2f} log cycles; fast objective lower in "
                         f"{agree['fast objective lower / higher'][0]}, higher in {agree['fast objective lower / higher'][1]}.")
        if agree.get("identical by path"):
            lines.append("- Identical by search path: " + ", ".join(f"{k} {v}" for k, v in agree["identical by path"].items())
                         + ". " + STATE_NOTE)
    if not timing.empty:
        r, c, f = timing["ref_s"].sum(), timing["cand_s"].sum(), timing["fast_s"].sum()
        rs, fs = timing["ref_search_s"].sum(), timing["fast_search_s"].sum()
        lines.append(f"- detect_features time, all groups: public {r:.1f} s, repo default {c:.1f} s, "
                     f"fast_search {f:.1f} s (x{r / f:.2f}).")
        lines.append(f"- Parameter search alone (predict_optimize): {rs:.1f} s → {fs:.1f} s (x{rs / fs:.2f}).")
    lines.append("\n## Totals by scenario\n")
    lines.append(_md_table(totals))
    if agree:
        lines.append("\n## fast_search vs public, by result\n")
        lines.append(_md_table(pd.DataFrame([{"result": k, "transients": v} for k, v in agree["by result"].items()])))
    lines.append("\n## Per group\n")
    lines.append(_md_table(timing))
    diff = transients[transients["result"] != "identical"] if len(transients) else transients
    lines.append("\n## Transients where fast_search differs from public\n")
    cols = [c for c in ("group", "transient", "result", "search path", "labels differ %", "max boundary shift (log t)",
                        "filter change", "window change", "public objective", "fast objective",
                        "public error", "fast_search error") if c in diff.columns]
    lines.append(_md_table(diff[cols] if len(diff) else diff))
    fails = equality[~equality["equal"].astype(bool)] if n_eq else equality
    lines.append("\n## Repo default checks that differ from public\n")
    lines.append(_md_table(fails))
    bad_edges = [r for r in edge_rows if not r["status"].startswith("ok")]
    lines.append("\n## Edge cases not as required\n")
    lines.append(_md_table(pd.DataFrame(bad_edges)))
    (out / "hyperparam_search_validation_summary.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------------------

def _csv_list(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", help="optional inputs: CSV group folders (Time, Pressure, Derivative), "
                                            "folders of such folders, or app datasets with loglog_transients/")
    p.add_argument("--out", help="output folder (default: hyperparam_search_validation/results/<timestamp>)")
    p.add_argument("--reference-version", default="latest", help="public pta-learn version to compare with")
    p.add_argument("--reference-src", help="path to a public pta_learn package folder to use as the reference")
    p.add_argument("--candidate-src", default=str(REPO_ROOT / "pta_learn"), help="pta_learn folder to test")
    p.add_argument("--cache-dir", default="~/.cache/pta-learn-hyperparam-search-validation",
                   help="where the downloaded public wheel goes")
    p.add_argument("--seeds", default="0", help="seeds for the synthetic groups, e.g. 0,1,2 (each adds a full set)")
    p.add_argument("--repeats", type=int, default=1,
                   help="timed runs per group and implementation (alternating order); results come from the first")
    p.add_argument("--max-repeat-seconds", type=float, default=10.0,
                   help="stop repeating a group's timing once public pta-learn has used this many seconds")
    p.add_argument("--synthetic-groups", type=int, default=16, help="slope-profile groups per seed (half stable, half changing)")
    p.add_argument("--per-group", type=int, default=4, help="transients per synthetic group")
    p.add_argument("--models", default="all",
                   help=f"well-test model groups: all, none, or a list of {','.join(synthetic.MODELS)}")
    p.add_argument("--stress", default=",".join(synthetic.STRESS),
                   help=f"stress scenarios (none to skip): {','.join(synthetic.STRESS)}")
    p.add_argument("--stress-sources", type=int, default=3, help="how many groups the stress variants are made from")
    p.add_argument("--deep-groups", type=int, default=6,
                   help="re-run this many groups with deep_search=True (0 to skip)")
    p.add_argument("--stable-pattern-max", type=int, default=8,
                   help="run get_stable_pattern on groups up to this many transients (its search is 2^N)")
    p.add_argument("--fuzz", type=int, default=200, help="random objective surfaces for the new search code (0 to skip)")
    p.add_argument("--no-edge-cases", action="store_true", help="skip named edge cases and random surfaces")
    p.add_argument("--plot-datasets", "--plot-groups", dest="plot_groups", type=int, default=12,
                   help="most groups drawn in the report's detection plots")
    p.add_argument("--quick", action="store_true",
                   help="small run: 4 slope groups of 3, two models, two stress scenarios, 2 deep groups, 40 random surfaces")
    args = p.parse_args(argv)
    if args.quick:
        args.synthetic_groups, args.per_group = 4, 3
        args.models = "radial,sealing_fault" if args.models == "all" else args.models
        args.stress = "late_window,mixed_lengths" if args.stress == ",".join(synthetic.STRESS) else args.stress
        args.stress_sources, args.fuzz, args.deep_groups = 2, 40, 2
    args.seeds = [int(s) for s in _csv_list(args.seeds)] or [0]
    args.models = list(synthetic.MODELS) if args.models == "all" else [] if args.models == "none" else _csv_list(args.models)
    unknown = set(args.models) - set(synthetic.MODELS)
    if unknown:
        p.error(f"unknown models {sorted(unknown)}")
    args.stress = [] if args.stress == "none" else _csv_list(args.stress)
    if set(args.stress) - set(synthetic.STRESS):
        p.error(f"unknown stress scenarios {sorted(set(args.stress) - set(synthetic.STRESS))}")
    return args


def main(argv=None):
    args = parse_args(argv)
    started = datetime.now(timezone.utc)
    out = Path(args.out or HERE / "results" / started.strftime("%Y%m%d-%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / OUTPUT_MARKER).write_text("Output of hyperparam_search_validation/run_validation.py.\n")

    stub_root = Path(tempfile.mkdtemp(prefix="pta_learn_validation_"))
    sys.path.insert(0, str(stub_root))

    candidate_src = Path(args.candidate_src).resolve()
    print("Resolving implementations")
    ref_src, ref_version, ref_origin = resolve_reference(args, candidate_src)
    ref = Implementation("reference", ref_src, ref_version, ref_origin, stub_root)
    git = _git_describe() if REPO_ROOT in candidate_src.parents else None
    cand = Implementation("candidate", candidate_src, _src_version(candidate_src) + (f"+git.{git}" if git else ""),
                          str(candidate_src) + (f" (git {git})" if git else ""), stub_root)
    for impl in (ref, cand):
        print(f"  {impl.label}: {impl.origin}")
    if not cand.has_fast:
        sys.exit("The candidate's detect_features has no fast_search option: nothing to validate.")

    print("Building inputs")
    base = repo_groups() + path_groups(args.paths)
    synth = synthetic_groups(args)
    groups = base + synth + stress_groups(args, base + synth)
    groups += deep_groups(args, base + synth)
    write_inputs(groups, out / "inputs")
    print(f"  {len(groups)} groups, {sum(len(g['frames']) for g in groups)} transients "
          f"(generated ones written to {out / 'inputs'})")

    print("Warm-up (first call in this process)")
    warm = {}
    warm_frames = groups[0]["frames"]
    for impl, fast in ((ref, False), (cand, False), (cand, True)):
        _, dt = detect(impl, warm_frames, False, fast, 0)
        warm[f"{'public' if impl is ref else 'repo'}{' fast_search' if fast else ''}"] = dt
        print(f"  {impl.label}{', fast_search' if fast else ''}: {dt:.2f} s")

    timing_rows, equality_rows, transient_rows, plots = [], [], [], []
    print("\nGroups")
    for i, g in enumerate(groups, 1):
        first = run_group(g, ref, cand, args, timing_rows, equality_rows, transient_rows)
        t = timing_rows[-1]
        ok = all(r["equal"] for r in equality_rows if r["group"] == g["name"])
        mine = [r for r in transient_rows if r["group"] == g["name"]]
        same = sum(r["result"] == "identical" for r in mine)
        print(f"  [{'ok ' if ok else 'FAIL'}] {i:>3}/{len(groups)} {g['name'][:50]:<50} {len(g['frames']):>2} tr  "
              f"public {t['ref_s']:6.2f} s | default {t['cand_s']:6.2f} s | fast {t['fast_s']:6.2f} s "
              f"(x{t['speedup_fast']:.2f}, search x{t['speedup_search']:.2f}) | fast identical {same}/{len(mine)}")
        differing = [r["transient"] - 1 for r in mine if r["result"] != "identical" and "error" not in r["result"]]
        if len(plots) < args.plot_groups:
            if differing:
                pl = plot_payload(g, first, differing[:8])
            elif g["kind"] in ("reference", "real") and len(plots) < 2:
                pl = plot_payload(g, first)
            else:
                pl = None
            if pl:
                plots.append(pl)

    edge_rows, fuzz_summary, fuzz_failures = [], {}, []
    if not args.no_edge_cases:
        print("\nEdge cases")
        edge_rows = edge_cases.run_named(ref, cand, groups[0]["frames"])
        if args.fuzz:
            fuzz_summary, fuzz_failures = edge_cases.run_fuzz(cand, args.fuzz, args.seeds[0])
            print(f"    random objective surfaces: {fuzz_summary['ok']}/{fuzz_summary['count']} as required "
                  f"({fuzz_summary['flat_starts']} flat starts, {fuzz_summary['gp_found_fast_missed']} where public's "
                  f"GP steps found a lower value than the fast search)")
            for r in fuzz_failures[:20]:
                print(f"    [FAIL] {r['case']} {r['description']}: {r['detail']}")
        pd.DataFrame(edge_rows + fuzz_failures).to_csv(out / "edge_cases.csv", index=False)

    timing = pd.DataFrame(timing_rows)
    equality = pd.DataFrame(equality_rows)
    transients = pd.DataFrame(transient_rows)
    totals = timing_totals(timing)
    agree = agreement_summary(transients)
    timing.to_csv(out / "timing.csv", index=False)
    totals.to_csv(out / "timing_totals.csv", index=False)
    equality.to_csv(out / "equality.csv", index=False)
    transients.to_csv(out / "transients.csv", index=False)

    edges_ok = all(r["status"].startswith("ok") for r in edge_rows) and not fuzz_failures
    no_new_errors = not agree or agree["errors only with fast_search"] == 0
    passed = bool(len(equality) and equality["equal"].all()) and edges_ok and no_new_errors
    run_info = {"started": started.isoformat(timespec="seconds"),
                "command": " ".join([Path(sys.argv[0]).name] + (argv if argv is not None else sys.argv[1:])),
                "args": {k: v for k, v in vars(args).items()},
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                                "numba": importlib.metadata.version("numba"),
                                "scikit-learn": importlib.metadata.version("scikit-learn"),
                                "scikit-optimize": importlib.metadata.version("scikit-optimize"),
                                "platform": platform.platform(), "cpu_count": os.cpu_count()},
                "implementations": [ref.info(), cand.info()],
                "warm_up_s": warm,
                "groups": [{k: v for k, v in g.items() if k != "frames"} | {"transients": len(g["frames"])}
                           for g in groups],
                "totals": totals.to_dict(orient="records"),
                "fast_search_agreement": agree,
                "edge_cases": {"named": edge_rows, "fuzz": fuzz_summary, "fuzz_failures": fuzz_failures},
                "passed": passed}
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
    write_summary(out, run_info, timing, totals, equality, transients, agree, edge_rows, fuzz_summary)
    report = report_html.write(out, run_info, groups, timing, totals, equality, transients, agree,
                               edge_rows, fuzz_summary, plots)
    shutil.rmtree(stub_root, ignore_errors=True)

    print("\nTotals (sum of per-group medians):")
    for _, r in totals.iterrows():
        print(f"  {r['kind']:<12} {r['scenario']:<15} {int(r['transients']):>4} tr  public {r['ref_s']:7.1f} s -> "
              f"fast {r['fast_s']:6.1f} s (x{r['speedup_fast']:.2f}; search x{r['speedup_search']:.2f})")
    if agree:
        print(f"\nfast_search vs public: {agree['identical']}/{agree['transients']} transients identical; "
              + ", ".join(f"{v} {k}" for k, v in agree["by result"].items() if k != "identical"))
    print(f"\n{'PASS' if passed else 'FAIL'}: {int(equality['equal'].sum()) if len(equality) else 0}/{len(equality)} "
          f"default result checks identical, {sum(r['status'].startswith('ok') for r in edge_rows)}/{len(edge_rows)} "
          f"edge cases and {fuzz_summary.get('ok', 0)}/{fuzz_summary.get('count', 0)} random surfaces as required, "
          f"{agree.get('errors only with fast_search', 0)} new errors with fast_search.")
    print(f"Report: {report}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
