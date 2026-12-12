#!/usr/bin/env python
"""
Validate pta-learn's faster import and leak-free plotting against public pta-learn.

The repository defers scikit-learn, scikit-optimize, matplotlib, plotly, kneebow and parts of SciPy until
first use, and releases its previous figure from pyplot when it draws a new one under a non-interactive
backend. This script runs public pta-learn (latest PyPI release by default) and this repository side by side
and checks:

* import time in fresh Python processes (many repeats) and which heavy libraries ``import pta_learn`` loads;
* time to the first result of the main entry points in a fresh process (import + first call);
* memory and figures held by pyplot over a long batch run (fresh process per implementation);
* identical numeric results and figures (artists and rendered pixels) on the repository's reference data,
  optional local data (CSV transients or app datasets), synthetic transients and pressure/rate histories,
  and stress variants: PTAClassifier, PatternRecognition, ti_workflow, TPMR, compute_scores, ti_misc plots;
* edge cases and random inputs (edge_cases.py), including what a user can still reach through pyplot.

Writes import_plots_validation_report.html, import_plots_validation_summary.md, CSV tables and run_info.json; see README.md. Exit code 0 when every check
passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import gc
import hashlib
import importlib
import importlib.metadata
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
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path("~/.cache/pta-learn-import-plots-validation/numba").expanduser()))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import edge_cases  # noqa: E402
import report_html  # noqa: E402
import synthetic  # noqa: E402

COLUMNS = ["Time", "Pressure", "Derivative"]
OUTPUT_MARKER = "IMPORT_PLOTS_VALIDATION_OUTPUT"
HEAVY = ("sklearn", "skopt", "matplotlib", "matplotlib.pyplot", "plotly", "kneebow", "scipy.signal",
         "scipy.stats", "scipy.interpolate", "numba")
DEFERRED = ("sklearn", "skopt", "matplotlib", "plotly", "kneebow", "scipy.signal", "scipy.stats",
            "scipy.interpolate")


# ----------------------------------------------------------------------------------------
# Loading the two pta-learn implementations side by side
# ----------------------------------------------------------------------------------------

class Implementation:
    """One pta-learn source tree imported as ``_pta_learn_<role>``, with its own ``__init__``.

    A stub package in ``stub_root`` points its ``__path__`` at the source folder and runs the real
    ``pta_learn/__init__.py`` (this change is about what that import does), so both trees load in one
    process. ``site`` is a folder where ``import pta_learn`` finds this tree, for fresh processes.
    """

    def __init__(self, role, src, version, origin, stub_root):
        self.role = role
        self.src = Path(src).resolve()
        self.version = version
        self.origin = origin
        self.alias = f"_pta_learn_{role}"
        pkg = Path(stub_root) / self.alias
        pkg.mkdir(parents=True, exist_ok=True)
        init = self.src / "__init__.py"
        (pkg / "__init__.py").write_text(
            f"__path__[:] = [{str(self.src)!r}]\n"
            f"exec(compile(open({str(init)!r}, encoding='utf-8').read(), {str(init)!r}, 'exec'))\n",
            encoding="utf-8")
        self.site = self.src.parent
        if self.src.name != "pta_learn":           # e.g. --candidate-src some/other_name: link it as pta_learn
            self.site = Path(stub_root) / f"site_{role}"
            self.site.mkdir(exist_ok=True)
            shutil.copytree(self.src, self.site / "pta_learn", dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__"))
        self.pkg = importlib.import_module(self.alias)
        mod = lambda m: importlib.import_module(f"{self.alias}.{m}")  # noqa: E731
        self.fe, self.pr, self.tpmr, self.lmir = mod("feature_extraction"), mod("pattern_recognition"), \
            mod("tpmr"), mod("lmir")
        self.tqs, self.ti_misc, self.tiw = mod("transient_quality_scores"), mod("ti_misc"), mod("ti_workflow")
        self.lazy = mod("_lazy") if (self.src / "_lazy.py").is_file() else None
        h = hashlib.sha256()
        for f in sorted(self.src.glob("*.py")):
            h.update(f.name.encode() + f.read_bytes())
        self.sha256 = h.hexdigest()
        self.kind = "deferred imports + figure release" if self.lazy else "eager imports"
        self.short = "public" if role == "reference" else "repo"
        self.label = f"{self.short} pta-learn {version} ({self.kind})"

    def info(self):
        return {"role": self.role, "version": self.version, "origin": self.origin, "src": str(self.src),
                "imports": self.kind, "sha256 (pta_learn/*.py)": self.sha256}


def _src_version(src):
    pyproject = Path(src).parent / "pyproject.toml"
    if pyproject.is_file():
        for line in pyproject.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("version"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    for dist_info in Path(src).parent.glob("pta_learn-*.dist-info"):
        return dist_info.name[len("pta_learn-"):-len(".dist-info")]
    if Path(src).parent.name.startswith("pta-learn-"):          # this script's own download cache
        return Path(src).parent.name[len("pta-learn-"):]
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
# Inputs: groups of transients (Time, Pressure, Derivative) and pressure/rate histories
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


def group(name, kind, scenario, frames, description="", expected="", source="", manifest=None):
    return {"name": name, "kind": kind, "scenario": scenario, "frames": frames, "description": description,
            "expected": expected, "source": source, "manifest": manifest or []}


def history_case(name, kind, scenario, pressure, rate, description="", source=""):
    return {"name": name, "kind": kind, "scenario": scenario, "pressure": pressure, "rate": rate,
            "description": description, "source": source, "points": len(pressure)}


def repo_groups():
    out = []
    for case, expected in (("Stable_Pattern", "stable pattern"), ("Changing_Pattern", "changing pattern")):
        files = sorted((REPO_ROOT / "data").glob(f"{case}_loglog_transient*.csv"))
        if files:
            out.append(group(f"repo_{case}", "reference", "original", [_as_transient(pd.read_csv(f), f) for f in files],
                             f"data/{case}_loglog_transient*.csv from the repository", expected,
                             ", ".join(f"data/{f.name}" for f in files)))
    return out


def _csv_series(path, column):
    df = pd.read_csv(path, index_col=0)
    return pd.Series(df[column].to_numpy(float), index=pd.to_datetime(df["Timestamp"]), name=column)


def repo_histories():
    p, r = REPO_ROOT / "data" / "ti_p.csv", REPO_ROOT / "data" / "ti_r.csv"
    if not (p.is_file() and r.is_file()):
        return []
    return [history_case("repo_ti", "reference", "original", _csv_series(p, "Pressure"), _csv_series(r, "Rate"),
                         "data/ti_p.csv and data/ti_r.csv from the repository", "data/ti_p.csv, data/ti_r.csv")]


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


def _pick_file(aw, preferred, pattern):
    if (aw / preferred).is_file():
        return aw / preferred
    matches = sorted(aw.glob(pattern))
    return matches[0] if len(matches) == 1 else None


def _app_dataset_history(aw):
    """<dataset>/_aw/<well>_BHP.pkl and <well>_RATE.pkl (names from state.json, as in the Bourdet suite)."""
    desc = {}
    if (aw / "state.json").is_file():
        state = json.loads((aw / "state.json").read_text(encoding="utf-8"))
        desc = state.get("store", {}).get("ti_store", {}).get("description", {}) or {}
    well = desc.get("well") or "WELL"
    bhp = _pick_file(aw, f"{well}_{desc.get('pressure label', 'BHP')}.pkl", "*_BHP.pkl")
    rate = _pick_file(aw, f"{well}_{desc.get('rate label', 'RATE')}.pkl", "*_RATE.pkl")
    if bhp is None or rate is None:
        return None
    p, q = safe_read_pickle(bhp), safe_read_pickle(rate)
    p = p.iloc[:, 0] if isinstance(p, pd.DataFrame) else p
    q = q.iloc[:, 0] if isinstance(q, pd.DataFrame) else q
    name = aw.parent.name if aw.name == "_aw" else aw.name
    return history_case(f"data_{name}", "real", "original", p.astype(float), q.astype(float),
                        f"app dataset {name}: {bhp.name}, {rate.name}", str(aw))


def path_inputs(paths):
    """CSV transient groups, app datasets (loglog transients and/or BHP/RATE histories)."""
    groups, histories = [], []
    for p in map(Path, paths):
        if not p.exists():
            sys.exit(f"Not found: {p}")
        if p.is_file() and p.suffix == ".csv":
            groups.append(group(f"data_{p.stem}", "real", "original", [_as_transient(pd.read_csv(p), p)], str(p), "", str(p)))
            continue
        aws = ([p] if (p / "loglog_transients").is_dir() or (p / "state.json").is_file() else []) + \
              [a for a in sorted({x.parent for x in p.rglob("state.json")} | {x.parent for x in p.rglob("loglog_transients")})
               if a != p]
        aws = [a for a in aws if not any((parent / OUTPUT_MARKER).exists() for parent in [a, *a.parents])]
        if aws:
            for a in aws:
                if (a / "loglog_transients").is_dir():
                    g = _app_dataset_group(a)
                    if g["frames"]:
                        groups.append(g)
                h = _app_dataset_history(a)
                if h is not None:
                    histories.append(h)
            continue
        csvs = sorted(p.glob("*.csv"))
        if csvs:
            frames = [_as_transient(pd.read_csv(f), f) for f in csvs if f.name != "manifest.csv"]
            groups.append(group(f"data_{p.name}", "real", "original", frames, f"CSV folder {p}", "", str(p)))
            continue
        for sub in sorted(d for d in p.iterdir() if d.is_dir()):
            csvs = [f for f in sorted(sub.glob("*.csv")) if f.name != "manifest.csv"]
            if csvs:
                groups.append(group(f"data_{p.name}_{sub.name}", "real", "original",
                                    [_as_transient(pd.read_csv(f), f) for f in csvs], f"CSV folder {sub}", "", str(sub)))
    for g in groups:
        if not g["frames"]:
            sys.exit(f"{g['source']}: no transients found")
    return groups, histories


def synthetic_groups(args):
    out = []
    if args.synthetic_groups:
        for name, desc, exp, frames, rows in synthetic.slope_groups(args.synthetic_groups, args.per_group, args.seed):
            out.append(group(name, "synthetic", "slopes", frames, desc, exp, "synthetic.slope_groups", rows))
    if args.models:
        for name, desc, exp, frames, rows in synthetic.model_groups(args.models, args.per_group, args.seed):
            out.append(group(name, "synthetic", "models", frames, desc, exp, "synthetic.model_groups", rows))
    return out


def stress_groups(args, base):
    if not args.stress:
        return []
    sources = [(g["name"], g["frames"]) for g in base[:args.stress_sources]]
    return [group(name, "stress", name.split("__")[0].replace("stress_", ""), frames, desc, exp,
                  name.split("__", 1)[1], rows)
            for name, desc, exp, frames, rows in synthetic.stress_groups(sources, args.stress, args.seed)]


def synthetic_histories(args):
    out = []
    for k, kind in enumerate(args.histories):
        p, q, desc = synthetic.history(kind, args.seed + 300 + k)
        out.append(history_case(f"history_{kind}", "stress" if kind == "dense" else "synthetic", kind, p, q, desc,
                                "synthetic.history"))
    return out


def write_inputs(groups, histories, dest):
    """Generated inputs as files, reusable as inputs: CSV transient folders and app-style BHP/RATE pickles."""
    for g in groups:
        if g["kind"] not in ("synthetic", "stress"):
            continue
        d = dest / g["name"]
        d.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(g["frames"], 1):
            f.to_csv(d / f"transient_{k:02d}.csv", index=False)
        if g["manifest"]:
            pd.DataFrame(g["manifest"]).to_csv(d / "manifest.csv", index=False)
    for h in histories:
        if h["kind"] in ("synthetic", "stress"):
            aw = dest / h["name"] / "_aw"
            aw.mkdir(parents=True, exist_ok=True)
            h["pressure"].to_pickle(aw / "WELL_BHP.pkl")
            h["rate"].to_pickle(aw / "WELL_RATE.pkl")


# ----------------------------------------------------------------------------------------
# Running the workflows (in this process, warm)
# ----------------------------------------------------------------------------------------

def _close_all():
    import matplotlib.pyplot as plt
    plt.close("all")


def pattern_workflow(impl, frames, stable_max):
    """detect_features (+ get_stable_pattern for small groups). Returns (raw objects, seconds)."""
    pr = impl.pr.PatternRecognition()
    pr.fit([f.copy() for f in frames])
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()) as buf:
        warnings.simplefilter("ignore")
        gc.collect()
        t0 = time.perf_counter()
        exc = None
        try:
            pr.detect_features()
            if len(frames) <= stable_max:
                pr.pattern_fig = pr.get_stable_pattern()
        except Exception as e:  # noqa: BLE001 - compared like any result
            exc = e
        dt = time.perf_counter() - t0
    return (pr, exc, buf.getvalue()), dt


def pattern_result(raw):
    pr, exc, text = raw
    if exc is not None:
        return None, exc, text
    res = {"output": pr.output, "distance": pr.distance, "params": pr.params,
           "figures": [edge_cases.figure_signature(f) for f in pr.figures]}
    if hasattr(pr, "pattern_fig"):
        res["stable pattern"] = {"recognized": pr.pattern_recognized, "intervals": pr.stable_pattern_intervals,
                                 "confidence": dict(pr.confidence)}
        res["pattern figure"] = edge_cases.figure_signature(pr.pattern_fig)
        c, e, _ = edge_cases.run(pr.get_correlation_plot)
        res["correlation plot"] = edge_cases.plotly_signature(c) if e is None else f"raises {type(e).__name__}"
    return res, None, text


def frames_of(h, impl):
    to_p, to_q = impl.ti_misc.to_dataframe, impl.ti_misc.to_dataframe_rate
    return to_p(h["pressure"].copy()), to_q(h["rate"].copy())


def ti_workflow_run(impl, h, interval):
    """ti_workflow, TPMR and compute_scores on one pressure/rate history. Returns (raw, seconds)."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()) as buf:
        warnings.simplefilter("ignore")
        df_p, df_q = frames_of(h, impl)
        gc.collect()
        t0 = time.perf_counter()
        res, exc = {}, None
        try:
            res["ti_workflow"] = impl.tiw.ti_workflow(df_p, df_q, p=None, interval_shutin=interval,
                                                      interval_injection=interval)
            res["TPMR"] = impl.tpmr.TPMR(df_p, p=None, interval_shutin=interval)
            shut, flow = res["ti_workflow"][0], res["ti_workflow"][1]
            transients = pd.concat([shut, flow]).sort_values("start/hr").reset_index(drop=True)
            rate_1h = h["rate"].resample("1h").mean().interpolate()
            p_5m = h["pressure"].resample("5min").mean().interpolate()
            res["compute_scores"] = impl.tqs.compute_scores(transients, rate_1h, p_5m) if len(transients) else None
        except Exception as e:  # noqa: BLE001
            exc = e
        dt = time.perf_counter() - t0
    return (res, exc, buf.getvalue()), dt


def ti_plots(impl, h, res):
    """ti_misc.plot_whole / plot_target (they set rcParams and call plt.show(); isolated in rc_context)."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    out = {}
    df_p, df_q = frames_of(h, impl)
    calls = [("plot_whole", lambda: impl.ti_misc.plot_whole(df_p, df_q))]
    if res and "ti_workflow" in res:
        calls.append(("plot_target", lambda: impl.ti_misc.plot_target(df_p, df_q, res["ti_workflow"][0],
                                                                       res["ti_workflow"][1])))
    for name, fn in calls:
        with mpl.rc_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _close_all()
            r, e, _ = edge_cases.run(fn)
            out[name] = edge_cases.figure_signature(plt.gcf()) if e is None and plt.get_fignums() \
                else (f"raises {type(e).__name__}" if e else None)
            _close_all()
    return out


def compare_named(ref_out, cand_out, checks):
    (ra, ea, pa), (rb, eb, pb) = ref_out, cand_out
    if ea is not None or eb is not None:
        same = ea is not None and eb is not None and type(ea) is type(eb)
        detail = f"public raised {type(ea).__name__ if ea else '-'} / repo raised {type(eb).__name__ if eb else '-'}"
        return [{"check": c, "equal": same, "detail": detail} for c in checks]
    same_text = edge_cases.printed(pa) == edge_cases.printed(pb)
    rows = [{"check": "printed text", "equal": same_text, "detail": "identical" if same_text else "differs"}]
    for c in checks:
        if c not in ra and c not in rb:
            continue
        ok, detail = edge_cases.same_value(ra.get(c), rb.get(c))
        rows.append({"check": c, "equal": ok, "detail": "identical" if ok else detail})
    return rows


def _timed_pair(fn_ref, fn_cand, repeats):
    """Alternating runs; results from the first run of each."""
    first, times = {}, {"ref": [], "cand": []}
    for r in range(repeats):
        order = [("ref", fn_ref), ("cand", fn_cand)]
        if r % 2:
            order.reverse()
        for key, fn in order:
            raw, dt = fn()
            times[key].append(dt)
            first.setdefault(key, raw)
            if key not in first or first[key] is not raw:
                _close_all()
    return first, {k: float(np.median(v)) for k, v in times.items()}, {k: float(np.min(v)) for k, v in times.items()}


def run_group(g, ref, cand, args, timing_rows, equality_rows):
    frames = g["frames"]
    first, med, best = _timed_pair(lambda: pattern_workflow(ref, frames, args.stable_pattern_max),
                                   lambda: pattern_workflow(cand, frames, args.stable_pattern_max), args.repeats)
    a, b = pattern_result(first["ref"]), pattern_result(first["cand"])
    figs = [getattr(first[k][0], "pattern_fig", None) for k in ("ref", "cand")]
    pngs = [base64.b64encode(edge_cases.png_bytes(f)).decode() if f is not None else None for f in figs]
    _close_all()
    base = {"input": g["name"], "workflow": "PatternRecognition", "kind": g["kind"], "scenario": g["scenario"]}
    checks = ("output", "distance", "params", "figures", "stable pattern", "pattern figure", "correlation plot")
    for row in compare_named(a, b, checks):
        equality_rows.append({**base, **row})
    timing_rows.append({**base, "size": f"{len(frames)} transients", "n_points": int(sum(len(f) for f in frames)),
                        "ref_s": med["ref"], "cand_s": med["cand"], "ref_best_s": best["ref"], "cand_best_s": best["cand"],
                        "speedup": med["ref"] / med["cand"], "saved_s": med["ref"] - med["cand"]})
    return a, b, pngs


def run_history(h, ref, cand, args, timing_rows, equality_rows):
    first, med, best = _timed_pair(lambda: ti_workflow_run(ref, h, args.interval),
                                   lambda: ti_workflow_run(cand, h, args.interval), args.repeats)
    a, b = first["ref"], first["cand"]
    base = {"input": h["name"], "workflow": "ti_workflow + TPMR + compute_scores", "kind": h["kind"],
            "scenario": h["scenario"]}
    rows = compare_named(a, b, ("ti_workflow", "TPMR", "compute_scores"))
    if h["points"] <= args.plot_points_max:
        pa, pb = ti_plots(ref, h, a[0]), ti_plots(cand, h, b[0])
        for k in pa:
            ok, det = edge_cases.same_value(pa[k], pb.get(k))
            rows.append({"check": f"ti_misc.{k}", "equal": ok, "detail": "identical" if ok else det})
    for row in rows:
        equality_rows.append({**base, **row})
    timing_rows.append({**base, "size": f"{h['points']:,} samples", "n_points": int(h["points"]),
                        "ref_s": med["ref"], "cand_s": med["cand"], "ref_best_s": best["ref"], "cand_best_s": best["cand"],
                        "speedup": med["ref"] / med["cand"], "saved_s": med["ref"] - med["cand"]})


def lmir_check(ref, cand, equality_rows):
    path = REPO_ROOT / "data" / "lmir_p.csv"
    if not path.is_file():
        return
    df = pd.read_csv(path, index_col=0)
    a = edge_cases.run(lambda: ref.lmir.LMIR(df.copy()))
    b = edge_cases.run(lambda: cand.lmir.LMIR(df.copy()))
    for row in compare_named(((a[0] and {"LMIR": a[0]}) if a[1] is None else None, a[1], a[2]),
                             ((b[0] and {"LMIR": b[0]}) if b[1] is None else None, b[1], b[2]), ("LMIR",)):
        equality_rows.append({"input": "repo_lmir", "workflow": "LMIR", "kind": "reference", "scenario": "original",
                              **row})


# ----------------------------------------------------------------------------------------
# Fresh processes: import time, time to first result, memory over a batch run
# ----------------------------------------------------------------------------------------

_RSS = r"""
def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        pass
    try:
        with open("/proc/self/statm") as f:
            import os
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except Exception:
        return None
"""

IMPORT_SCRIPT = _RSS + r"""
import json, sys, time
t0 = time.perf_counter()
import pta_learn
t1 = time.perf_counter()
print(json.dumps({"import_s": t1 - t0, "rss_mb": rss_mb(), "file": pta_learn.__file__,
                  "loaded": [m for m in json.loads(sys.argv[1]) if m in sys.modules]}))
"""

FIRST_USE = {
    "PTAClassifier: fit, predict, plot": r"""
clf = pta_learn.PTAClassifier(); clf.fit(pd.read_csv(FILES[0]).values); clf.predict(); clf.plot()
""",
    "PatternRecognition: detect_features + get_stable_pattern (3 transients)": r"""
pr = pta_learn.PatternRecognition(); pr.fit([pd.read_csv(f) for f in FILES[:3]]); pr.detect_features()
pr.get_stable_pattern()
""",
    "ti_workflow + TPMR + compute_scores": r"""
from pta_learn.ti_misc import to_dataframe, to_dataframe_rate
p = pd.read_csv(FILES[3], index_col=0); r = pd.read_csv(FILES[4], index_col=0)
ps = pd.Series(p.Pressure.values, index=pd.to_datetime(p.Timestamp)); rs = pd.Series(r.Rate.values, index=pd.to_datetime(r.Timestamp))
b, q = to_dataframe(ps), to_dataframe_rate(rs)
out = pta_learn.ti_workflow(b, q, p=None, interval_shutin=5, interval_injection=5)
pta_learn.TPMR(b, p=None, interval_shutin=5)
tr = pd.concat([out[0], out[1]]).sort_values("start/hr").reset_index(drop=True)
pta_learn.compute_scores(tr, rs.resample("1h").mean().interpolate(), ps.resample("5min").mean().interpolate())
""",
}

FIRST_USE_SCRIPT = r"""
import json, sys, time, warnings, contextlib, io
warnings.filterwarnings("ignore")
FILES = json.loads(sys.argv[1])
t0 = time.perf_counter()
import pta_learn
t1 = time.perf_counter()
import pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    t2 = time.perf_counter()
    exec(sys.argv[2])
    t3 = time.perf_counter()
print(json.dumps({"import_s": t1 - t0, "first_call_s": t3 - t2, "total_s": t3 - t0}))
"""

BATCH_SCRIPT = _RSS + r"""
import gc, json, sys, time, warnings, contextlib, io
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pta_learn
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
FILES, n_plots, n_runs, every = json.loads(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
frames = [pd.read_csv(f) for f in FILES]
clfs = []
for f in frames:
    c = pta_learn.PTAClassifier(); c.fit(f.values); c.predict(); clfs.append(c)
plt.close("all"); gc.collect()
def sample(phase, i):
    gc.collect()
    live = sum(isinstance(o, Figure) for o in gc.get_objects())
    return {"phase": phase, "iteration": i, "rss_mb": rss_mb(), "pyplot_figures": len(plt.get_fignums()),
            "live_figures": live, "t": time.perf_counter() - T0}
T0 = time.perf_counter()
rows = [sample("plots", 0)]
for i in range(1, n_plots + 1):
    clfs[i % len(clfs)].plot(industry_chart=bool(i % 2))
    if i % every == 0 or i == n_plots:
        rows.append(sample("plots", i))
plot_s = time.perf_counter() - T0
rows.append(sample("workflow", 0))
T1 = time.perf_counter()
for i in range(1, n_runs + 1):
    pr = pta_learn.PatternRecognition(); pr.fit([f.copy() for f in frames])
    with contextlib.redirect_stdout(io.StringIO()):
        pr.detect_features(); pr.get_stable_pattern()
    del pr
    rows.append(sample("workflow", i))
print(json.dumps({"rows": rows, "plot_s": plot_s, "workflow_s": time.perf_counter() - T1}))
"""


def _fresh_env(site):
    env = dict(os.environ, PYTHONPATH=str(site), MPLBACKEND="Agg", PYTHONWARNINGS="ignore")
    env.pop("NUMBA_CACHE_DIR", None)              # fresh processes import as pta_learn: numba's normal cache
    return env


def _run_fresh(impl, script, args_, workdir):
    r = subprocess.run([sys.executable, "-c", script, *args_], capture_output=True, text=True,
                       env=_fresh_env(impl.site), cwd=workdir)
    if r.returncode != 0:
        raise RuntimeError(f"{impl.label}: {r.stderr.strip()[-400:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def import_timing(impls, runs, workdir, log=print):
    """Median over fresh interpreters, alternating; two untimed runs each first (bytecode, caches)."""
    samples = {i.short: [] for i in impls}
    for impl in impls:
        for _ in range(2):
            out = _run_fresh(impl, IMPORT_SCRIPT, [json.dumps(HEAVY)], workdir)
        if Path(out["file"]).resolve().parent != impl.src:
            raise RuntimeError(f"fresh process imported {out['file']}, expected {impl.src}")
    for k in range(runs):
        for impl in (impls if k % 2 == 0 else impls[::-1]):
            samples[impl.short].append(_run_fresh(impl, IMPORT_SCRIPT, [json.dumps(HEAVY)], workdir))
    rows, raw = [], []
    for impl in impls:
        s = pd.DataFrame(samples[impl.short])
        raw += [{"implementation": impl.short, "run": i + 1, "import_s": v} for i, v in enumerate(s["import_s"])]
        rows.append({"implementation": impl.label, "who": impl.short, "runs": len(s),
                     "import_s": float(s["import_s"].median()), "p10_s": float(s["import_s"].quantile(0.1)),
                     "p90_s": float(s["import_s"].quantile(0.9)), "min_s": float(s["import_s"].min()),
                     "rss_after_import_mb": float(s["rss_mb"].median()) if s["rss_mb"].notna().any() else float("nan"),
                     "heavy modules loaded": ", ".join(m for m in s["loaded"].iloc[0] if m != "numba") or "none"})
        log(f"  {impl.label}: import {rows[-1]['import_s'] * 1e3:.0f} ms (p10 {rows[-1]['p10_s'] * 1e3:.0f}, "
            f"p90 {rows[-1]['p90_s'] * 1e3:.0f}); loads {rows[-1]['heavy modules loaded']}")
    return rows, raw


def first_use_timing(impls, runs, files, workdir, log=print):
    rows = []
    for name, code in FIRST_USE.items():
        res = {i.short: [] for i in impls}
        for impl in impls:                        # warm-up: numba cache, bytecode
            _run_fresh(impl, FIRST_USE_SCRIPT, [json.dumps(list(map(str, files))), code], workdir)
        for k in range(runs):
            for impl in (impls if k % 2 == 0 else impls[::-1]):
                res[impl.short].append(_run_fresh(impl, FIRST_USE_SCRIPT, [json.dumps(list(map(str, files))), code],
                                                  workdir))
        for impl in impls:
            s = pd.DataFrame(res[impl.short])
            rows.append({"entry point": name, "implementation": impl.short, "runs": len(s),
                         "import_s": float(s["import_s"].median()), "first_call_s": float(s["first_call_s"].median()),
                         "total_s": float(s["total_s"].median())})
        a, b = rows[-2], rows[-1]
        log(f"  {name}: {a['total_s']:.2f} s -> {b['total_s']:.2f} s (import {a['import_s']:.2f} -> {b['import_s']:.2f})")
    return rows


def batch_memory(impls, files, n_plots, n_runs, workdir, log=print):
    rows, summary = [], []
    every = max(1, n_plots // 30)
    for impl in impls:
        out = _run_fresh(impl, BATCH_SCRIPT, [json.dumps(list(map(str, files))), str(n_plots), str(n_runs), str(every)],
                         workdir)
        r = pd.DataFrame(out["rows"]).assign(implementation=impl.short)
        rows.append(r)
        p, w = r[r.phase == "plots"], r[r.phase == "workflow"]
        s = {"implementation": impl.label, "who": impl.short, "plots": n_plots, "runs": n_runs,
             "pyplot_figures_after_plots": int(p["pyplot_figures"].iloc[-1]),
             "live_figures_after_plots": int(p["live_figures"].iloc[-1]),
             "rss_growth_plots_mb": float(p["rss_mb"].iloc[-1] - p["rss_mb"].iloc[0]) if p["rss_mb"].notna().all() else float("nan"),
             "pyplot_figures_after_runs": int(w["pyplot_figures"].iloc[-1]),
             "rss_growth_runs_mb": float(w["rss_mb"].iloc[-1] - w["rss_mb"].iloc[0]) if w["rss_mb"].notna().all() else float("nan"),
             "plot_time_ms": out["plot_s"] / max(n_plots, 1) * 1e3, "run_time_s": out["workflow_s"] / max(n_runs, 1)}
        summary.append(s)
        log(f"  {impl.label}: after {n_plots} plots pyplot holds {s['pyplot_figures_after_plots']} figures, "
            f"RSS +{s['rss_growth_plots_mb']:.0f} MB; after {n_runs} PatternRecognition runs another "
            f"{s['pyplot_figures_after_runs']} figures, RSS +{s['rss_growth_runs_mb']:.0f} MB")
    return pd.concat(rows, ignore_index=True), summary


# ----------------------------------------------------------------------------------------
# Text report
# ----------------------------------------------------------------------------------------

def timing_totals(timing):
    if timing.empty:
        return timing
    t = timing.groupby(["workflow", "kind", "scenario"], sort=False).agg(
        inputs=("input", "size"), n_points=("n_points", "sum"), ref_s=("ref_s", "sum"),
        cand_s=("cand_s", "sum")).reset_index()
    t["speedup"] = t["ref_s"] / t["cand_s"]
    t["saved_s"] = t["ref_s"] - t["cand_s"]
    return t


def _md_table(df, floatfmt=".3f"):
    if df is None or len(df) == 0:
        return "_none_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
                                       for v in r) + " |")
    return "\n".join(lines) + "\n"


def write_summary(out, run_info, imports, first_use, batch, timing, totals, equality, edge_rows, fuzz_summary):
    ref_i, cand_i = run_info["implementations"]
    n_eq, n_ok = len(equality), int(equality["equal"].sum()) if len(equality) else 0
    lines = [f"# import and plotting validation: {'PASS' if run_info['passed'] else 'FAIL'}\n",
             f"Public pta-learn {ref_i['version']} ({ref_i['imports']}) vs repo {cand_i['version']} "
             f"({cand_i['imports']}), {run_info['started']}.\n"]
    if imports:
        a, b = imports
        lines.append(f"- `import pta_learn`, fresh process: {a['import_s'] * 1e3:.0f} ms → {b['import_s'] * 1e3:.0f} ms "
                     f"(x{a['import_s'] / b['import_s']:.2f}, median of {b['runs']} runs). Loaded at import: public "
                     f"{a['heavy modules loaded']}; repo {b['heavy modules loaded']}. Memory after import "
                     f"{a['rss_after_import_mb']:.0f} MB → {b['rss_after_import_mb']:.0f} MB.")
    if batch:
        a, b = batch
        lines.append(f"- Batch run (Agg backend): after {a['plots']} plots pyplot holds {a['pyplot_figures_after_plots']} "
                     f"→ {b['pyplot_figures_after_plots']} figures, memory growth {a['rss_growth_plots_mb']:.0f} MB → "
                     f"{b['rss_growth_plots_mb']:.0f} MB; {a['runs']} PatternRecognition runs: "
                     f"{a['rss_growth_runs_mb']:.0f} MB → {b['rss_growth_runs_mb']:.0f} MB; time per plot "
                     f"{a['plot_time_ms']:.0f} ms → {b['plot_time_ms']:.0f} ms.")
    lines.append(f"- Result checks: {n_ok}/{n_eq} identical.")
    lines.append(f"- Edge cases: {sum(r['status'].startswith('identical') for r in edge_rows)}/{len(edge_rows)} identical"
                 f", {sum(r['status'] == edge_cases.INTENDED for r in edge_rows)} intended difference(s).")
    if fuzz_summary.get("count"):
        lines.append(f"- Random inputs: {fuzz_summary['identical']}/{fuzz_summary['count']} identical.")
    if not timing.empty:
        r, c = timing["ref_s"].sum(), timing["cand_s"].sum()
        lines.append(f"- Workflow time in a warm process (unchanged code paths): {r:.1f} s → {c:.1f} s (x{r / c:.2f}).")
    lines.append("\n## Import time (fresh processes)\n")
    lines.append(_md_table(pd.DataFrame(imports).drop(columns=["who"], errors="ignore")))
    lines.append("\n## Time to first result (fresh process: import + first call)\n")
    lines.append(_md_table(pd.DataFrame(first_use)))
    lines.append("\n## Batch run memory\n")
    lines.append(_md_table(pd.DataFrame(batch).drop(columns=["who"], errors="ignore")))
    lines.append("\n## Workflow time by scenario (warm process)\n")
    lines.append(_md_table(totals))
    fails = equality[~equality["equal"].astype(bool)] if n_eq else equality
    lines.append("\n## Result checks that differ\n")
    lines.append(_md_table(fails))
    other = [r for r in edge_rows if not r["status"].startswith("identical")]
    lines.append("\n## Edge cases that are not identical\n")
    lines.append(_md_table(pd.DataFrame(other)))
    (out / "import_plots_validation_summary.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------------------

def _csv_list(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", help="optional inputs: CSV group folders (Time, Pressure, Derivative), "
                                            "folders of such folders, or app datasets (_aw with loglog_transients/ "
                                            "and/or <well>_BHP.pkl + <well>_RATE.pkl)")
    p.add_argument("--out", help="output folder (default: import_plots_validation/results/<timestamp>)")
    p.add_argument("--reference-version", default="latest", help="public pta-learn version to compare with")
    p.add_argument("--reference-src", help="path to a public pta_learn package folder to use as the reference")
    p.add_argument("--candidate-src", default=str(REPO_ROOT / "pta_learn"), help="pta_learn folder to test")
    p.add_argument("--cache-dir", default="~/.cache/pta-learn-import-plots-validation",
                   help="where the downloaded public wheel goes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1,
                   help="timed runs per input and implementation (alternating order); results come from the first")
    p.add_argument("--import-runs", type=int, default=30, help="fresh-process import timings per implementation")
    p.add_argument("--cold-runs", type=int, default=5,
                   help="fresh-process first-result timings per entry point and implementation (0 to skip)")
    p.add_argument("--batch-plots", type=int, default=400, help="plots in the batch memory run (0 to skip the batch)")
    p.add_argument("--batch-runs", type=int, default=8, help="PatternRecognition runs in the batch memory run")
    p.add_argument("--synthetic-groups", type=int, default=6, help="slope-profile groups (half stable, half changing)")
    p.add_argument("--per-group", type=int, default=3, help="transients per synthetic group")
    p.add_argument("--models", default="all",
                   help=f"well-test model groups: all, none, or a list of {','.join(synthetic.MODELS)}")
    p.add_argument("--stress", default="noisy,dense,late_window,many",
                   help=f"stress scenarios for transient groups (none to skip): {','.join(synthetic.STRESS)}")
    p.add_argument("--stress-sources", type=int, default=2, help="how many groups the stress variants are made from")
    p.add_argument("--histories", default=",".join(synthetic.HISTORIES),
                   help=f"synthetic pressure/rate histories (none to skip): {','.join(synthetic.HISTORIES)}")
    p.add_argument("--interval", type=float, default=5.0, help="interval_shutin / interval_injection for ti_workflow")
    p.add_argument("--stable-pattern-max", type=int, default=8,
                   help="run get_stable_pattern on groups up to this many transients (its search is 2^N)")
    p.add_argument("--plot-points-max", type=int, default=60000,
                   help="compare ti_misc plots for histories up to this many samples")
    p.add_argument("--fuzz", type=int, default=200, help="random edge-case inputs (0 to skip)")
    p.add_argument("--no-edge-cases", action="store_true", help="skip named edge cases and random inputs")
    p.add_argument("--plot-groups", type=int, default=3, help="example figures shown side by side in the report")
    p.add_argument("--quick", action="store_true",
                   help="small run: fewer synthetic inputs, 10 import runs, short batch, 60 random inputs")
    args = p.parse_args(argv)
    if args.quick:                        # smaller defaults; values given on the command line are kept
        quick = {"synthetic_groups": 2, "per_group": 2, "models": "radial,sealing_fault", "stress": "late_window",
                 "histories": "regular,short_shutins", "stress_sources": 1, "fuzz": 60, "cold_runs": 1,
                 "import_runs": 10, "batch_plots": 150, "batch_runs": 3}
        for k, v in quick.items():
            if getattr(args, k) == p.get_default(k):
                setattr(args, k, v)
    args.models = list(synthetic.MODELS) if args.models == "all" else [] if args.models == "none" else _csv_list(args.models)
    if set(args.models) - set(synthetic.MODELS):
        p.error(f"unknown models {sorted(set(args.models) - set(synthetic.MODELS))}")
    args.stress = [] if args.stress == "none" else _csv_list(args.stress)
    if set(args.stress) - set(synthetic.STRESS):
        p.error(f"unknown stress scenarios {sorted(set(args.stress) - set(synthetic.STRESS))}")
    args.histories = [] if args.histories == "none" else _csv_list(args.histories)
    if set(args.histories) - set(synthetic.HISTORIES):
        p.error(f"unknown histories {sorted(set(args.histories) - set(synthetic.HISTORIES))}")
    return args


def main(argv=None):
    args = parse_args(argv)
    started = datetime.now(timezone.utc)
    out = Path(args.out or HERE / "results" / started.strftime("%Y%m%d-%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / OUTPUT_MARKER).write_text("Output of import_plots_validation/run_validation.py.\n")

    stub_root = Path(tempfile.mkdtemp(prefix="pta_learn_validation_"))
    workdir = stub_root / "cwd"
    workdir.mkdir()
    sys.path.insert(0, str(stub_root))

    candidate_src = Path(args.candidate_src).resolve()
    print("Resolving implementations")
    ref_src, ref_version, ref_origin = resolve_reference(args, candidate_src)
    git = _git_describe() if REPO_ROOT in candidate_src.parents else None

    impls_light = []
    for role, src, ver, origin in (("reference", ref_src, ref_version, ref_origin),
                                   ("candidate", candidate_src, _src_version(candidate_src) + (f"+git.{git}" if git else ""),
                                    str(candidate_src) + (f" (git {git})" if git else ""))):
        impl = Implementation(role, src, ver, origin, stub_root)
        impls_light.append(impl)
    ref, cand = impls_light
    for impl in (ref, cand):
        print(f"  {impl.label}: {impl.origin}")
    if ref.sha256 == cand.sha256:
        print("  ! reference and candidate sources are identical: this only checks the harness")

    files = sorted((REPO_ROOT / "data").glob("Stable_Pattern_loglog_transient*.csv"))[:3] + \
        [REPO_ROOT / "data" / "ti_p.csv", REPO_ROOT / "data" / "ti_r.csv"]
    have_files = all(f.is_file() for f in files) and len(files) == 5

    imports, import_raw = [], []
    if args.import_runs:
        print(f"\nImport time: {args.import_runs} fresh processes per implementation")
        imports, import_raw = import_timing([ref, cand], args.import_runs, workdir)
    first_use = []
    if args.cold_runs and have_files:
        print(f"\nTime to first result: fresh process, {args.cold_runs} run(s) per entry point")
        first_use = first_use_timing([ref, cand], args.cold_runs, files, workdir)
    batch_rows, batch = pd.DataFrame(), []
    if args.batch_plots and have_files:
        print(f"\nBatch run memory: {args.batch_plots} plots, then {args.batch_runs} PatternRecognition runs")
        batch_rows, batch = batch_memory([ref, cand], files[:3], args.batch_plots, args.batch_runs, workdir)

    print("\nBuilding inputs")
    base = repo_groups()
    local_groups, local_hist = path_inputs(args.paths)
    base += local_groups
    synth = synthetic_groups(args)
    groups = base + synth + stress_groups(args, base + synth)
    histories = repo_histories() + local_hist + synthetic_histories(args)
    write_inputs(groups, histories, out / "inputs")
    print(f"  {len(groups)} transient groups ({sum(len(g['frames']) for g in groups)} transients), "
          f"{len(histories)} pressure/rate histories (generated ones written to {out / 'inputs'})")

    print("Warm-up (first call in this process)")
    warm = {}
    warm_frames = base[0]["frames"] if base else groups[0]["frames"]
    for impl in (ref, cand):
        _, dt = pattern_workflow(impl, warm_frames, 0)
        warm[impl.short] = dt
        _close_all()
        print(f"  {impl.label}: {dt:.2f} s")

    timing_rows, equality_rows, results = [], [], {}
    print("\nTransient groups (PatternRecognition: detect_features, figures, get_stable_pattern)")
    for i, g in enumerate(groups, 1):
        a, b, pngs = run_group(g, ref, cand, args, timing_rows, equality_rows)
        if len(results) < args.plot_groups and a[0] and b[0] and all(pngs):
            same = all(r["equal"] for r in equality_rows if r["input"] == g["name"] and "figure" in r["check"])
            results[g["name"]] = {"name": g["name"], "description": g["description"], "ref": pngs[0],
                                  "cand": pngs[1], "same": same}
        t = timing_rows[-1]
        ok = all(r["equal"] for r in equality_rows if r["input"] == g["name"])
        print(f"  [{'ok ' if ok else 'FAIL'}] {i:>3}/{len(groups)} {g['name'][:50]:<50} {len(g['frames']):>2} tr  "
              f"{t['ref_s']:6.2f} s -> {t['cand_s']:6.2f} s (x{t['speedup']:.2f})")

    print("\nPressure/rate histories (ti_workflow, TPMR, compute_scores, ti_misc plots)")
    for i, h in enumerate(histories, 1):
        run_history(h, ref, cand, args, timing_rows, equality_rows)
        t = timing_rows[-1]
        ok = all(r["equal"] for r in equality_rows if r["input"] == h["name"])
        print(f"  [{'ok ' if ok else 'FAIL'}] {i:>3}/{len(histories)} {h['name'][:50]:<50} {h['points']:>8,} pts "
              f"{t['ref_s']:6.2f} s -> {t['cand_s']:6.2f} s (x{t['speedup']:.2f})")
    lmir_check(ref, cand, equality_rows)

    edge_rows, fuzz_summary, fuzz_failures = [], {}, []
    if not args.no_edge_cases:
        print("\nEdge cases")
        pr_obj = {}
        for impl in (ref, cand):
            raw, _ = pattern_workflow(impl, warm_frames[:2], 0)
            pr_obj[impl.role] = raw[0]
        _close_all()
        edge_rows = edge_cases.run_named(ref, cand, warm_frames, pr_obj)
        if have_files:
            edge_rows += edge_cases.run_fresh(ref.site, cand.site, [files[0], files[3], files[4]],
                                              _fresh_env(ref.site), sys.executable)
        if args.fuzz:
            fuzz_summary, fuzz_failures = edge_cases.run_fuzz(ref, cand, args.fuzz, args.seed, warm_frames, pr_obj)
            print(f"    random inputs: {fuzz_summary['identical']}/{fuzz_summary['count']} identical "
                  f"({fuzz_summary['both_raise']} raise the same error in both)")
            for r in fuzz_failures[:20]:
                print(f"    [FAIL] {r['case']} {r['kind']} {r['description']}: {r['detail']}")
        pd.DataFrame(edge_rows + fuzz_failures).to_csv(out / "edge_cases.csv", index=False)

    timing = pd.DataFrame(timing_rows)
    equality = pd.DataFrame(equality_rows)
    totals = timing_totals(timing)
    timing.to_csv(out / "timing.csv", index=False)
    totals.to_csv(out / "timing_totals.csv", index=False)
    equality.to_csv(out / "equality.csv", index=False)
    if imports:
        pd.DataFrame(imports).to_csv(out / "import_time.csv", index=False)
        pd.DataFrame(import_raw).to_csv(out / "import_time_runs.csv", index=False)
    if first_use:
        pd.DataFrame(first_use).to_csv(out / "first_use.csv", index=False)
    if len(batch_rows):
        batch_rows.to_csv(out / "batch_memory.csv", index=False)

    edges_ok = all(r["status"].startswith("identical") or r["status"] in (edge_cases.INTENDED, "skipped")
                   for r in edge_rows) and not fuzz_failures
    lazy_ok = not imports or imports[1]["heavy modules loaded"] == "none"
    leak_ok = not batch or batch[1]["pyplot_figures_after_plots"] <= 1
    passed = bool(len(equality) and equality["equal"].all()) and edges_ok and lazy_ok and leak_ok
    run_info = {"started": started.isoformat(timespec="seconds"),
                "command": " ".join([Path(sys.argv[0]).name] + (argv if argv is not None else sys.argv[1:])),
                "args": {k: v for k, v in vars(args).items()},
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                                "matplotlib": importlib.metadata.version("matplotlib"),
                                "scikit-learn": importlib.metadata.version("scikit-learn"),
                                "scikit-optimize": importlib.metadata.version("scikit-optimize"),
                                "platform": platform.platform(), "cpu_count": os.cpu_count()},
                "implementations": [ref.info(), cand.info()],
                "warm_up_s": warm,
                "inputs": [{k: v for k, v in g.items() if k != "frames"} | {"transients": len(g["frames"])} for g in groups]
                + [{k: v for k, v in h.items() if k not in ("pressure", "rate")} for h in histories],
                "imports": imports, "first_use": first_use, "batch": batch,
                "totals": totals.to_dict(orient="records"),
                "edge_cases": {"named": edge_rows, "fuzz": fuzz_summary, "fuzz_failures": fuzz_failures},
                "checks": {"results identical": bool(len(equality) and equality["equal"].all()),
                           "edge cases": edges_ok, "no heavy library at import": lazy_ok,
                           "pyplot keeps at most one figure in batch": leak_ok},
                "passed": passed}
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
    write_summary(out, run_info, imports, first_use, batch, timing, totals, equality, edge_rows, fuzz_summary)
    report = report_html.write(out, run_info, groups, histories, imports, import_raw, first_use, batch, batch_rows,
                               timing, totals, equality, edge_rows, fuzz_summary,
                               list(results.values()))
    shutil.rmtree(stub_root, ignore_errors=True)

    print("\nChecks:")
    for k, v in run_info["checks"].items():
        print(f"  [{'ok ' if v else 'FAIL'}] {k}")
    print(f"\n{'PASS' if passed else 'FAIL'}: {int(equality['equal'].sum()) if len(equality) else 0}/{len(equality)} "
          f"result checks, {sum(r['status'].startswith('identical') for r in edge_rows)}/{len(edge_rows)} edge cases "
          f"identical ({sum(r['status'] == edge_cases.INTENDED for r in edge_rows)} intended difference), "
          f"{fuzz_summary.get('identical', 0)}/{fuzz_summary.get('count', 0)} random inputs identical.")
    print(f"Report: {report}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
