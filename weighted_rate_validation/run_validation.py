#!/usr/bin/env python3
"""
Weighted average rate validation: public pta-learn vs this repository.

``ti_workflow.calculate_weighted_averaged_rate`` averages the rate over every interval between two
breakpoints. Public pta-learn masks the whole rate series for every interval; this repository finds each
interval's samples by binary search and keeps the same arithmetic. For every dataset it finds (a folder with
``_aw/state.json``, the layout the app saves and the Bourdet suite reads), the script:

1. Loads the inputs the app used for the TI table:
   - ``_aw/<well>_<rate label>.pkl`` (or ``df_q`` in state.json when the pickle is not the series the app used)
   - the breakpoints (``all_breakpoints``) and the stored weighted rates (``w_rate``) from ``_aw/state.json``
2. Computes the weighted rates with
   - the reference: the public pta-learn release from PyPI (latest by default)
   - the candidate: ``pta_learn`` from this repository
   with the app's automatic shut-in threshold, with no threshold (raw averages) and with the breakpoints as
   object columns (as ti_workflow can build them), and requires identical
   frames: values bit for bit, NaN positions, dtypes, index and the Python type of every cell.
3. Repeats that on stress scenarios: the rate densified to 1 min and 10 s samples, and the intervals split
   into many short ones.
4. Builds synthetic rate histories as app datasets (synthetic.py) and validates them the same way.
5. Runs the full ``ti_workflow`` with both implementations on the repository's reference data and on each
   dataset (needs pta-learn's own dependencies; skipped otherwise).
6. Runs the edge-case suite (named cases and random inputs, edge_cases.py).
7. Times both implementations on every dataset and scenario.

Results go to ``<out>/weighted_rate_validation_report.html`` (charts and tables), ``weighted_rate_validation_summary.md``, ``timing.csv``, ``timing_totals.csv``,
``equality.csv``, ``edge_cases.csv`` and ``run_info.json`` (default ``<out>`` is
``weighted_rate_validation/results/<timestamp>``). The exit code is 0 when every check passes, 1 otherwise.

Usage::

    python weighted_rate_validation/run_validation.py [PATH ...] [options]

PATH can be a dataset folder (containing ``_aw``), an ``_aw`` folder, or a parent folder that is searched
recursively for ``_aw/state.json``. With no PATH, the repository's reference data and the synthetic datasets
are used. See ``weighted_rate_validation/README.md``.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import io
import contextlib
import json
import os
import pickle
import platform
import re
import shutil
import subprocess
import sys
import time
import types
import urllib.request
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import edge_cases  # noqa: E402
import report_html  # noqa: E402
import synthetic  # noqa: E402

WRATE_COLUMNS = ["Start Timestamp", "End Timestamp", "Start Time", "End Time", "Weighted Averaged Rate"]
CHANGED_FILES = ("ti_workflow.py",)
OUTPUT_MARKER = "WEIGHTED_RATE_VALIDATION_OUTPUT"
NO_THRESHOLD = 1e-300          # shutin_threshold that zeroes nothing: compares the raw averages


# ----------------------------------------------------------------------------------------
# Loading the two pta-learn implementations side by side
# ----------------------------------------------------------------------------------------

class Implementation:
    """One pta-learn source tree, imported as ``_pta_learn_<role>`` (pta-learn's own __init__ is not run).

    ``ti_workflow`` is imported with its modules ``tpmr`` and ``lmir``. When their dependencies (scipy,
    kneebow) are missing, ``ti_workflow.py`` is loaded on its own with numpy and pandas only: the weighted
    rate needs nothing else, but the full ``ti_workflow`` check is then skipped.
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
        if str(stub_root) not in sys.path:
            sys.path.insert(0, str(stub_root))
        self.full_module = True
        self.import_note = ""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.tw = importlib.import_module(f"{self.alias}.ti_workflow")
        except ImportError as exc:
            self.full_module = False
            self.import_note = f"tpmr/lmir not importable ({exc}); ti_workflow.py loaded alone"
            self.tw = self._load_alone()
        self.has_fast_path = hasattr(self.tw, "_fast_interval_slices")
        self.sha256 = hashlib.sha256((self.src / "ti_workflow.py").read_bytes()).hexdigest()
        self.kind = "binary search per interval" if self.has_fast_path else "mask per interval"
        self.label = f"{'public' if role == 'reference' else 'repo'} pta-learn {version} ({self.kind})"

    def _load_alone(self):
        src = (self.src / "ti_workflow.py").read_text(encoding="utf-8")
        src = re.sub(r"^from \.(tpmr|lmir) import \*\s*$", "", src, flags=re.M)
        mod = types.ModuleType(f"{self.alias}.ti_workflow_alone")
        mod.__dict__.update(np=np, pd=pd)
        exec(compile(src, str(self.src / "ti_workflow.py"), "exec"), mod.__dict__)
        return mod

    def weighted_rate(self, rate_data, breakpoints, **kwargs):
        return self.tw.calculate_weighted_averaged_rate(rate_data, breakpoints, **kwargs)

    def path(self, rate_data, breakpoints):
        """Which selection the implementation uses for these inputs."""
        if not self.has_fast_path:
            return "mask (original)"
        if len(breakpoints) < 2:
            return "no interval"
        try:
            return "binary search" if self.tw._fast_interval_slices(rate_data, breakpoints) is not None \
                else "mask fallback"
        except Exception:  # noqa: BLE001 - the function itself would fall back too
            return "mask fallback"

    def ti_workflow(self, df_bhp, df_rate, **kwargs):
        if not self.full_module:
            raise RuntimeError(self.import_note)
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.tw.ti_workflow(df_bhp, df_rate, **kwargs)

    def info(self):
        return {"role": self.role, "version": self.version, "origin": self.origin, "src": str(self.src),
                "weighted rate": self.kind, "ti_workflow import": "full" if self.full_module else self.import_note,
                "ti_workflow.py sha256": self.sha256}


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
        if (wanted is None or dist.version == wanted) and (loc / "ti_workflow.py").is_file() and not inside_repo:
            return loc, dist.version, f"installed distribution ({loc})"
    except importlib.metadata.PackageNotFoundError:
        pass
    if wanted is None:
        sys.exit("Cannot locate a public pta-learn release: install it (pip install pta-learn) "
                 "or pass --reference-src / --reference-version.")
    cache = Path(args.cache_dir).expanduser() / f"pta-learn-{wanted}"
    if not (cache / "pta_learn" / "ti_workflow.py").is_file():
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
# Datasets in the app layout (same as bourdet_validation)
# ----------------------------------------------------------------------------------------

class _SafeUnpickler(pickle.Unpickler):
    """Only allow the numpy/pandas classes a pickled Series/DataFrame needs."""

    def find_class(self, module, name):
        if module.split(".")[0] in ("numpy", "pandas") or (module, name) == ("builtins", "slice"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a dataset pickle")


def safe_read_pickle(path):
    with open(path, "rb") as f, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)   # numpy.core paths in older pickles
        return _SafeUnpickler(f).load()


def find_datasets(paths):
    found = []
    for p in map(Path, paths):
        if p.name == "_aw" and (p / "state.json").is_file():
            found.append(p.resolve())
        elif (p / "_aw" / "state.json").is_file():
            found.append((p / "_aw").resolve())
        elif p.is_dir():
            for state in sorted(p.rglob("_aw/state.json")):
                if not any((parent / OUTPUT_MARKER).exists() for parent in state.parents):
                    found.append(state.parent.resolve())
        else:
            sys.exit(f"Not a dataset or folder: {p}")
    if not found:
        sys.exit("No datasets found (expected <dataset>/_aw/state.json).")
    return list(dict.fromkeys(found))


def _series_to_frame(series, value_name):
    """Same as pta_learn.ti_misc.to_dataframe / to_dataframe_rate (without the matplotlib import)."""
    s = series.dropna()
    df = pd.DataFrame({"Timestamp": s.index, value_name: s.to_numpy()})
    df["Time"] = (df["Timestamp"] - df.loc[0, "Timestamp"]).dt.total_seconds() / 3600 if len(df) else []
    return df[["Timestamp", value_name, "Time"]]


def _pick_file(aw, preferred, pattern):
    if (aw / preferred).is_file():
        return aw / preferred
    matches = sorted(aw.glob(pattern))
    if len(matches) != 1:
        return None
    return matches[0]


def _state_frame(obj):
    """A table stored in state.json: dict of columns, list of records, or pandas 'split' layout."""
    if obj is None:
        return None
    if isinstance(obj, dict) and {"columns", "data"} <= set(obj):
        return pd.DataFrame(obj["data"], columns=obj["columns"])
    return pd.DataFrame(obj)


def _to_datetime(values):
    s = pd.Series(values)
    if s.dtype.kind in "iuf":                       # epoch numbers: pick the unit from the magnitude
        mag = float(np.nanmax(np.abs(s.to_numpy(float)))) if len(s) else 0
        unit = "s" if mag < 1e11 else "ms" if mag < 1e14 else "us" if mag < 1e17 else "ns"
        return pd.to_datetime(s, unit=unit)
    return pd.to_datetime(s, format="ISO8601")


def _as_ns(df, cols):
    """Timestamps as datetime64[ns] (what pandas 2 builds; pandas 3 may infer microseconds)."""
    for c in cols:
        if c in df and df[c].dtype.kind == "M":
            df[c] = df[c].astype("datetime64[ns]")
    return df


def breakpoints_from_state(obj):
    bp = _state_frame(obj)
    if bp is None or not {"Time", "Timestamp"} <= set(bp.columns):
        raise ValueError("state.json all_breakpoints needs Time and Timestamp columns")
    bp["Timestamp"] = _to_datetime(bp["Timestamp"])
    bp["Time"] = pd.to_numeric(bp["Time"]).astype(float)
    return _as_ns(bp, ["Timestamp"])


def wrate_from_state(obj):
    wr = _state_frame(obj)
    if wr is None or not set(WRATE_COLUMNS) <= set(wr.columns):
        return None
    for c in ("Start Timestamp", "End Timestamp"):
        wr[c] = _to_datetime(wr[c])
    for c in ("Start Time", "End Time", "Weighted Averaged Rate"):
        wr[c] = pd.to_numeric(wr[c]).astype(float)
    return _as_ns(wr[WRATE_COLUMNS], ["Start Timestamp", "End Timestamp"])


class Dataset:
    def __init__(self, aw, rate_source="auto", kind="dataset"):
        self.aw = Path(aw)
        self.name = self.aw.parent.name
        self.kind = kind
        self.state = json.loads((self.aw / "state.json").read_text(encoding="utf-8"))
        ti = self.state["store"]["ti_store"]
        desc = ti.get("description", {}) or {}
        self.well = desc.get("well") or "WELL"
        self.description = desc.get("comment", "")
        self.notes = []

        self.rate_path = _pick_file(self.aw, f"{self.well}_{desc.get('rate label', 'RATE')}.pkl", "*_RATE.pkl")
        self.bhp_path = _pick_file(self.aw, f"{self.well}_{desc.get('pressure label', 'BHP')}.pkl", "*_BHP.pkl")
        df_rate = _series_to_frame(safe_read_pickle(self.rate_path), "Rate") if self.rate_path else None
        state_q = _state_frame(ti.get("df_q"))
        if state_q is not None and {"Timestamp", "Rate"} <= set(state_q.columns):
            state_q = pd.DataFrame({"Timestamp": _to_datetime(state_q["Timestamp"]),
                                    "Rate": pd.to_numeric(state_q["Rate"]).astype(float),
                                    "Time": pd.to_numeric(state_q["Time"]).astype(float)
                                    if "Time" in state_q else np.nan})
            state_q = _as_ns(state_q, ["Timestamp"])
        else:
            state_q = None
        same = df_rate is not None and state_q is not None and len(df_rate) == len(state_q) and \
            np.array_equal(df_rate["Timestamp"].to_numpy("datetime64[ns]"), state_q["Timestamp"].to_numpy()) and \
            np.allclose(df_rate["Rate"], state_q["Rate"], rtol=1e-12, atol=0, equal_nan=True)
        if rate_source == "state" or df_rate is None or (rate_source == "auto" and state_q is not None and not same):
            if state_q is None:
                sys.exit(f"{self.aw}: no {self.well}_RATE.pkl and no df_q in state.json")
            if df_rate is not None:
                self.notes.append(f"{self.rate_path.name} ({len(df_rate)} pts) differs from state.json df_q "
                                  f"({len(state_q)} pts), which the stored weighted rates refer to; using df_q")
            self.df_rate, self.rate_source = state_q, "state.json df_q"
        else:
            self.df_rate = _as_ns(df_rate, ["Timestamp"])
            self.rate_source = self.rate_path.name + (" (identical to state.json df_q)" if same else "")
        self.df_bhp = _as_ns(_series_to_frame(safe_read_pickle(self.bhp_path), "Pressure"), ["Timestamp"]) \
            if self.bhp_path else None
        self.breakpoints = breakpoints_from_state(ti.get("all_breakpoints"))
        self.stored_w_rate = wrate_from_state(ti.get("w_rate"))
        if self.stored_w_rate is None:
            self.notes.append("state.json has no w_rate table to compare with")


# ----------------------------------------------------------------------------------------
# Stress scenarios
# ----------------------------------------------------------------------------------------

def densify_rate(df_rate, step_s, jitter, noise, seed):
    """Denser copy of the rate series: the original samples plus an (irregular) grid every step_s. Each new
    sample holds the previous sample's rate (rates are piecewise constant) times (1 + noise)."""
    rng = np.random.default_rng(seed)
    T = df_rate["Time"].to_numpy(float)
    Q = df_rate["Rate"].to_numpy(float)
    step_h = step_s / 3600.0
    grid = np.arange(T[0] + step_h, T[-1], step_h)
    if jitter:
        grid = np.clip(grid + rng.uniform(-jitter / 2, jitter / 2, grid.size) * step_h, T[0], T[-1])
    grid = np.setdiff1d(grid, T)
    t = np.concatenate([T, grid])
    q = np.concatenate([Q, Q[np.clip(np.searchsorted(T, grid, side="right") - 1, 0, len(Q) - 1)]
                        * (1 + rng.normal(0.0, noise, grid.size))])
    order = np.argsort(t, kind="stable")
    t, q = t[order], q[order]
    t0 = df_rate["Timestamp"].iloc[0]
    ts = t0 + pd.to_timedelta(np.round((t - T[0]) * 3600e9).astype(np.int64), unit="ns")
    return pd.DataFrame({"Timestamp": ts.astype("datetime64[ns]"), "Rate": q, "Time": t})


def split_breakpoints(bp, step_h):
    """Breakpoints with extra ones every step_h hours inside each interval: many short intervals."""
    bp = bp.sort_values("Time").reset_index(drop=True)
    t0_ts, t0 = bp["Timestamp"].iloc[0], bp["Time"].iloc[0]
    times = [bp["Time"].to_numpy(float)]
    for a, b in zip(bp["Time"].iloc[:-1], bp["Time"].iloc[1:]):
        if b - a > step_h:
            times.append(np.arange(a + step_h, b - 1e-9, step_h))
    t = np.unique(np.concatenate(times))
    ts = t0_ts + pd.to_timedelta(np.round((t - t0) * 3600e9).astype(np.int64), unit="ns")
    lab = np.where(np.isin(t, bp["Time"].to_numpy(float)), "breakpoint", "split")
    return pd.DataFrame({"Time": t, "Timestamp": ts.astype("datetime64[ns]"), "label": lab})


def _parse_step(text):
    return pd.Timedelta(text).total_seconds()


# ----------------------------------------------------------------------------------------
# Comparison and timing helpers
# ----------------------------------------------------------------------------------------

def _calibrate(fn, min_time):
    number = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(number):
            fn()
        elapsed = time.perf_counter() - t0
        if elapsed >= min_time or number >= 1 << 20:
            return number, elapsed / number
        number = max(number * 2, int(number * min_time / max(elapsed, 1e-9) * 1.2))


def bench_pair(fn_ref, fn_cand, repeats, min_time, slow_s):
    """Per-call times (s) for both functions, repeats interleaved so drift affects both alike. A function
    slower than slow_s per call is timed with a single repeat."""
    t0 = time.perf_counter()
    fn_ref()
    first_ref = time.perf_counter() - t0
    fn_cand()
    if first_ref > slow_s:
        t0 = time.perf_counter()
        fn_cand()
        t_c = time.perf_counter() - t0
        n_c, _ = _calibrate(fn_cand, min_time)
        t0 = time.perf_counter()
        for _ in range(n_c):
            fn_cand()
        return [first_ref], [min(t_c, (time.perf_counter() - t0) / n_c)]
    n_ref, _ = _calibrate(fn_ref, min_time)
    n_cand, _ = _calibrate(fn_cand, min_time)
    t_ref, t_cand = [], []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            for fn, n, sink in ((fn_ref, n_ref, t_ref), (fn_cand, n_cand, t_cand)):
                t0 = time.perf_counter()
                for _ in range(n):
                    fn()
                sink.append((time.perf_counter() - t0) / n)
    finally:
        if gc_was_enabled:
            gc.enable()
    return t_ref, t_cand


def _run(fn):
    return edge_cases._run(fn)


def compare_with_stored(computed, stored):
    """Public pta-learn's result vs the w_rate stored in the dataset (informational)."""
    if stored is None or computed is None:
        return {"rows_stored": None if stored is None else len(stored), "rows_computed": None,
                "max_abs_diff": float("nan"), "matches": "no stored table"}
    if len(stored) != len(computed):
        return {"rows_stored": len(stored), "rows_computed": len(computed), "max_abs_diff": float("nan"),
                "matches": "different number of intervals"}
    ts_same = all(np.array_equal(stored[c].to_numpy("datetime64[ns]"), computed[c].to_numpy("datetime64[ns]"))
                  for c in ("Start Timestamp", "End Timestamp"))
    a = stored["Weighted Averaged Rate"].to_numpy(float)
    b = computed["Weighted Averaged Rate"].to_numpy(float)
    d = np.abs(a - b)
    mx = float(np.nanmax(d)) if d.size and not np.all(np.isnan(d)) else 0.0
    close = np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
    return {"rows_stored": len(stored), "rows_computed": len(computed), "max_abs_diff": mx,
            "matches": ("yes" if close and ts_same else "rates match, timestamps differ" if close
                        else "no (stored file may come from other data or settings)")}


# ----------------------------------------------------------------------------------------
# Per-dataset processing
# ----------------------------------------------------------------------------------------

# check name -> (keyword arguments, breakpoints transform). ti_workflow itself builds its breakpoints by
# concatenating onto an empty frame, which can leave object columns: the last check covers that layout.
VARIANTS = {"app threshold": ({}, None),
            "no threshold": ({"shutin_threshold": NO_THRESHOLD}, None),
            "object breakpoints": ({}, lambda b: b.astype(object))}


def scenarios_for(ds, args):
    """(scenario name, rate frame, breakpoints) for one dataset."""
    out = [("original", ds.df_rate, ds.breakpoints)]
    dense = []
    for k, step in enumerate(args.densify):
        if len(ds.df_rate) < 2:
            break
        d = densify_rate(ds.df_rate, _parse_step(step), args.jitter, args.noise, args.seed + k)
        out.append((f"densified-{step}", d, ds.breakpoints))
        dense.append((step, d))
    for step in args.split:
        if len(ds.breakpoints) < 2:
            break
        sb = split_breakpoints(ds.breakpoints, _parse_step(step) / 3600)
        out.append((f"split-{step}", ds.df_rate, sb))
        if dense:
            out.append((f"densified-{dense[0][0]}+split-{step}", dense[0][1], sb))
    kept = []
    for scen, rate, bps in out:
        work = len(rate) * max(len(bps) - 1, 0)
        if scen != "original" and work > args.max_work:
            ds.notes.append(f"stress scenario {scen} skipped: {len(rate):,} samples x {len(bps) - 1:,} intervals "
                            f"is above --max-work {args.max_work:.3g} (the public version would take minutes)")
        else:
            kept.append((scen, rate, bps))
    return kept


def process_dataset(ds, ref, cand, args, timing_rows, equality_rows, plots):
    print(f"\n== {ds.kind} {ds.name}: {len(ds.df_rate):,} rate samples ({ds.rate_source}), "
          f"{max(len(ds.breakpoints) - 1, 0)} intervals")
    scenarios = scenarios_for(ds, args)
    for n in ds.notes:
        print(f"   note: {n}")
    info = {"name": ds.name, "kind": ds.kind, "aw": str(ds.aw), "well": ds.well, "rate_source": ds.rate_source,
            "samples": len(ds.df_rate), "intervals": max(len(ds.breakpoints) - 1, 0), "notes": ds.notes,
            "description": ds.description,
            "span_h": float(ds.df_rate["Time"].iloc[-1] - ds.df_rate["Time"].iloc[0]) if len(ds.df_rate) else 0.0}
    public_original = None
    for scen, rate, bps in scenarios:
        path = cand.path(rate, bps)
        for variant, (kwargs, transform) in VARIANTS.items():
            b = transform(bps) if transform else bps
            status, detail, _, _ = edge_cases.call_both(ref, cand, rate, b, kwargs)
            equality_rows.append({"dataset": ds.name, "kind": ds.kind, "scenario": scen, "check": variant,
                                  "samples": len(rate), "intervals": max(len(bps) - 1, 0), "path": cand.path(rate, b),
                                  "equal": status.startswith("identical"), "status": status, "detail": detail})
            flag = "ok " if status.startswith("identical") else "FAIL"
            print(f"   [{flag}] {scen:<28} {variant:<18} {detail[:60]}")
        if scen == "original":
            res, err, _ = _run(lambda: ref.weighted_rate(rate, bps))
            public_original = res if err is None else None
            res_c, err_c, _ = _run(lambda: cand.weighted_rate(rate, bps))
            if public_original is not None and err_c is None and len(plots) < args.plot_datasets:
                plots.append({"name": ds.name, "kind": ds.kind, "rate": rate, "ref": public_original, "cand": res_c})
        if not args.no_timing:
            r = scen == "original"
            t_ref, t_cand = bench_pair(lambda: ref.weighted_rate(rate, bps), lambda: cand.weighted_rate(rate, bps),
                                       args.repeats if r else args.stress_repeats, args.min_time, args.max_repeat_seconds)
            tr, tc = float(np.median(t_ref)), float(np.median(t_cand))
            timing_rows.append({"dataset": ds.name, "kind": ds.kind, "scenario": scen, "samples": len(rate),
                                "intervals": max(len(bps) - 1, 0), "path": path, "ref_s": tr, "cand_s": tc,
                                "ref_best_s": float(min(t_ref)), "cand_best_s": float(min(t_cand)),
                                "speedup": tr / tc, "saved_s": tr - tc, "repeats": len(t_ref)})
            print(f"         {'':<28} time public {_fmt(tr)} -> repo {_fmt(tc)} (x{tr / tc:.1f})")
    info["stored"] = compare_with_stored(public_original, ds.stored_w_rate)
    print(f"   stored w_rate vs public recomputation: {info['stored']['matches']}")
    return info


def _fmt(s):
    return f"{s:.3f} s" if s >= 1 else f"{s * 1e3:.2f} ms"


# ----------------------------------------------------------------------------------------
# Built-in inputs: the repository's reference data and synthetic datasets
# ----------------------------------------------------------------------------------------

def _repo_series(name, value):
    df = pd.read_csv(REPO_ROOT / "data" / name, index_col=0)
    return pd.Series(df[value].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(df["Timestamp"]),
                                                                        name="Timestamp"), name=value)


def build_repo_dataset(ref, dest_root, args):
    """data/ti_p.csv + data/ti_r.csv as an app dataset; breakpoints from public ti_workflow when it runs,
    otherwise at every rate change."""
    bhp, rate = _repo_series("ti_p.csv", "Pressure"), _repo_series("ti_r.csv", "Rate")
    df_bhp, df_rate = _series_to_frame(bhp, "Pressure"), _series_to_frame(rate, "Rate")
    note = ""
    try:
        bp = ref.ti_workflow(df_bhp, df_rate, p=None, interval_shutin=args.ti_interval,
                             interval_injection=args.ti_interval)[4]
        bp = bp[["Time", "Timestamp", "label"]].astype({"Time": float})
        bp["Timestamp"] = pd.to_datetime(bp["Timestamp"])
        note = "breakpoints from public ti_workflow"
    except Exception as exc:  # noqa: BLE001
        q = df_rate["Rate"].to_numpy()
        idx = np.r_[0, np.flatnonzero(np.diff(q) != 0) + 1, len(q) - 1]
        bp = pd.DataFrame({"Time": df_rate["Time"].to_numpy()[idx], "Timestamp": df_rate["Timestamp"].to_numpy()[idx],
                           "label": ["start"] + ["multibp"] * (len(idx) - 2) + ["end"]})
        note = f"breakpoints at every rate change (ti_workflow not available: {type(exc).__name__})"
    w_rate = ref.weighted_rate(df_rate, bp)
    aw = dest_root / "repo_ti_data" / "_aw"
    rate.name = "RATE"
    synthetic.write_dataset(aw, rate, bp, w_rate, df_rate, well="TI",
                            description=f"repository reference data data/ti_p.csv, data/ti_r.csv; {note}")
    bhp.rename("BHP").to_pickle(aw / "TI_BHP.pkl")
    return aw


def build_synthetic(ref, model, dest_root, args, k):
    rate, bps, desc = synthetic.generate(model, seed=args.seed + k, scale=args.synthetic_scale)
    bp = synthetic.breakpoint_frame(bps)
    df_rate = _series_to_frame(rate, "Rate")
    w_rate = ref.weighted_rate(df_rate, bp)
    return synthetic.write_dataset(dest_root / f"synthetic_{model}" / "_aw", rate, bp, w_rate, df_rate,
                                   well="SYN", description=desc)


def pipeline_check(name, df_bhp, df_rate, ref, cand, args, equality_rows, timing_rows):
    """Full ti_workflow with both implementations: every returned table must be identical."""
    if not (ref.full_module and cand.full_module):
        return False
    kwargs = dict(p=None, interval_shutin=args.ti_interval, interval_injection=args.ti_interval)
    outs = [_run(lambda impl=impl: impl.ti_workflow(df_bhp, df_rate, **kwargs)) for impl in (ref, cand)]
    names = ["shutin", "flowing", "shutin_bp_interval", "TI_ft", "all_breakpoints", "w_rate", "params"]
    (a, ea, _), (b, eb, _) = outs
    if ea is not None or eb is not None:
        same = ea is not None and eb is not None and type(ea) is type(eb)
        equality_rows.append({"dataset": name, "kind": "ti_workflow", "scenario": "full ti_workflow",
                              "check": "all outputs", "samples": len(df_rate), "intervals": None, "path": "",
                              "equal": same, "status": "identical" if same else "DIFFERENT",
                              "detail": f"public {type(ea).__name__ if ea else 'ok'} / repo {type(eb).__name__ if eb else 'ok'}"})
        return True
    for nm, x, y in zip(names, a, b):
        if isinstance(x, pd.DataFrame):
            ok, det = edge_cases.same_frame(x, y)
        else:
            ok, det = (repr(x) == repr(y)), "" if repr(x) == repr(y) else f"{x!r} vs {y!r}"[:150]
        equality_rows.append({"dataset": name, "kind": "ti_workflow", "scenario": "full ti_workflow", "check": nm,
                              "samples": len(df_rate), "intervals": len(a[5]) if nm == "w_rate" else None,
                              "path": "", "equal": ok, "status": "identical" if ok else "DIFFERENT",
                              "detail": det or (f"{len(x)} rows, bit-identical" if hasattr(x, "__len__") else "equal")})
    print(f"   [{'ok ' if all(r['equal'] for r in equality_rows[-7:]) else 'FAIL'}] full ti_workflow "
          f"(7 outputs)")
    if not args.no_timing:
        t_ref, t_cand = bench_pair(lambda: ref.ti_workflow(df_bhp, df_rate, **kwargs),
                                   lambda: cand.ti_workflow(df_bhp, df_rate, **kwargs),
                                   args.stress_repeats, 0.0, args.max_repeat_seconds)
        tr, tc = float(np.median(t_ref)), float(np.median(t_cand))
        timing_rows.append({"dataset": name, "kind": "ti_workflow", "scenario": "full ti_workflow",
                            "samples": len(df_rate), "intervals": len(a[5]), "path": "", "ref_s": tr, "cand_s": tc,
                            "ref_best_s": float(min(t_ref)), "cand_best_s": float(min(t_cand)),
                            "speedup": tr / tc, "saved_s": tr - tc, "repeats": len(t_ref)})
        print(f"         full ti_workflow time public {_fmt(tr)} -> repo {_fmt(tc)} (x{tr / tc:.2f})")
    return True


# ----------------------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------------------

def _md_table(df, floatfmt=".3f"):
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if pd.isna(v) else format(v, floatfmt)
        return str(v).replace("|", "\\|")
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def timing_totals(timing):
    if timing.empty:
        return pd.DataFrame()
    t = timing.assign(group=np.where(timing["kind"] == "ti_workflow", "full ti_workflow",
                                     timing["scenario"].str.replace(r"-\d.*?(\+|$)", r"\1", regex=True)
                                     .str.replace("densified+split", "densified + split")))
    g = t.groupby("group", sort=False)
    tot = g.agg(cases=("dataset", "count"), samples=("samples", "sum"), intervals=("intervals", "sum"),
                ref_s=("ref_s", "sum"), cand_s=("cand_s", "sum")).reset_index().rename(columns={"group": "scenario"})
    tot["saved_s"] = tot["ref_s"] - tot["cand_s"]
    tot["speedup"] = tot["ref_s"] / tot["cand_s"]
    return tot


def write_summary(out, run_info, datasets_info, timing, equality, totals, edge_rows, fuzz_summary):
    env = run_info["environment"]
    lines = ["# Weighted average rate validation", "",
             f"Run {run_info['started']} on {env['platform']} (Python {env['python']}, numpy {env['numpy']}, "
             f"pandas {env['pandas']}, {env['cpu_count']} CPUs).", "", f"Command: `{run_info['command']}`", "",
             "## Implementations", "", "| Role | Version | Weighted rate | ti_workflow import | Source |",
             "|---|---|---|---|---|"]
    for impl in run_info["implementations"]:
        lines.append(f"| {impl['role']} | {impl['version']} | {impl['weighted rate']} | "
                     f"{impl['ti_workflow import']} | {impl['origin']} |")
    edges = pd.DataFrame(edge_rows)
    n_edge_ok = int(edges["status"].str.startswith("identical").sum()) if len(edges) else 0
    lines += ["", f"## Verdict: **{'PASS' if run_info['passed'] else 'FAIL'}**", "",
              f"- Result checks: {int(equality['equal'].sum())}/{len(equality)} identical (exact, no tolerance)",
              f"- Edge cases: {n_edge_ok}/{len(edges)} identical"]
    if fuzz_summary.get("count"):
        lines.append(f"- Random inputs: {fuzz_summary['identical']}/{fuzz_summary['count']} identical "
                     f"({fuzz_summary['binary_search']} on the binary-search path, {fuzz_summary['mask_fallback']} "
                     f"on the mask fallback, {fuzz_summary['no_interval']} with fewer than two breakpoints; "
                     f"{fuzz_summary['both_raise']} raise the same error in both)")
    if not run_info.get("pipeline_ran"):
        lines.append("- Full ti_workflow check: skipped (" + run_info.get("pipeline_note", "") + ")")
    fails = equality[~equality["equal"]]
    if len(fails):
        lines += ["", "Failed checks:", "", _md_table(fails[["dataset", "scenario", "check", "detail"]])]
    bad_edges = edges[~edges["status"].str.startswith("identical")] if len(edges) else edges
    if len(bad_edges):
        lines += ["", "Edge cases that differ:", "", _md_table(bad_edges[["case", "description", "detail"]])]
    if not totals.empty:
        lines += ["", "## Speed", "", "Sums of median times per call of `calculate_weighted_averaged_rate` "
                  "(full `ti_workflow` on its own row).", "",
                  _md_table(totals.assign(**{"public (s)": totals["ref_s"], "repo (s)": totals["cand_s"],
                                             "speed-up": totals["speedup"].map(lambda v: f"x{v:.1f}")})
                            [["scenario", "cases", "samples", "intervals", "public (s)", "repo (s)", "speed-up"]], ".4f"),
                  "", "Per dataset and scenario:", "",
                  _md_table(timing.assign(**{"public (ms)": timing["ref_s"] * 1e3, "repo (ms)": timing["cand_s"] * 1e3,
                                             "speed-up": timing["speedup"].map(lambda v: f"x{v:.1f}")})
                            [["dataset", "scenario", "samples", "intervals", "path", "public (ms)", "repo (ms)",
                              "speed-up"]], ".2f")]
    lines += ["", "## Datasets", ""]
    for d in datasets_info:
        lines += [f"### `{d['name']}` ({d['kind']})", "", f"- Path: `{d['aw']}`",
                  f"- {d['samples']:,} rate samples from {d['rate_source']}, {d['intervals']} intervals, "
                  f"{d['span_h']:.0f} h"]
        if d.get("description"):
            lines.append(f"- {d['description']}")
        s = d["stored"]
        lines.append(f"- Stored w_rate vs public recomputation (informational): {s['matches']}"
                     + (f", max abs diff {s['max_abs_diff']:.3g}" if s["max_abs_diff"] == s["max_abs_diff"] else ""))
        lines += [f"- Note: {n}" for n in d["notes"]] + [""]
    (out / "weighted_rate_validation_summary.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="See weighted_rate_validation/README.md for details.")
    p.add_argument("paths", nargs="*", help="dataset folder(s), _aw folder(s) or parent folder(s) to search")
    p.add_argument("--out", help="output folder (default: weighted_rate_validation/results/<timestamp>)")
    p.add_argument("--reference-version", default="latest",
                   help="public pta-learn version to compare against (default: latest on PyPI)")
    p.add_argument("--reference-src", help="path to a public pta_learn package folder to use as the reference")
    p.add_argument("--candidate-src", default=str(REPO_ROOT / "pta_learn"),
                   help="pta_learn package folder with the new weighted rate (default: this repository)")
    p.add_argument("--cache-dir", default="~/.cache/pta-learn-weighted-rate-validation", help="where downloaded wheels go")
    p.add_argument("--rate-source", choices=["auto", "pkl", "state"], default="auto",
                   help="auto: RATE pkl if it equals state.json df_q, else df_q")
    p.add_argument("--densify", default="1min,10s",
                   help="stress scenarios: rate resampled to these steps, e.g. '1min,10s,1s' ('' to skip)")
    p.add_argument("--split", default="1h",
                   help="stress scenarios: intervals split every step, e.g. '1h,10min' ('' to skip)")
    p.add_argument("--max-work", type=float, default=2e9,
                   help="skip a stress scenario when samples x intervals exceeds this (public time ~5 s per 1e9)")
    p.add_argument("--jitter", type=float, default=0.5, help="random jitter of densified samples, fraction of step")
    p.add_argument("--noise", type=float, default=0.001, help="relative noise on densified rate samples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--models", default="all",
                   help="synthetic datasets: 'all', 'none' or a comma list of " + ", ".join(synthetic.MODELS))
    p.add_argument("--synthetic-scale", type=float, default=1.0, help="shrink (<1) or grow synthetic records")
    p.add_argument("--no-repo-data", action="store_true", help="skip the repository's data/ti_*.csv dataset")
    p.add_argument("--no-pipeline", action="store_true", help="skip the full ti_workflow check")
    p.add_argument("--ti-interval", type=float, default=5.0,
                   help="interval_shutin / interval_injection for the full ti_workflow check (tests use 5)")
    p.add_argument("--fuzz", type=int, default=3000, help="random edge-case inputs (0 to skip)")
    p.add_argument("--no-edge-cases", action="store_true", help="skip the edge-case suite")
    p.add_argument("--repeats", type=int, default=5, help="timing repeats on the original data")
    p.add_argument("--stress-repeats", type=int, default=3, help="timing repeats on stress scenarios")
    p.add_argument("--min-time", type=float, default=0.05, help="minimum seconds per timing sample")
    p.add_argument("--max-repeat-seconds", type=float, default=5.0,
                   help="a public call slower than this is timed once instead of repeated")
    p.add_argument("--no-timing", action="store_true", help="only check equality")
    p.add_argument("--plot-datasets", type=int, default=6, help="datasets drawn in the report's weighted-rate plots")
    p.add_argument("--quick", action="store_true",
                   help="smaller run: no 10 s densify, synthetic records at 20%%, 300 random inputs")
    args = p.parse_args(argv)
    if args.quick:
        args.densify, args.synthetic_scale = "1min", min(args.synthetic_scale, 0.2)
        args.fuzz, args.repeats, args.stress_repeats = min(args.fuzz, 300), 3, 1
    if args.models == "all":
        args.models = list(synthetic.MODELS)
    elif args.models in ("none", ""):
        args.models = []
    else:
        args.models = [m.strip() for m in args.models.split(",") if m.strip()]
        unknown = set(args.models) - set(synthetic.MODELS)
        if unknown:
            p.error(f"unknown synthetic models {sorted(unknown)}; choose from {list(synthetic.MODELS)}")
    args.densify = [s.strip() for s in args.densify.split(",") if s.strip()]
    args.split = [s.strip() for s in args.split.split(",") if s.strip()]
    return args


def main(argv=None):
    args = parse_args(argv)
    started = datetime.now(timezone.utc)
    out = Path(args.out) if args.out else HERE / "results" / started.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / OUTPUT_MARKER).write_text("weighted_rate_validation output folder\n", encoding="utf-8")
    stub_root = out / ".impl"

    candidate_src = Path(args.candidate_src).resolve()
    ref_src, ref_version, ref_origin = resolve_reference(args, candidate_src)
    cand_version = _src_version(candidate_src)
    git = _git_describe()
    cand_label = f"{cand_version}+git.{git}" if git and candidate_src == (REPO_ROOT / "pta_learn").resolve() \
        else cand_version
    ref = Implementation("reference", ref_src, ref_version, ref_origin, stub_root)
    cand = Implementation("candidate", candidate_src, cand_label, f"{candidate_src}", stub_root)
    print(f"public : {ref.label}  [{ref.origin}]")
    print(f"repo   : {cand.label}  [{cand.origin}]")
    for impl in (ref, cand):
        if impl.import_note:
            print(f"  ! {impl.role}: {impl.import_note}")
    if not cand.has_fast_path:
        print("  ! the candidate has no binary-search path: is --candidate-src the repository's pta_learn?")

    inputs = []
    built = out / "inputs"
    if not args.no_repo_data:
        inputs.append((build_repo_dataset(ref, built, args), "repository data"))
    for k, model in enumerate(args.models):
        inputs.append((build_synthetic(ref, model, built, args, k), "synthetic"))
    if args.paths:
        inputs += [(aw, "dataset") for aw in find_datasets(args.paths)]

    timing_rows, equality_rows, datasets_info, plots = [], [], [], []
    pipeline_ran = False
    for aw, kind in inputs:
        ds = Dataset(aw, args.rate_source, kind)
        datasets_info.append(process_dataset(ds, ref, cand, args, timing_rows, equality_rows, plots))
        if not args.no_pipeline and kind != "synthetic" and ds.df_bhp is not None:
            pipeline_ran |= pipeline_check(ds.name, ds.df_bhp, ds.df_rate, ref, cand, args, equality_rows, timing_rows)

    edge_rows, fuzz_summary, fuzz_failures = [], {}, []
    if not args.no_edge_cases:
        print("\n== edge cases")
        edge_rows, fuzz_summary, fuzz_failures = edge_cases.run_all(ref, cand, fuzz=args.fuzz, seed=args.seed)
        edge_rows = edge_rows + fuzz_failures

    timing, equality = pd.DataFrame(timing_rows), pd.DataFrame(equality_rows)
    totals = timing_totals(timing)
    edges = pd.DataFrame(edge_rows)
    passed = bool(len(equality) and equality["equal"].all()
                  and (edges.empty or edges["status"].str.startswith("identical").all())
                  and fuzz_summary.get("different", 0) == 0)
    run_info = {
        "started": started.isoformat(timespec="seconds"), "passed": passed,
        "command": " ".join([Path(sys.executable).name] + [str(a) for a in (argv if argv is not None else sys.argv)]),
        "args": {k: v for k, v in vars(args).items()},
        "implementations": [ref.info(), cand.info()],
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "plotly": report_html.plotly_version(), "platform": platform.platform(),
                        "cpu_count": os.cpu_count()},
        "pipeline_ran": pipeline_ran,
        "pipeline_note": "" if pipeline_ran else ("--no-pipeline" if args.no_pipeline else
                                                  "pta-learn's tpmr/lmir dependencies (scipy, kneebow) not installed"),
        "datasets": datasets_info, "fuzz": fuzz_summary,
    }

    timing.to_csv(out / "timing.csv", index=False)
    totals.to_csv(out / "timing_totals.csv", index=False)
    equality.to_csv(out / "equality.csv", index=False)
    edges.to_csv(out / "edge_cases.csv", index=False)
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
    write_summary(out, run_info, datasets_info, timing, equality, totals, edge_rows, fuzz_summary)
    report = report_html.write(out, run_info, datasets_info, timing, totals, equality, edge_rows, fuzz_summary, plots)
    shutil.rmtree(stub_root, ignore_errors=True)

    n_eq = len(equality)
    print(f"\n{'PASS' if passed else 'FAIL'}: {int(equality['equal'].sum()) if n_eq else 0}/{n_eq} result checks, "
          f"{int(edges['status'].str.startswith('identical').sum()) if len(edges) else 0}/{len(edges)} edge cases"
          + (f", {fuzz_summary['identical']}/{fuzz_summary['count']} random inputs" if fuzz_summary.get('count') else "")
          + " identical.")
    if not totals.empty:
        for _, r in totals.iterrows():
            print(f"  {r['scenario']:<22} public {_fmt(r['ref_s'])} -> repo {_fmt(r['cand_s'])} (x{r['speedup']:.1f})")
    print(f"Report: {report}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
