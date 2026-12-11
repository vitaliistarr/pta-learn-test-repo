#!/usr/bin/env python3
"""
Bourdet derivative validation: public pta-learn vs this repository.

For every dataset it finds (a folder with ``_aw/state.json``), the script:

1. Loads the inputs the app uses for loglog plots:
   - ``_aw/<well>_<pressure label>.pkl`` and ``_aw/<well>_<rate label>.pkl`` (e.g. Injector_BHP.pkl / Injector_RATE.pkl)
   - the TI table, breakpoints and weighted rates from ``_aw/state.json``
2. Computes the loglog transients (``cal_loglog_inj`` / ``cal_loglog_shut``) with
   - the reference: the public pta-learn release from PyPI (latest by default)
   - the candidate: ``pta_learn`` from this repository (vectorized ``der``)
   and checks the results are identical, over a sweep of smoothing factors L, and on densified copies of
   the pressure data (stress scenarios).
3. Generates synthetic datasets on top of each dataset (same timestamps, rates and TI table; pressure from
   well-test models with different derivative shapes) and validates them the same way.
4. Runs the edge-case suite (named cases, full-pipeline cases and random inputs) on ``der``.
5. Times ``der`` alone (the function that changed) and the full ``cal_loglog_*`` call for both.
6. Writes app-loadable dataset copies (``loglog_transients/*.pkl``, ``_info.csv``, ``state.json``) for each
   implementation, plus the synthetic datasets.

Results go to ``<out>/report.html`` (interactive charts and tables), ``summary.md``, ``timing.csv``,
``timing_totals.csv``, ``equality.csv``, ``edge_cases.csv`` and ``run_info.json`` (default ``<out>`` is
``bourdet_validation/results/<timestamp>``). The exit code is 0 when every check passes, 1 otherwise.

Usage::

    python bourdet_validation/run_validation.py PATH [PATH ...] [options]

PATH can be a dataset folder (containing ``_aw``), an ``_aw`` folder, or a parent folder that is searched
recursively for ``_aw/state.json``. See ``bourdet_validation/README.md``.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
import pickle
import platform
import shutil
import statistics
import subprocess
import sys
import time
import types
import urllib.request
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import edge_cases  # noqa: E402
import report_html  # noqa: E402
import synthetic  # noqa: E402
LOGLOG_COLUMNS = ["Delta_Time", "Delta_Pressure", "Derivative"]
INFO_COLUMNS = ["#", "source file", "well", "type", "start timestamp", "end timestamp",
                "duration/hr", "reference rate", "q_"]
OUTPUT_MARKER = "BOURDET_VALIDATION_OUTPUT"


# ----------------------------------------------------------------------------------------
# Loading the two pta-learn implementations side by side
# ----------------------------------------------------------------------------------------

class Implementation:
    """One pta-learn source tree, imported under its own alias (package __init__ is not run)."""

    def __init__(self, role, src, version, origin):
        self.role = role                      # "reference" or "candidate"
        self.src = Path(src).resolve()
        self.version = version
        self.origin = origin
        alias = f"_pta_learn_{role}"
        pkg = types.ModuleType(alias)
        pkg.__path__ = [str(self.src)]
        sys.modules[alias] = pkg
        self.module = importlib.import_module(f"{alias}.bourdet_derivative")
        der_src = inspect.getsource(self.module.der)
        self.der_kind = ("vectorized" if "searchsorted" in der_src
                         else "loop" if "bisect_right" in der_src else "unknown")
        self.sha256 = hashlib.sha256((self.src / "bourdet_derivative.py").read_bytes()).hexdigest()
        self.label = f"{role} pta-learn {version} ({self.der_kind} der)"
        self.tag = f"public-{version}" if role == "reference" else f"repo-{version}"

    def der(self, df_super, L):
        return self.module.der(df_super, L)

    def cal_loglog(self, status, *args):
        fn = self.module.cal_loglog_shut if status == "shutin" else self.module.cal_loglog_inj
        return fn(*args)

    def capture_super(self, status, *args):
        """Run cal_loglog_* and return (output, the exact DataFrame it passed to der)."""
        captured = {}
        original = self.module.der

        def recording_der(df_super, L):
            captured["df_super"] = df_super
            return original(df_super, L)

        self.module.der = recording_der
        try:
            out = self.cal_loglog(status, *args)
        finally:
            self.module.der = original
        return out, captured["df_super"]

    def info(self):
        return {"role": self.role, "version": self.version, "origin": self.origin, "src": str(self.src),
                "der_kind": self.der_kind, "bourdet_derivative_sha256": self.sha256}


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
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no", "--", "pta_learn"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _latest_pypi_version():
    with urllib.request.urlopen("https://pypi.org/pypi/pta-learn/json", timeout=15) as r:
        return json.load(r)["info"]["version"]


def resolve_reference(args, candidate_src):
    """Find the public pta-learn sources: --reference-src, an installed release, or a PyPI download."""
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
        if (wanted is None or dist.version == wanted) and (loc / "bourdet_derivative.py").is_file() and not inside_repo:
            return loc, dist.version, f"installed distribution ({loc})"
    except importlib.metadata.PackageNotFoundError:
        pass

    if wanted is None:
        sys.exit("Cannot locate a public pta-learn release: install it (pip install pta-learn) "
                 "or pass --reference-src / --reference-version.")

    cache = Path(args.cache_dir).expanduser() / f"pta-learn-{wanted}"
    if not (cache / "pta_learn" / "bourdet_derivative.py").is_file():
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
# Dataset loading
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
    df["Time"] = (df["Timestamp"] - df.loc[0, "Timestamp"]).dt.total_seconds() / 3600
    return df[["Timestamp", value_name, "Time"]]


def _pick_file(aw, preferred, pattern):
    if (aw / preferred).is_file():
        return aw / preferred
    matches = sorted(aw.glob(pattern))
    if len(matches) != 1:
        sys.exit(f"{aw}: expected {preferred} or exactly one {pattern}, found {[m.name for m in matches]}")
    return matches[0]


def _frame_matches_state(df, state_cols, value_name):
    if not state_cols or len(df) != len(state_cols.get("Time", [])):
        return False
    return (np.allclose(df["Time"], state_cols["Time"], rtol=0, atol=1e-9)
            and np.allclose(df[value_name], state_cols[value_name], rtol=1e-12, atol=0))


class Dataset:
    def __init__(self, aw, pressure_source):
        self.aw = aw
        self.name = aw.parent.name
        self.state = json.loads((aw / "state.json").read_text(encoding="utf-8"))
        ti = self.state["store"]["ti_store"]
        desc = ti.get("description", {})
        self.well = desc.get("well") or "WELL"
        self.notes = []

        self.bhp_path = _pick_file(aw, f"{self.well}_{desc.get('pressure label', 'BHP')}.pkl", "*_BHP.pkl")
        self.rate_path = _pick_file(aw, f"{self.well}_{desc.get('rate label', 'RATE')}.pkl", "*_RATE.pkl")
        df_bhp = _series_to_frame(safe_read_pickle(self.bhp_path), "Pressure")
        df_rate = _series_to_frame(safe_read_pickle(self.rate_path), "Rate")

        # The TI table times (start/hr, end/hr) are relative to the pressure series the app used, which
        # it stores in state.json as df_p. Use the pkl when it is that series, otherwise fall back to df_p.
        state_p, state_q = ti.get("df_p"), ti.get("df_q")
        self.bhp_matches_state = _frame_matches_state(df_bhp, state_p, "Pressure")
        if pressure_source == "state" and not state_p:
            sys.exit(f"{aw}: --pressure-source state but state.json has no df_p")
        use_state = pressure_source == "state" or (pressure_source == "auto" and state_p and not self.bhp_matches_state)
        if state_p and not self.bhp_matches_state:
            self.notes.append(f"{self.bhp_path.name} ({len(df_bhp)} pts) differs from state.json df_p "
                              f"({len(state_p['Time'])} pts), which the TI table times refer to; using "
                              + ("df_p" if use_state else "the pkl (forced)"))
        if use_state:
            df_bhp = pd.DataFrame({"Timestamp": pd.to_datetime(state_p["Timestamp"]),
                                   "Pressure": np.asarray(state_p["Pressure"], float),
                                   "Time": np.asarray(state_p["Time"], float)})
            if state_q:
                df_rate = pd.DataFrame({"Timestamp": pd.to_datetime(state_q["Timestamp"]),
                                        "Rate": np.asarray(state_q["Rate"], float),
                                        "Time": np.asarray(state_q["Time"], float)})
            self.pressure_source = "state.json df_p"
        elif self.bhp_matches_state:
            self.pressure_source = f"{self.bhp_path.name} (identical to state.json df_p)"
        else:
            self.pressure_source = self.bhp_path.name
        self.df_bhp, self.df_rate = df_bhp, df_rate

        self.ti_table = pd.DataFrame(self.state["table"]["ti_table_state"]["data"])
        self.breakpoints = pd.DataFrame(ti["all_breakpoints"])
        self.w_rate = pd.DataFrame(ti["w_rate"])
        missing = [c for c in ("start/hr", "end/hr", "start/timestamp", "end/timestamp", "duration/hr", "status")
                   if c not in self.ti_table.columns]
        if missing:
            sys.exit(f"{aw}: TI table in state.json lacks columns {missing}")

        self.stored_loglog = ti.get("loglog") or {}
        info_path = aw / "loglog_transients" / "_info.csv"
        self.stored_info = pd.read_csv(info_path) if info_path.is_file() else None

        unknown = set(self.ti_table["status"]) - {"flowing", "shutin"}
        if unknown:
            self.notes.append(f"TI statuses {sorted(unknown)} are computed with cal_loglog_inj (only 'shutin' "
                              "uses cal_loglog_shut)")

    def transients(self, include_all):
        rows = []
        use = self.ti_table.index if include_all or "loglog" not in self.ti_table else \
            self.ti_table.index[self.ti_table["loglog"].map(lambda v: v is True or v == 1)]
        ids = [str(self.ti_table.at[i, "id"]) if "id" in self.ti_table else str(i) for i in use]
        # state.json loglog keys are the TI row ids; fall back to enumeration if the stored keys say so
        if self.stored_loglog and not set(ids) & set(self.stored_loglog) and \
                set(self.stored_loglog) == {str(n) for n in range(len(ids))}:
            ids = [str(n) for n in range(len(ids))]
        for pos, key in zip(use, ids):
            row = self.ti_table.loc[pos]
            rows.append({"pos": int(self.ti_table.index.get_loc(pos)), "key": key, "row": row})
        return rows

    def stored_frame(self, key, file_name):
        """The loglog already stored in the dataset for one transient: (pkl frame, state.json frame)."""
        pkl = None
        if file_name and (self.aw / "loglog_transients" / file_name).is_file():
            pkl = safe_read_pickle(self.aw / "loglog_transients" / file_name)
        entry = self.stored_loglog.get(key)
        st = pd.DataFrame(entry["dt_dp_drv"]) if entry and "dt_dp_drv" in entry else None
        return [f[LOGLOG_COLUMNS].astype(float).reset_index(drop=True)
                if isinstance(f, pd.DataFrame) and set(LOGLOG_COLUMNS) <= set(f.columns) else None
                for f in (pkl, st)]


# ----------------------------------------------------------------------------------------
# Transient metadata (file names, _info.csv rows, reference rates) in the app's format
# ----------------------------------------------------------------------------------------

def _last_nonzero_index(values):
    nz = np.nonzero(np.flip(np.asarray(values)))[0]
    return -(int(nz[0]) + 1) if len(nz) else None


def transient_meta(ds, t, weighted_rate):
    """Metadata for one transient: reuse what the dataset already stores, compute what is missing."""
    row = t["row"]
    start = pd.Timestamp(row["start/timestamp"])
    duration = float(row["duration/hr"])
    q = q_prev = 0
    ind = _last_nonzero_index(weighted_rate)
    if ind is not None:                                  # same rule as pta_learn.normalization.normal_calc
        q = weighted_rate[ind]
        q_prev = weighted_rate[ind - 1] if abs(ind - 1) <= len(weighted_rate) else 0
    meta = {"#": t["pos"], "source file": f"{ds.well}_{start.strftime('%Y-%m-%dT%H-%M-%S')}_{int(duration)}.pkl",
            "well": ds.well, "type": row["status"], "start timestamp": start.isoformat(),
            "end timestamp": pd.Timestamp(row["end/timestamp"]).isoformat(), "duration/hr": round(duration, 1),
            "reference rate": _plain(q), "q_": _plain(q_prev)}

    if ds.stored_info is not None and "start timestamp" in ds.stored_info:
        match = ds.stored_info[pd.to_datetime(ds.stored_info["start timestamp"]) == start]
        if len(match) == 1:
            stored = match.iloc[0].to_dict()
            meta["mismatches"] = {k: (stored[k], meta[k]) for k in ("source file", "reference rate", "q_", "type")
                                  if k in stored and not _same_value(stored[k], meta[k])}
            meta.update({k: _plain(v) for k, v in stored.items() if k in INFO_COLUMNS})
    entry = ds.stored_loglog.get(t["key"], {})
    meta["state_extra"] = {k: entry.get(k, d) for k, d in
                           (("q", meta["reference rate"]), ("q_", meta["q_"]), ("type", row["status"]),
                            ("bourdet_dp", False))}
    return meta


def _same_value(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def _plain(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def _json_number(x):
    """Floats the way the app stores them in state.json: integral values as ints, NaN/inf as null."""
    x = float(x)
    if not math.isfinite(x):
        return None
    return int(x) if x.is_integer() and abs(x) < 1e21 else x


# ----------------------------------------------------------------------------------------
# Comparison and timing helpers
# ----------------------------------------------------------------------------------------

def compare_frames(a, b, rtol, atol):
    """Compare two derivative frames; 'equal' needs same columns, shape, dtypes and values."""
    res = {"rows_ref": len(a), "rows_cand": len(b), "max_abs_diff": 0.0, "max_rel_diff": 0.0}
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return {**res, "equal": False, "bit_identical": False, "detail": "different columns or shape",
                "max_abs_diff": float("nan"), "max_rel_diff": float("nan")}
    dtypes_equal = list(a.dtypes.astype(str)) == list(b.dtypes.astype(str))
    if len(a) == 0:
        return {**res, "equal": True, "bit_identical": dtypes_equal,
                "detail": "both empty" + ("" if dtypes_equal else
                                          f" (dtypes {dict(a.dtypes.astype(str))} vs {dict(b.dtypes.astype(str))})")}
    A, B = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    nan_same = np.array_equal(np.isnan(A), np.isnan(B))
    finite = np.isfinite(A) & np.isfinite(B)
    diff = np.abs(A[finite] - B[finite])
    denom = np.abs(B[finite])
    res["max_abs_diff"] = float(diff.max()) if diff.size else 0.0
    res["max_rel_diff"] = float((diff[denom > 0] / denom[denom > 0]).max()) if (denom > 0).any() else 0.0
    bit = nan_same and np.array_equal(A, B, equal_nan=True) and dtypes_equal and a.index.equals(b.index)
    equal = nan_same and dtypes_equal and np.allclose(A, B, rtol=rtol, atol=atol, equal_nan=True)
    detail = "bit-identical" if bit else ("within tolerance" if equal else
                                           "values differ" if dtypes_equal else "dtypes differ")
    return {**res, "equal": bool(equal), "bit_identical": bool(bit), "detail": detail}


def run_both(fn_ref, fn_cand):
    """Call both; an exception counts as a result (equal if both raise the same type)."""
    out = []
    for fn in (fn_ref, fn_cand):
        try:
            out.append((fn(), None))
        except Exception as exc:  # noqa: BLE001 - recorded and compared, not swallowed
            out.append((None, exc))
    return out


def compare_results(res_ref, res_cand, rtol, atol):
    (a, ea), (b, eb) = res_ref, res_cand
    if ea or eb:
        same = ea is not None and eb is not None and type(ea) is type(eb)
        return {"equal": same, "bit_identical": same, "rows_ref": None, "rows_cand": None,
                "max_abs_diff": float("nan"), "max_rel_diff": float("nan"),
                "detail": f"ref raised {type(ea).__name__ if ea else '-'} / cand raised {type(eb).__name__ if eb else '-'}"}
    return compare_frames(a, b, rtol, atol)


def _calibrate(fn, min_time):
    number = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(number):
            fn()
        elapsed = time.perf_counter() - t0
        if elapsed >= min_time or number >= 1 << 20:
            return number
        number = max(number * 2, int(number * min_time / max(elapsed, 1e-9) * 1.2))


def bench_pair(fn_ref, fn_cand, repeats, min_time):
    """Per-call times (s) for both functions, repeats interleaved so drift affects both alike."""
    fn_ref(), fn_cand()                                   # warm-up
    n_ref, n_cand = _calibrate(fn_ref, min_time), _calibrate(fn_cand, min_time)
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


# ----------------------------------------------------------------------------------------
# Scenarios
# ----------------------------------------------------------------------------------------

def densify(df_bhp, step_s, jitter, noise, seed):
    """Denser copy of the pressure series: the original samples plus an (irregular) grid every step_s,
    pressure linearly interpolated, plus optional gauge noise. Transient boundaries stay as in the data."""
    rng = np.random.default_rng(seed)
    T, P = df_bhp["Time"].to_numpy(float), df_bhp["Pressure"].to_numpy(float)
    step_h = step_s / 3600.0
    grid = np.arange(T[0] + step_h, T[-1], step_h)
    if jitter:
        grid = np.clip(grid + rng.uniform(-jitter / 2, jitter / 2, grid.size) * step_h, T[0], T[-1])
    idx = np.searchsorted(T, grid)
    gap = np.minimum(np.abs(grid - T[np.clip(idx - 1, 0, len(T) - 1)]), np.abs(T[np.clip(idx, 0, len(T) - 1)] - grid))
    t = np.union1d(T, grid[gap > 1e-3 * step_h])          # never put a point on top of a real sample
    p = np.interp(t, T, P)
    if noise:
        p = p + rng.normal(0.0, noise, t.size)
    ts = df_bhp["Timestamp"].iloc[0] + pd.to_timedelta((t - T[0]) * 3600.0, unit="s")
    return pd.DataFrame({"Timestamp": ts, "Pressure": p, "Time": t})


def run_scenario(name, ds, df_bhp, transients, ref, cand, args, timing_rows, equality_rows, keep_outputs):
    """Compute, compare and time every transient of one scenario. Returns per-transient outputs."""
    outputs = []
    for t in transients:
        row, status = t["row"], t["row"]["status"]
        L = args.L_shutin if status == "shutin" else args.L_flowing
        call_args = (df_bhp, ds.df_rate, ds.ti_table, ds.breakpoints, ds.w_rate, t["pos"], L)

        ref_frame = ref_exc = cand_frame = cand_exc = df_super = weighted_rate = None
        try:
            (ref_frame, weighted_rate, _), df_super = ref.capture_super(status, *call_args)
        except Exception as exc:  # noqa: BLE001 - recorded and compared
            ref_exc = exc
        try:
            cand_frame = cand.cal_loglog(status, *call_args)[0]
        except Exception as exc:  # noqa: BLE001
            cand_exc = exc
        cmp = compare_results((ref_frame, ref_exc), (cand_frame, cand_exc), args.rtol, args.atol)
        n_points = len(df_super) if df_super is not None else None
        base = {"dataset": ds.name, "scenario": name, "transient": t["key"], "type": status,
                "start": row["start/timestamp"], "duration_hr": float(row["duration/hr"]), "L": L,
                "n_points": n_points,
                "path": None if df_super is None else edge_cases.der_path(df_super)}
        equality_rows.append({**base, "check": "cal_loglog output", **cmp})
        flag = "ok " if cmp["equal"] else "FAIL"
        print(f"    [{flag}] {name:<18} #{t['key']:<3} {status:<8} n={n_points!s:<8} {cmp['detail']}")

        if ref_exc is None and cand_exc is None and not args.no_timing:
            reps = args.repeats if name == "original" else args.stress_repeats
            der_ref, der_cand = bench_pair(lambda: ref.der(df_super, L), lambda: cand.der(df_super, L),
                                           reps, args.min_time)
            pipe_ref, pipe_cand = bench_pair(lambda: ref.cal_loglog(status, *call_args),
                                             lambda: cand.cal_loglog(status, *call_args), reps, args.min_time)
            timing_rows.append({**base, "rows_out": cmp["rows_ref"], "repeats": reps,
                                "der_ref_median_s": statistics.median(der_ref), "der_cand_median_s": statistics.median(der_cand),
                                "der_ref_best_s": min(der_ref), "der_cand_best_s": min(der_cand),
                                "pipeline_ref_median_s": statistics.median(pipe_ref),
                                "pipeline_cand_median_s": statistics.median(pipe_cand),
                                "pipeline_ref_best_s": min(pipe_ref), "pipeline_cand_best_s": min(pipe_cand)})
            tr = timing_rows[-1]
            print(f"           der {tr['der_ref_median_s']*1e3:9.3f} ms -> {tr['der_cand_median_s']*1e3:9.3f} ms "
                  f"(x{tr['der_ref_median_s']/tr['der_cand_median_s']:.2f}) | cal_loglog "
                  f"{tr['pipeline_ref_median_s']*1e3:9.3f} ms -> {tr['pipeline_cand_median_s']*1e3:9.3f} ms "
                  f"(x{tr['pipeline_ref_median_s']/tr['pipeline_cand_median_s']:.2f})")

        if keep_outputs:
            outputs.append({"t": t, "ref": (ref_frame, ref_exc), "cand": (cand_frame, cand_exc),
                            "weighted_rate": [] if weighted_rate is None else list(weighted_rate)})

        if name == "original" and df_super is not None:      # smoothing-factor sweep on the same input
            for L_sweep in args.L_sweep:
                c = compare_results(*run_both(lambda: ref.der(df_super, L_sweep), lambda: cand.der(df_super, L_sweep)),
                                    args.rtol, args.atol)
                equality_rows.append({**base, "L": L_sweep, "check": "der L-sweep", **c})
                if not c["equal"]:
                    print(f"    [FAIL] L-sweep #{t['key']} L={L_sweep}: {c['detail']}")
    return outputs


# ----------------------------------------------------------------------------------------
# Writing app-loadable outputs
# ----------------------------------------------------------------------------------------

def write_app_outputs(ds, outputs, which, dest_aw, outputs_only=False):
    """Dataset copy with loglog_transients/ and state.json regenerated from one implementation's results.
    dest_aw may be the dataset's own _aw folder (synthetic datasets are filled in place)."""
    in_place = Path(dest_aw).resolve() == ds.aw.resolve()
    if not in_place:
        if dest_aw.exists():
            shutil.rmtree(dest_aw)
        if outputs_only:
            dest_aw.mkdir(parents=True)
        else:
            shutil.copytree(ds.aw, dest_aw, ignore=shutil.ignore_patterns("loglog_transients"))
    ll_dir = dest_aw / "loglog_transients"
    if in_place and ll_dir.exists():
        shutil.rmtree(ll_dir)
    ll_dir.mkdir(parents=True, exist_ok=True)

    state = copy.deepcopy(ds.state)
    loglog = state["store"]["ti_store"].setdefault("loglog", {})
    info_rows, written = [], {}
    for o in outputs:
        frame, exc = o[which]
        if exc is not None:
            continue
        meta = transient_meta(ds, o["t"], o["weighted_rate"])
        dt_dp_drv = frame[LOGLOG_COLUMNS].reset_index(drop=True)
        dt_dp_drv.to_pickle(ll_dir / meta["source file"])
        written[o["t"]["key"]] = ll_dir / meta["source file"]
        info_rows.append({k: meta[k] for k in INFO_COLUMNS})
        entry = loglog.get(o["t"]["key"], {})
        new_entry = {"dt_dp_drv": {c: [_json_number(v) for v in dt_dp_drv[c]] for c in LOGLOG_COLUMNS},
                     **meta["state_extra"]}
        new_entry.update({k: v for k, v in entry.items() if k not in new_entry})
        loglog[o["t"]["key"]] = new_entry
    stored_info = ds.aw / "loglog_transients" / "_info.csv"            # keep the app's line endings
    newline = "\r\n" if stored_info.is_file() and b"\r\n" in stored_info.read_bytes() else "\n"
    pd.DataFrame(info_rows, columns=INFO_COLUMNS).to_csv(ll_dir / "_info.csv", index=False, lineterminator=newline)
    (dest_aw / "state.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    return dest_aw, written


# ----------------------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------------------

def _ms(x):
    return f"{x * 1e3:.3f}"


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
    g = timing.groupby(["dataset", "scenario"], sort=False)
    tot = g.agg(transients=("transient", "count"), n_points=("n_points", "sum"),
                der_ref_s=("der_ref_median_s", "sum"), der_cand_s=("der_cand_median_s", "sum"),
                pipeline_ref_s=("pipeline_ref_median_s", "sum"),
                pipeline_cand_s=("pipeline_cand_median_s", "sum")).reset_index()
    tot["der_saved_s"] = tot["der_ref_s"] - tot["der_cand_s"]
    tot["der_speedup"] = tot["der_ref_s"] / tot["der_cand_s"]
    tot["pipeline_saved_s"] = tot["pipeline_ref_s"] - tot["pipeline_cand_s"]
    tot["pipeline_speedup"] = tot["pipeline_ref_s"] / tot["pipeline_cand_s"]
    return tot


def write_report(out, run_info, datasets_info, timing, equality, totals):
    lines = ["# Bourdet derivative stress test", "",
             f"Run {run_info['started']} on {run_info['environment']['platform']} "
             f"(Python {run_info['environment']['python']}, numpy {run_info['environment']['numpy']}, "
             f"pandas {run_info['environment']['pandas']}, {run_info['environment']['cpu_count']} CPUs).", "",
             f"Command: `{run_info['command']}`", "", "## Implementations", "",
             "| Role | Version | der | Source | bourdet_derivative.py sha256 |", "|---|---|---|---|---|"]
    for impl in run_info["implementations"]:
        lines.append(f"| {impl['role']} | {impl['version']} | {impl['der_kind']} | {impl['origin']} | "
                     f"`{impl['bourdet_derivative_sha256'][:16]}…` |")
    verdict = "PASS" if equality["equal"].all() else "FAIL"
    lines += ["", f"## Verdict: **{verdict}**", "",
              f"{int(equality['equal'].sum())} of {len(equality)} equality checks passed "
              f"({int(equality['bit_identical'].sum())} bit-identical); tolerance rtol={run_info['args']['rtol']}, "
              f"atol={run_info['args']['atol']}.", ""]
    fails = equality[~equality["equal"]]
    if len(fails):
        lines += ["Failed checks:", "", _md_table(fails[["dataset", "scenario", "check", "transient", "L", "detail",
                                                        "max_abs_diff"]], ".3g"), ""]

    if not totals.empty:
        lines += ["## Speed-up totals", "",
                  "Sums of per-transient median times. `der` is the changed function; `cal_loglog` is the full "
                  "per-transient call (superposition + derivative).", "",
                  "| Dataset | Scenario | Transients | Points | der public (ms) | der repo (ms) | der saved (ms) | "
                  "der speed-up | cal_loglog public (ms) | cal_loglog repo (ms) | cal_loglog speed-up |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in totals.iterrows():
            lines.append(f"| {r['dataset']} | {r['scenario']} | {r['transients']} | {int(r['n_points'])} | "
                         f"{_ms(r['der_ref_s'])} | {_ms(r['der_cand_s'])} | {_ms(r['der_saved_s'])} | "
                         f"x{r['der_speedup']:.2f} | {_ms(r['pipeline_ref_s'])} | {_ms(r['pipeline_cand_s'])} | "
                         f"x{r['pipeline_speedup']:.2f} |")
        lines.append("")

    for d in datasets_info:
        lines += [f"## Dataset `{d['name']}`", "", f"- Path: `{d['aw']}`",
                  f"- Well `{d['well']}`; pressure from {d['pressure_source']} "
                  f"({d['n_pressure_points']} points, {d['time_span_hr']:.1f} h); rate file `{d['rate_file']}`",
                  f"- TI table: {d['ti_rows']} transients, {d['computed']} computed "
                  f"(L flowing={run_info['args']['L_flowing']}, L shut-in={run_info['args']['L_shutin']})",
                  "- App-loadable outputs: " + ", ".join(f"`{p}`" for p in d["outputs"])]
        lines += [f"- Note: {n}" for n in d["notes"]]
        if d["stored"]:
            lines += ["", "Recomputed loglogs vs the loglogs already stored in the input dataset "
                      "(informational; the pass/fail check is public vs repo):", "",
                      _md_table(pd.DataFrame(d["stored"]).fillna(""))]
        if d["files"]:
            lines += ["", "Written outputs, public vs repo: " + d["files"]]
        t = timing[timing["dataset"] == d["name"]] if not timing.empty else timing
        if not t.empty:
            tt = t.assign(**{"der public (ms)": t["der_ref_median_s"] * 1e3, "der repo (ms)": t["der_cand_median_s"] * 1e3,
                             "der speed-up": t["der_ref_median_s"] / t["der_cand_median_s"],
                             "cal_loglog public (ms)": t["pipeline_ref_median_s"] * 1e3,
                             "cal_loglog repo (ms)": t["pipeline_cand_median_s"] * 1e3,
                             "cal_loglog speed-up": t["pipeline_ref_median_s"] / t["pipeline_cand_median_s"]})
            lines += ["", "Per-transient timings (median of repeats):", "",
                      _md_table(tt[["scenario", "transient", "type", "n_points", "rows_out", "der public (ms)",
                                    "der repo (ms)", "der speed-up", "cal_loglog public (ms)", "cal_loglog repo (ms)",
                                    "cal_loglog speed-up"]])]
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="See bourdet_validation/README.md for details.")
    p.add_argument("paths", nargs="+", help="dataset folder(s), _aw folder(s) or parent folder(s) to search")
    p.add_argument("--out", help="output folder (default: bourdet_validation/results/<timestamp>)")
    p.add_argument("--reference-version", default="latest",
                   help="public pta-learn version to compare against (default: latest on PyPI)")
    p.add_argument("--reference-src", help="path to a public pta_learn package folder to use as the reference")
    p.add_argument("--candidate-src", default=str(REPO_ROOT / "pta_learn"),
                   help="pta_learn package folder with the new der (default: this repository)")
    p.add_argument("--cache-dir", default="~/.cache/pta-learn-bourdet-validation", help="where downloaded wheels go")
    p.add_argument("--L-flowing", type=float, default=0.2, help="L for flowing transients (app default 0.2)")
    p.add_argument("--L-shutin", type=float, default=0.1, help="L for shut-in transients (app default 0.1)")
    p.add_argument("--L-sweep", default="0.05,0.1,0.2,0.3,0.5,1.0",
                   help="extra L values checked with der on the original data ('' to skip)")
    p.add_argument("--densify", default="1min,10s",
                   help="stress scenarios: pressure resampled to these steps, e.g. '1min,10s,1s' ('' to skip)")
    p.add_argument("--jitter", type=float, default=0.5, help="random jitter of densified samples, fraction of step")
    p.add_argument("--noise", type=float, default=0.001, help="gauge noise std added to densified pressure")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=7, help="timing repeats on the original data")
    p.add_argument("--stress-repeats", type=int, default=3, help="timing repeats on densified data")
    p.add_argument("--min-time", type=float, default=0.02, help="minimum seconds per timing sample")
    p.add_argument("--no-timing", action="store_true", help="only check equality")
    p.add_argument("--rtol", type=float, default=1e-12)
    p.add_argument("--atol", type=float, default=0.0)
    p.add_argument("--all-transients", action="store_true",
                   help="also compute TI rows whose 'loglog' flag is off")
    p.add_argument("--pressure-source", choices=["auto", "pkl", "state"], default="auto",
                   help="auto: BHP pkl if it equals state.json df_p, else df_p")
    p.add_argument("--outputs-only", action="store_true",
                   help="write only loglog_transients/ and state.json instead of copying the whole _aw folder")
    p.add_argument("--synthetic", default="all",
                   help="synthetic models to build on each dataset: 'all', 'none' or a comma list of "
                        + ", ".join(synthetic.MODELS))
    p.add_argument("--synthetic-noise", type=float, default=0.0, help="gauge noise std added to synthetic pressure")
    p.add_argument("--fuzz", type=int, default=3000, help="random edge-case inputs (0 to skip)")
    p.add_argument("--no-edge-cases", action="store_true", help="skip the edge-case suite")
    args = p.parse_args(argv)
    if args.synthetic == "all":
        args.synthetic = list(synthetic.MODELS)
    elif args.synthetic in ("none", ""):
        args.synthetic = []
    else:
        args.synthetic = [m.strip() for m in args.synthetic.split(",") if m.strip()]
        unknown = set(args.synthetic) - set(synthetic.MODELS)
        if unknown:
            p.error(f"unknown synthetic models {sorted(unknown)}; choose from {list(synthetic.MODELS)}")
    args.L_sweep = [float(x) for x in args.L_sweep.split(",") if x.strip()]
    args.densify = [s.strip() for s in args.densify.split(",") if s.strip()]
    return args


# ----------------------------------------------------------------------------------------
# Synthetic datasets and per-dataset processing
# ----------------------------------------------------------------------------------------

DERIVED_GROUPS = {"performance indicators", "PTA features"}     # _info.csv groups computed from loglogs


def _rewrite_info_csv(path, keep_row, edit_row=None):
    import csv
    raw = path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    rows = list(csv.reader(raw.decode("utf-8").splitlines()))
    header, body = rows[0], rows[1:]
    kept, removed = [], []
    for r in body:
        rec = dict(zip(header, r))
        if keep_row(rec):
            if edit_row:
                rec = edit_row(rec)
            kept.append([rec.get(h, "") for h in header])
        else:
            removed.append(rec)
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator=newline).writerows([header] + kept)
    return removed


def build_synthetic_dataset(ds, model, fit, steps, args, dest_root):
    """Copy of the dataset with the pressure replaced by a synthetic response (loglogs filled in later)."""
    description, shape, _ = synthetic.MODELS[model]
    name = f"{ds.name}__synthetic_{model}"
    dest_aw = dest_root / name / "_aw"
    if dest_aw.parent.exists():
        shutil.rmtree(dest_aw.parent)
    shutil.copytree(ds.aw, dest_aw, ignore=shutil.ignore_patterns("loglog_transients"))
    (dest_aw / "loglog_transients").mkdir()

    time_h = ds.df_bhp["Time"].to_numpy(float)
    pressure = synthetic.synthetic_pressure(model, fit, time_h, steps, noise=args.synthetic_noise, seed=args.seed)
    t0 = ds.df_bhp["Timestamp"].iloc[0]

    original = safe_read_pickle(ds.bhp_path)
    index = pd.DatetimeIndex(ds.df_bhp["Timestamp"], name=original.index.name)
    pd.Series(pressure, index=index, name=original.name).to_pickle(dest_aw / ds.bhp_path.name)

    # resampled display copies of the pressure: same timestamps, values from the synthetic series
    stem = ds.bhp_path.stem
    for f in sorted((dest_aw / "resampled").glob(f"{stem}_*.pkl")) if (dest_aw / "resampled").is_dir() else []:
        try:
            half_bin = pd.to_timedelta(f.stem[len(stem) + 1:]) / 2
            r = safe_read_pickle(f)
            at = ((r.index - half_bin) - t0).total_seconds().to_numpy() / 3600
            pd.Series(np.interp(at, time_h, pressure), index=r.index, name=r.name).to_pickle(f)
        except (ValueError, AttributeError):
            f.unlink()

    # results computed from the old loglogs no longer apply: drop them
    removed = []
    if (dest_aw / "_info.csv").is_file():
        plabel = ds.bhp_path.stem[len(ds.well) + 1:]
        removed = _rewrite_info_csv(
            dest_aw / "_info.csv", keep_row=lambda r: r.get("group") not in DERIVED_GROUPS,
            edit_row=lambda r: {**r, "comment": f"synthetic {model}: {description} (bourdet_validation)"}
            if r.get("label") == plabel else r)
    removed_labels = {r.get("label") for r in removed}
    for r in removed:
        (dest_aw / f"{r.get('well', ds.well)}_{r.get('label')}.pkl").unlink(missing_ok=True)
    sp = dest_aw / "stable_patterns"
    if sp.is_dir():
        for f in sp.glob("*.pkl"):
            f.unlink()
        if (sp / "_info.csv").is_file():
            _rewrite_info_csv(sp / "_info.csv", keep_row=lambda r: False)

    state = copy.deepcopy(ds.state)
    ti = state["store"]["ti_store"]
    ti["df_p"] = {"Timestamp": [t.isoformat() for t in ds.df_bhp["Timestamp"]],
                  "Pressure": [_json_number(v) for v in pressure],
                  "Time": [_json_number(v) for v in time_h]}
    store = state["store"]
    for key in ("pr_data_store", "pr_figure_store"):
        if key in store:
            store[key] = {}
    if "pr_result_table_state" in state.get("table", {}):
        state["table"]["pr_result_table_state"] = {"data": [], "selected_rows": []}
    figures = state.get("figure", {})
    trace_name = f"{ds.bhp_path.stem[len(ds.well) + 1:]}@{ds.well}"
    for key, value in list(figures.items()):
        try:
            fig = json.loads(value)
        except (TypeError, ValueError):
            continue
        if key in ("loglog_fig", "pr_fig"):
            fig["data"] = []
        else:
            fig["data"] = [tr for tr in fig.get("data", []) if tr.get("name", "").split("@")[0] not in removed_labels]
            for tr in fig["data"]:
                if tr.get("name") == trace_name and len(tr.get("y") or []) == len(pressure):
                    tr["y"] = [_json_number(v) for v in pressure]
        figures[key] = json.dumps(fig, separators=(",", ":"), ensure_ascii=False)
    (dest_aw / "state.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    return dest_aw, description, shape


def compare_with_stored(ds, outputs):
    """Recomputed loglogs (public and repo) vs the loglogs stored in the dataset's files."""
    rows = []
    for o in outputs:
        meta = transient_meta(ds, o["t"], o["weighted_rate"])
        pkl, st = ds.stored_frame(o["t"]["key"], meta["source file"])
        entry = {"transient": o["t"]["key"], "type": o["t"]["row"]["status"], "file": meta["source file"]}
        for impl_label, (frame, _exc) in (("public", o["ref"]), ("repo", o["cand"])):
            for store_label, stored in (("stored pkl", pkl), ("stored state.json", st)):
                col = f"{impl_label} vs {store_label}"
                if stored is None or frame is None:
                    entry[col] = "not stored" if stored is None else "not computed"
                    continue
                c = compare_frames(frame[LOGLOG_COLUMNS].reset_index(drop=True).astype(float), stored, 1e-12, 0)
                entry[col] = "same" if c["equal"] else f"differs (max abs {c['max_abs_diff']:.4g})"
        if meta.get("mismatches"):
            entry["metadata"] = "; ".join(f"{k}: stored {a} vs computed {b}" for k, (a, b) in meta["mismatches"].items())
        rows.append(entry)
    return rows


def process_dataset(ds, kind, ref, cand, args, out, timing_rows, equality_rows, scenarios=True):
    transients = ds.transients(args.all_transients)
    print(f"\nDataset {ds.name} ({ds.aw})\n  pressure: {ds.pressure_source}, {len(ds.df_bhp)} points; "
          f"{len(transients)} of {len(ds.ti_table)} TI transients")
    for n in ds.notes:
        print(f"  ! {n}")

    outputs = run_scenario("original", ds, ds.df_bhp, transients, ref, cand, args,
                           timing_rows, equality_rows, keep_outputs=True)
    if scenarios:
        for step in args.densify:
            step_s = pd.to_timedelta(step).total_seconds()
            dense = densify(ds.df_bhp, step_s, args.jitter, args.noise, args.seed)
            print(f"  densified to {step} ({len(dense)} points)")
            run_scenario(f"densified-{step}", ds, dense, transients, ref, cand, args,
                         timing_rows, equality_rows, keep_outputs=False)

    info = {"name": ds.name, "kind": kind, "aw": str(ds.aw), "well": ds.well, "pressure_source": ds.pressure_source,
            "n_pressure_points": len(ds.df_bhp),
            "time_span_hr": float(ds.df_bhp["Time"].iloc[-1] - ds.df_bhp["Time"].iloc[0]),
            "rate_file": ds.rate_path.name, "ti_rows": len(ds.ti_table), "computed": len(transients),
            "notes": list(ds.notes), "outputs": [], "files": ""}

    if kind == "real":
        dest_root = out / "datasets"
        aw_ref, files_ref = write_app_outputs(ds, outputs, "ref", dest_root / f"{ds.name}__{ref.tag}" / "_aw",
                                              args.outputs_only)
        aw_cand, files_cand = write_app_outputs(ds, outputs, "cand", dest_root / f"{ds.name}__{cand.tag}" / "_aw",
                                                args.outputs_only)
        info["stored"] = compare_with_stored(ds, outputs)
        info["outputs"] = [str(aw_ref.parent), str(aw_cand.parent)]
    else:
        # synthetic: the dataset itself gets the public loglogs (as the app would compute them); the repo
        # results are then checked against those written files
        aw_ref, files_ref = write_app_outputs(ds, outputs, "ref", ds.aw)
        ds.stored_loglog = json.loads((ds.aw / "state.json").read_text(encoding="utf-8"))["store"]["ti_store"]["loglog"]
        ds.stored_info = pd.read_csv(ds.aw / "loglog_transients" / "_info.csv")
        aw_cand, files_cand = write_app_outputs(ds, outputs, "cand", out / "tmp_repo_outputs" / ds.name / "_aw",
                                                outputs_only=True)
        info["stored"] = compare_with_stored(ds, outputs)
        info["outputs"] = [str(ds.aw.parent)]

    same_files = [k for k in files_ref if k in files_cand and files_ref[k].read_bytes() == files_cand[k].read_bytes()]
    state_ref = json.loads((aw_ref / "state.json").read_text(encoding="utf-8"))
    state_cand = json.loads((aw_cand / "state.json").read_text(encoding="utf-8"))
    same_state = state_ref == state_cand
    files_ok = len(same_files) == len(files_ref) == len(files_cand) and same_state
    info["files"] = (f"{len(same_files)} of {len(files_ref)} loglog pkl files byte-identical; "
                     f"state.json {'identical' if same_state else 'DIFFERENT'}")
    equality_rows.append({"dataset": ds.name, "scenario": "original", "check": "written app files", "transient": "all",
                          "equal": files_ok, "bit_identical": files_ok, "detail": info["files"]})
    if kind != "real":
        shutil.rmtree(out / "tmp_repo_outputs" / ds.name, ignore_errors=True)
    print("  outputs: " + "\n           ".join(info["outputs"]) + f"\n  {info['files']}")
    for e in info["stored"]:
        bad = {k: v for k, v in e.items() if str(v).startswith("differs")}
        if bad:
            print(f"  ! stored loglog #{e['transient']} ({e['file']}) differs from the recomputed one: {bad}")
    return info, outputs


def main(argv=None):
    args = parse_args(argv)
    started = datetime.now(timezone.utc)
    out = Path(args.out or HERE / "results" / started.strftime("%Y%m%d-%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / OUTPUT_MARKER).write_text("Output of bourdet_validation/run_validation.py; skipped by dataset search.\n")

    candidate_src = Path(args.candidate_src).resolve()
    print("Resolving implementations")
    ref_src, ref_version, ref_origin = resolve_reference(args, candidate_src)
    ref = Implementation("reference", ref_src, ref_version, ref_origin)
    cand_version = _src_version(candidate_src)
    git = _git_describe() if REPO_ROOT in candidate_src.parents else None
    cand = Implementation("candidate", candidate_src, cand_version + (f"+git.{git}" if git else ""),
                          f"{candidate_src}" + (f" (git {git})" if git else ""))
    for impl in (ref, cand):
        print(f"  {impl.label}: {impl.origin}")
    if ref.sha256 == cand.sha256:
        print("  ! reference and candidate bourdet_derivative.py are identical: this only checks the harness")

    datasets = find_datasets(args.paths)
    print(f"Found {len(datasets)} dataset(s)")
    timing_rows, equality_rows, datasets_info, plot_data = [], [], [], {}
    used_names = set()
    for aw in datasets:
        ds = Dataset(aw, args.pressure_source)
        while ds.name in used_names:
            ds.name += "_"
        used_names.add(ds.name)
        info, outputs = process_dataset(ds, "real", ref, cand, args, out, timing_rows, equality_rows)
        datasets_info.append(info)
        plot_data[ds.name] = {"transients": report_html.plot_payload(outputs)}

        if not args.synthetic:
            continue
        try:
            steps = synthetic.rate_steps(ds.w_rate)
            fit = synthetic.fit_radial(ds.df_bhp["Time"].to_numpy(float), ds.df_bhp["Pressure"].to_numpy(float), steps)
        except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
            print(f"  ! cannot build synthetic datasets for {ds.name}: {exc}")
            continue
        fit_text = (f"radial fit of {ds.name}: pressure scale A={fit['A']:.4g}, skin={fit['skin']:.3g}, "
                    f"rmse={fit['rmse']:.3g} over a {fit['pressure_range']:.4g} pressure range")
        print(f"\nSynthetic datasets on {ds.name}: {fit_text}")
        for model in args.synthetic:
            dest_aw, description, shape = build_synthetic_dataset(ds, model, fit, steps, args, out / "synthetic_datasets")
            sds = Dataset(dest_aw, "pkl")
            sds.name = dest_aw.parent.name
            info, outputs = process_dataset(sds, "synthetic", ref, cand, args, out, timing_rows, equality_rows,
                                             scenarios=False)
            info.update({"model": model, "model_description": description, "shape": shape, "fit": fit_text})
            datasets_info.append(info)
            plot_data[sds.name] = {"model": model, "shape": shape, "transients": report_html.plot_payload(outputs)}
        shutil.rmtree(out / "tmp_repo_outputs", ignore_errors=True)

    edge_named, fuzz_summary, fuzz_failures = [], {}, []
    if not args.no_edge_cases:
        print("\nEdge cases")
        edge_named, fuzz_summary, fuzz_failures = edge_cases.run_all(ref, cand, fuzz=args.fuzz, seed=args.seed)
        for r in edge_named:
            flag = "ok " if r["status"].startswith("identical") else "FAIL"
            print(f"    [{flag}] {r['case']:<46} {r['path']:<19} {r['detail']}")
        if fuzz_summary.get("count"):
            print(f"    random inputs: {fuzz_summary['identical']}/{fuzz_summary['count']} identical "
                  f"({fuzz_summary['vectorized_path']} vectorized, {fuzz_summary['loop_short']} short-input loop, "
                  f"{fuzz_summary['loop_fallback']} loop fallback)")
        for r in fuzz_failures[:20]:
            print(f"    [FAIL] {r['case']} {r['description']} L={r['L']}: {r['detail']}")
        pd.DataFrame(edge_named + fuzz_failures).to_csv(out / "edge_cases.csv", index=False)

    timing = pd.DataFrame(timing_rows)
    equality = pd.DataFrame(equality_rows)
    for frame, cols in ((timing, ("n_points", "rows_out")), (equality, ("n_points", "rows_ref", "rows_cand"))):
        for c in cols:
            if c in frame:
                frame[c] = frame[c].astype("Int64")
    totals = timing_totals(timing)
    timing.to_csv(out / "timing.csv", index=False)
    equality.to_csv(out / "equality.csv", index=False)
    totals.to_csv(out / "timing_totals.csv", index=False)
    edges_ok = all(r["status"].startswith("identical") for r in edge_named) and not fuzz_failures
    passed = bool(equality["equal"].all()) and edges_ok
    run_info = {"started": started.isoformat(timespec="seconds"),
                "command": " ".join([Path(sys.argv[0]).name] + (argv if argv is not None else sys.argv[1:])),
                "args": {k: v for k, v in vars(args).items()},
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                                "platform": platform.platform(), "processor": platform.processor(),
                                "cpu_count": os.cpu_count()},
                "implementations": [ref.info(), cand.info()],
                "datasets": datasets_info,
                "totals": totals.to_dict(orient="records"),
                "edge_cases": {"named": edge_named, "fuzz": fuzz_summary, "fuzz_failures": fuzz_failures},
                "passed": passed}
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
    write_report(out, run_info, datasets_info, timing, equality, totals)
    report = report_html.write(out, run_info, datasets_info, timing, equality, totals, edge_named, fuzz_summary, plot_data)

    print("\nTotals (sum of per-transient medians):")
    for _, r in totals.iterrows():
        print(f"  {r['dataset'][:44]:<44} {r['scenario']:<16} n={int(r['n_points']):<9} "
              f"der {_ms(r['der_ref_s'])} ms -> {_ms(r['der_cand_s'])} ms (x{r['der_speedup']:.2f}) "
              f"| cal_loglog x{r['pipeline_speedup']:.2f}")
    verdict = "PASS" if passed else "FAIL"
    print(f"\n{verdict}: {int(equality['equal'].sum())}/{len(equality)} result checks, "
          f"{sum(r['status'].startswith('identical') for r in edge_named)}/{len(edge_named)} edge cases, "
          f"{fuzz_summary.get('identical', 0)}/{fuzz_summary.get('count', 0)} random inputs identical.")
    print(f"Report: {report}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
