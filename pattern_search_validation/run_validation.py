#!/usr/bin/env python
"""
Validate the faster PatternRecognition pattern search (get_interval / get_stable_pattern) against public pta-learn.

The pattern search tries every subset of a group's transients (2^N of them) to find a flow regime they share.
This repository scores the subsets with NumPy instead of one pandas loop per subset. The script runs public
pta-learn (latest PyPI release by default) and this repository side by side on the same detect_features output
and requires identical results: the recognized flag, the stable-pattern table, the per-transient confidence and
the printed search log. It times both. Inputs:

* the reference transients in data/*_loglog_transient*.csv;
* optional folders given on the command line (CSV groups, app datasets with loglog transients, or CSV files that
  already hold detect_features output with a Regime column);
* synthetic groups with many derivative slopes and eight well-test models, and stress variants (synthetic.py);
* detection-level groups that reach the search's worst case (no shared pattern) for 4 to 14 transients;
* edge cases and random inputs on get_interval / get_stable_pattern (edge_cases.py).

detect_features (unchanged here) runs once per group with public pta-learn; both searches get that output.
The repository's opt-in search='greedy' is run too and reported separately: it is not expected to match.

Writes pattern_search_validation_report.html, pattern_search_validation_summary.md, CSV tables and run_info.json; see README.md. Exit code 0 when every check
passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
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
os.environ.setdefault("PYTHONWARNINGS", "ignore")       # worker processes inherit it
# numba's on-disk cache stores the module name a kernel was compiled under; the implementations are imported
# under other names than pta_learn, so they get a cache folder of their own (before numba loads).
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path("~/.cache/pta-learn-pattern-search-validation/numba").expanduser()))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import edge_cases  # noqa: E402
import report_html  # noqa: E402
import synthetic  # noqa: E402

COLUMNS = ["Time", "Pressure", "Derivative"]
CHANGED_FILES = ("pattern_recognition.py",)
OUTPUT_MARKER = "PATTERN_SEARCH_VALIDATION_OUTPUT"
REGIME_NAMES = ["Radial", "Linear-up", "Linear-down", "Boundary", "WBS"]
PATTERN_COLUMNS = ["Radial", "Linear-up", "Linear-down"]


# ----------------------------------------------------------------------------------------
# Loading the two pta-learn implementations side by side
# ----------------------------------------------------------------------------------------

class Implementation:
    """One pta-learn source tree imported as ``_pta_learn_<role>``.

    A stub package in ``stub_root`` points its ``__path__`` at the source folder, so pta-learn's own
    ``__init__`` is not run and both trees load in one process. ``stub_root`` is also put on PYTHONPATH,
    so worker processes (detect_features for the inputs) can import the same modules.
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
        self.pr = importlib.import_module(f"{self.alias}.pattern_recognition")
        self.has_greedy = "search" in inspect.signature(self.pr.PatternRecognition.get_interval).parameters
        self.fast = hasattr(self.pr, "_SubsetSearch")
        h = hashlib.sha256()
        for f in CHANGED_FILES:
            h.update((self.src / f).read_bytes())
        self.sha256 = h.hexdigest()
        self.kind = "subsets scored with NumPy" + (", opt-in greedy" if self.has_greedy else "") if self.fast \
            else "one pandas loop per subset"
        self.label = f"{'public' if role == 'reference' else 'repo'} pta-learn {version} ({self.kind})"

    def info(self):
        return {"role": self.role, "version": self.version, "origin": self.origin, "src": str(self.src),
                "pattern search": self.kind, "sha256 (pattern_recognition.py)": self.sha256}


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
# Inputs: groups of transients (Time, Pressure, Derivative) or of detect_features output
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


def _as_detection(df):
    """A CSV that already holds detect_features output (Time and Regime columns): (output, distance)."""
    out = df.copy()
    if "Log_time" not in out:
        out["Log_time"] = np.log10(out["Time"].astype(float))
    if "Log_pressure_derivative" not in out:
        d = out["Pressure_derivative"] if "Pressure_derivative" in out else out.get("Derivative", 1.0)
        out["Log_pressure_derivative"] = np.log10(np.asarray(d, float) * np.ones(len(out)))
    return out, pd.DataFrame(np.zeros((1, 5)), columns=synthetic.DISTANCE_COLUMNS)


def group(name, kind, scenario, frames=None, description="", expected="", source="", manifest=None, pairs=None):
    """frames: raw transients for detect_features; pairs: detect_features output (output, distance) already."""
    return {"name": name, "kind": kind, "scenario": scenario, "frames": frames, "pairs": pairs,
            "description": description, "expected": expected, "source": source, "manifest": manifest or [],
            "transients": len(frames if frames is not None else pairs)}


def repo_groups():
    out = []
    for case, expected in (("Stable_Pattern", "stable pattern"), ("Changing_Pattern", "changing pattern")):
        files = sorted((REPO_ROOT / "data").glob(f"{case}_loglog_transient*.csv"))
        if files:
            out.append(group(f"repo_{case}", "reference", "original", [_as_transient(pd.read_csv(f), f) for f in files],
                             f"data/{case}_loglog_transient*.csv from the repository", expected,
                             ", ".join(f"data/{f.name}" for f in files)))
    return out


def _state_loglogs(aw):
    """Loglogs stored in state.json (store.ti_store.loglog[*].dt_dp_drv), in TI-table order when possible."""
    state = json.loads((aw / "state.json").read_text(encoding="utf-8"))
    stored = (state.get("store", {}).get("ti_store", {}) or {}).get("loglog") or {}
    frames = []
    for key, entry in stored.items():
        if isinstance(entry, dict) and "dt_dp_drv" in entry:
            frames.append((key, pd.DataFrame(entry["dt_dp_drv"])))
    return frames


def _app_dataset_group(aw, ref):
    """<dataset>/_aw: loglog_transients/*.pkl in _info.csv order, else the loglogs stored in state.json."""
    lt = aw / "loglog_transients"
    name = aw.parent.name if aw.name == "_aw" else aw.name
    frames, source = [], ""
    if lt.is_dir():
        info = lt / "_info.csv"
        files = []
        if info.is_file():
            tab = pd.read_csv(info)
            col = next((c for c in ("source file", "file", "name") if c in tab.columns), None)
            if col:
                files = [lt / str(v) for v in tab[col] if (lt / str(v)).is_file()]
        files = files or sorted(lt.glob("*.pkl"))
        for f in files:
            obj = safe_read_pickle(f)
            if isinstance(obj, pd.DataFrame):
                frames.append(_as_transient(obj, f))
        source = f"{lt} ({len(frames)} loglog files)"
    if not frames and (aw / "state.json").is_file():
        frames = [_as_transient(f, f"{aw}/state.json loglog {k}") for k, f in _state_loglogs(aw)]
        source = f"{aw / 'state.json'} (stored loglogs)"
    if not frames:
        sys.exit(f"{aw}: no loglog transients stored (loglog_transients/*.pkl or loglogs in state.json). Compute "
                 "the loglogs in the app first, or run bourdet_validation on the dataset: it writes app-loadable "
                 "copies with loglog_transients/.")
    return group(f"data_{name}", "real", "original", frames, f"app dataset {name}: {len(frames)} loglog transients",
                 "", source)


def _csv_group(name, csvs, where):
    tables = [pd.read_csv(f) for f in csvs]
    if all("Regime" in t.columns and "Time" in t.columns for t in tables):
        return group(name, "real", "detections", pairs=[_as_detection(t) for t in tables],
                     description=f"detect_features output (Regime column) in {where}", source=str(where))
    return group(name, "real", "original", [_as_transient(t, f) for t, f in zip(tables, csvs)], f"CSV folder {where}",
                 "", str(where))


def path_groups(paths, ref):
    out = []
    for p in map(Path, paths):
        if not p.exists():
            sys.exit(f"Not found: {p}")
        if p.is_file() and p.suffix == ".csv":
            out.append(_csv_group(f"data_{p.stem}", [p], p))
            continue
        if p.name == "_aw" or (p / "loglog_transients").is_dir() or (p / "state.json").is_file():
            aws = [p]
        elif (p / "_aw").is_dir():
            aws = [p / "_aw"]
        else:
            aws = sorted({x.parent for pat in ("_aw/state.json", "_aw/loglog_transients") for x in p.rglob(pat)})
        aws = [a for a in aws if not any((parent / OUTPUT_MARKER).exists() for parent in a.parents)]
        if aws:
            out += [_app_dataset_group(a, ref) for a in aws]
            continue
        csvs = [f for f in sorted(p.glob("*.csv")) if f.name != "manifest.csv"]
        if csvs:
            out.append(_csv_group(f"data_{p.name}", csvs, p))
            continue
        for sub in sorted(d for d in p.iterdir() if d.is_dir()):
            csvs = [f for f in sorted(sub.glob("*.csv")) if f.name != "manifest.csv"]
            if csvs:
                out.append(_csv_group(f"data_{p.name}_{sub.name}", csvs, sub))
    for g in out:
        if not g["transients"]:
            sys.exit(f"{g['source']}: no transients found")
    return out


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
    sources = [(g["name"], g["frames"]) for g in base if g["frames"] is not None][:args.stress_sources]
    return [group(name, "stress", name.split("__")[0].replace("stress_", ""), frames, desc, exp,
                  name.split("__", 1)[1], rows)
            for name, desc, exp, frames, rows in synthetic.stress_groups(sources, args.stress, args.seed)]


def label_groups(args):
    out = []
    for scen, sizes in (("no_pattern", args.label_sizes), ("found_after_drop", args.label_other_sizes),
                        ("ties", args.label_other_sizes)):
        if not sizes or scen not in args.labels:
            continue
        for name, desc, exp, pairs, rows in synthetic.label_groups([scen], sizes, args.seed):
            out.append(group(name, "labels", scen, None, desc, exp, "synthetic.label_groups", rows, pairs=pairs))
    return out


def write_inputs(groups, dest):
    """Generated groups as CSV folders, reusable as inputs: raw transients (Time, Pressure, Derivative), or
    detect_features output with a Regime column for detection-level groups."""
    for g in groups:
        if g["kind"] not in ("synthetic", "stress", "labels"):
            continue
        d = dest / g["name"]
        d.mkdir(parents=True, exist_ok=True)
        items = g["frames"] if g["frames"] is not None else [o for o, _ in g["pairs"]]
        for k, f in enumerate(items, 1):
            f.to_csv(d / f"transient_{k:02d}.csv", index=False)
        if g["manifest"]:
            pd.DataFrame(g["manifest"]).to_csv(d / "manifest.csv", index=False)


def limit_group(g, max_transients):
    """Public pta-learn's search doubles with each transient: larger groups use their first max_transients."""
    if not max_transients or g["transients"] <= max_transients:
        return g
    n = g["transients"]
    g = dict(g)
    if g["frames"] is not None:
        g["frames"] = g["frames"][:max_transients]
    if g["pairs"] is not None:
        g["pairs"] = g["pairs"][:max_transients]
    g["transients"] = max_transients
    g["description"] = f"{g['description']} (first {max_transients} of {n} transients, --max-transients)"
    return g


# ----------------------------------------------------------------------------------------
# detect_features with public pta-learn (once per group, cached, in worker processes)
# ----------------------------------------------------------------------------------------

def _detect_worker(alias, frames):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pr_mod = importlib.import_module(f"{alias}.pattern_recognition")
    pr = pr_mod.PatternRecognition()
    pr.fit([f.copy() for f in frames])
    t0 = time.perf_counter()
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        try:
            pr.detect_features()
        finally:
            plt.close("all")
    return list(zip(pr.output, pr.distance)), time.perf_counter() - t0


def _detect_key(ref, frames):
    h = hashlib.sha256(ref.sha256.encode() + ref.version.encode())
    for f in frames:
        h.update(np.ascontiguousarray(f.to_numpy(float)).tobytes())
        h.update(str(f.shape).encode())
    return h.hexdigest()[:32]


def run_detections(groups, ref, args):
    """Fill g['pairs'] for groups of raw transients. Returns {group: seconds or 'cached'}."""
    cache = Path(args.cache_dir).expanduser() / "detections"
    cache.mkdir(parents=True, exist_ok=True)
    todo, info = [], {}
    for g in groups:
        if g["pairs"] is not None:
            continue
        path = cache / f"{_detect_key(ref, g['frames'])}.pkl"
        if path.is_file() and not args.no_cache:
            try:
                g["pairs"] = safe_read_pickle(path)
                info[g["name"]] = "cached"
                continue
            except Exception:  # noqa: BLE001 - recompute a broken cache file
                pass
        todo.append((g, path))
    if not todo:
        return info
    workers = max(1, min(args.workers or (os.cpu_count() or 1), len(todo)))
    print(f"  detect_features (public pta-learn) on {len(todo)} groups, {workers} worker process(es)")
    done = 0
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_detect_worker, ref.alias, g["frames"]): (g, path) for g, path in todo}
        for fut in cf.as_completed(futures):
            g, path = futures[fut]
            try:
                pairs, dt = fut.result()
            except Exception as exc:  # noqa: BLE001 - the group is reported and skipped
                g["error"] = f"detect_features failed: {type(exc).__name__}: {exc}"
                info[g["name"]] = g["error"]
                print(f"  ! {g['name']}: {g['error']}")
                continue
            g["pairs"] = pairs
            info[g["name"]] = dt
            with open(path, "wb") as f:
                pickle.dump(pairs, f, protocol=pickle.HIGHEST_PROTOCOL)
            done += 1
            if done % 10 == 0 or done == len(todo):
                print(f"    {done}/{len(todo)} groups detected")
    return info


# ----------------------------------------------------------------------------------------
# Running the pattern search
# ----------------------------------------------------------------------------------------

def _quiet(fn):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return fn()


def timed_search(impl, pairs, minimum_interval_length, search=None):
    """get_interval as get_stable_pattern runs it (max drop N - 2): (seconds, error or None)."""
    pr = edge_cases.make_pr(impl, pairs)
    kw = {} if search is None else {"search": search}
    gc.collect()
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        try:
            pr.get_interval(minimum_interval_length, len(pairs) - 2, **kw)
        except Exception as exc:  # noqa: BLE001
            return time.perf_counter() - t0, exc, pr
        return time.perf_counter() - t0, None, pr


def _interval_text(intervals, recognized):
    if not recognized:
        return "none"
    parts = []
    for c in intervals.columns:
        v = intervals[c].to_numpy()
        if len(v) == 3 and not pd.isna(v).any():
            parts.append(f"{c} [{np.log10(float(v[0])):.2f}, {np.log10(float(v[1])):.2f}] conf {float(v[2]):.2f}")
    return "; ".join(parts) or "recognized, no interval"


def run_group(g, ref, cand, args, timing_rows, equality_rows, pattern_rows):
    pairs = g["pairs"]
    base = {"group": g["name"], "kind": g["kind"], "scenario": g["scenario"], "transients": len(pairs)}
    results = {}

    # 1. results: get_stable_pattern (the public entry point), then get_interval at other minimum lengths
    checks = [("get_stable_pattern (min 0.3)", lambda impl: edge_cases.call_get_stable_pattern(impl, pairs))]
    checks += [(f"get_interval (min {m:g})", lambda impl, m=m: edge_cases.call_get_interval(impl, pairs, m))
               for m in args.min_lengths]
    gsp_time = {}
    for label, make in checks:
        outs = {}
        for key, impl in (("ref", ref), ("cand", cand)):
            t0 = time.perf_counter()
            outs[key] = edge_cases._run(make(impl))
            if label.startswith("get_stable_pattern"):
                gsp_time[key] = time.perf_counter() - t0
        status, detail = edge_cases.compare_outcomes(outs["ref"], outs["cand"])
        equality_rows.append({**base, "check": label, "equal": status.startswith("identical"),
                              "detail": detail if detail else "identical"})
        results[label] = outs

    # 2. timing of the search itself (alternating order, medians); slow public runs are not repeated
    times = {"ref": [], "cand": []}
    for r in range(args.repeats):
        order = [("ref", ref), ("cand", cand)]
        if r % 2:
            order.reverse()
        for key, impl in order:
            times[key].append(timed_search(impl, pairs, 0.3)[0])
        if sum(times["ref"]) > args.max_repeat_seconds:
            break
    med = {k: float(np.median(v)) for k, v in times.items()}
    row = {**base, "subsets_public": None, "ref_s": med["ref"], "cand_s": med["cand"],
           "speedup": med["ref"] / med["cand"] if med["cand"] > 0 else float("nan"),
           "saved_s": med["ref"] - med["cand"],
           "gsp_ref_s": gsp_time.get("ref", float("nan")), "gsp_cand_s": gsp_time.get("cand", float("nan")),
           "repeats": len(times["ref"]), "greedy_s": float("nan"), "greedy_same": None}

    # 3. opt-in greedy search: informational, compared with public's result
    (ra, ea) = results["get_stable_pattern (min 0.3)"]["ref"]
    greedy_text = ""
    if cand.has_greedy and not args.no_greedy:
        dt, exc, pr = timed_search(cand, pairs, 0.3, search="greedy")
        row["greedy_s"] = dt
        if ea is None and exc is None:
            same = (pr.pattern_recognized == ra["recognized"]
                    and edge_cases.same_value(pr.stable_pattern_intervals, ra["intervals"])[0]
                    and edge_cases.same_value(dict(pr.confidence), ra["confidence"])[0])
            row["greedy_same"] = bool(same)
            greedy_text = _interval_text(pr.stable_pattern_intervals, pr.pattern_recognized)
        else:
            row["greedy_same"] = (ea is not None and exc is not None and type(ea) is type(exc))
            greedy_text = f"raised {type(exc).__name__}" if exc else ""
    timing_rows.append(row)

    level = ""
    if ea is None:
        drops = [ln for ln in ra["log"].splitlines() if ln.startswith("Drop number")]
        level = int(drops[-1].split("=")[1]) if drops else ""
    pattern_rows.append({**base, "public recognized": None if ea else ra["recognized"],
                         "transients left out": level,
                         "public stable patterns": f"raised {type(ea).__name__}" if ea else
                         _interval_text(ra["intervals"], ra["recognized"]),
                         "same in repo": all(r["equal"] for r in equality_rows if r["group"] == g["name"]),
                         "greedy (opt-in)": greedy_text, "greedy same": row["greedy_same"]})
    return results


def plot_payload(g, results):
    (ra, ea) = results["get_stable_pattern (min 0.3)"]["ref"]
    (rb, eb) = results["get_stable_pattern (min 0.3)"]["cand"]
    if ea or eb:
        return None
    return {"name": g["name"], "description": g["description"], "expected": g["expected"],
            "outputs": [o[["Log_time", "Log_pressure_derivative", "Regime"]] for o, _ in g["pairs"]],
            "ref": ra["intervals"] if ra["recognized"] else None, "cand": rb["intervals"] if rb["recognized"] else None}


def repo_only_scaling(cand, args):
    """Larger no-pattern groups timed on the repo only (public pta-learn would take minutes to hours)."""
    rows = []
    for n in args.repo_only_sizes:
        (name, desc, exp, pairs, _), = synthetic.label_groups(["no_pattern"], [n], args.seed + 77)
        dt, exc, _ = timed_search(cand, pairs, 0.3)
        r = {"transients": n, "cand_s": dt, "greedy_s": float("nan"), "error": type(exc).__name__ if exc else ""}
        if cand.has_greedy and not args.no_greedy:
            r["greedy_s"] = timed_search(cand, pairs, 0.3, search="greedy")[0]
        rows.append(r)
        print(f"    {n:>2} transients, no shared pattern: repo {dt:.2f} s"
              + (f", greedy {r['greedy_s']:.3f} s" if r["greedy_s"] == r["greedy_s"] else ""))
    return rows


# ----------------------------------------------------------------------------------------
# Text report
# ----------------------------------------------------------------------------------------

def timing_totals(timing):
    if timing.empty:
        return timing
    t = timing.groupby(["kind", "scenario"], sort=False).agg(
        groups=("group", "size"), transients=("transients", "sum"), ref_s=("ref_s", "sum"), cand_s=("cand_s", "sum"),
        greedy_s=("greedy_s", "sum")).reset_index()
    t["speedup"] = t["ref_s"] / t["cand_s"]
    t["saved_s"] = t["ref_s"] - t["cand_s"]
    return t


def _md_table(df, floatfmt=".3f"):
    if df.empty:
        return "_none_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
                                       for v in r) + " |")
    return "\n".join(lines) + "\n"


def greedy_summary(timing):
    g = timing[timing["greedy_same"].notna()] if "greedy_same" in timing else timing.iloc[:0]
    return {"groups": int(len(g)), "same": int(g["greedy_same"].astype(bool).sum()) if len(g) else 0,
            "greedy_s": float(g["greedy_s"].sum()) if len(g) else 0.0}


def write_summary(out, run_info, timing, totals, equality, patterns, edge_rows, fuzz_summary, scaling):
    ref_i, cand_i = run_info["implementations"]
    n_eq, n_ok = len(equality), int(equality["equal"].sum()) if len(equality) else 0
    lines = [f"# Pattern search validation: {'PASS' if run_info['passed'] else 'FAIL'}\n",
             f"Public pta-learn {ref_i['version']} ({ref_i['pattern search']}) vs repo {cand_i['version']} "
             f"({cand_i['pattern search']}), {run_info['started']}.\n",
             f"- Result checks: {n_ok}/{n_eq} identical (recognized flag, stable-pattern table, confidence, search log).",
             f"- Edge cases: {sum(r['status'].startswith('identical') for r in edge_rows)}/{len(edge_rows)} identical."]
    if fuzz_summary.get("count"):
        lines.append(f"- Random inputs: {fuzz_summary['identical']}/{fuzz_summary['count']} identical.")
    if not timing.empty:
        r, c = timing["ref_s"].sum(), timing["cand_s"].sum()
        big = timing.sort_values("ref_s").iloc[-1]
        lines.append(f"- Search time (get_interval as get_stable_pattern runs it), all groups: {r:.2f} s → {c:.3f} s "
                     f"(x{r / c:.0f}).")
        lines.append(f"- Slowest group for public pta-learn: {big['group']} ({int(big['transients'])} transients) {big['ref_s']:.2f} s → "
                     f"{big['cand_s']:.3f} s (x{big['speedup']:.0f}).")
        gs = greedy_summary(timing)
        if gs["groups"]:
            lines.append(f"- Opt-in greedy search (not the default): same result as public in {gs['same']}/{gs['groups']} "
                         f"groups, differs in {gs['groups'] - gs['same']}.")
    if run_info["skipped_groups"]:
        lines.append(f"- Not compared: {len(run_info['skipped_groups'])} group(s) where public pta-learn's detect_features "
                     "failed, so neither search ran: " + "; ".join(f"{g['group']} ({g['reason']})"
                                                                  for g in run_info["skipped_groups"]) + ".")
    if scaling:
        lines.append("- Repo only, no shared pattern: " + ", ".join(
            f"{r['transients']} transients {r['cand_s']:.2f} s" for r in scaling) + ".")
    lines.append("\n## Totals by scenario\n")
    lines.append(_md_table(totals))
    lines.append("\n## Per group\n")
    lines.append(_md_table(timing))
    lines.append("\n## Stable patterns per group\n")
    lines.append(_md_table(patterns))
    fails = equality[~equality["equal"].astype(bool)] if n_eq else equality
    lines.append("\n## Result checks that differ\n")
    lines.append(_md_table(fails))
    bad_edges = [r for r in edge_rows if not r["status"].startswith("identical")]
    lines.append("\n## Edge cases that differ\n")
    lines.append(_md_table(pd.DataFrame(bad_edges)))
    (out / "pattern_search_validation_summary.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------------------

def _csv_list(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def _int_list(s):
    return [int(x) for x in _csv_list(s)] if s and s != "none" else []


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", help="optional inputs: CSV group folders (Time, Pressure, Derivative, or "
                                            "detect_features output with Regime), folders of such folders, or app "
                                            "datasets (<dataset>/_aw)")
    p.add_argument("--out", help="output folder (default: pattern_search_validation/results/<timestamp>)")
    p.add_argument("--reference-version", default="latest", help="public pta-learn version to compare with")
    p.add_argument("--reference-src", help="path to a public pta_learn package folder to use as the reference")
    p.add_argument("--candidate-src", default=str(REPO_ROOT / "pta_learn"), help="pta_learn folder to test")
    p.add_argument("--cache-dir", default="~/.cache/pta-learn-pattern-search-validation",
                   help="where the downloaded public wheel and cached detect_features results go")
    p.add_argument("--no-cache", action="store_true", help="recompute detect_features even when cached")
    p.add_argument("--workers", type=int, default=0, help="processes for detect_features (default: all CPUs)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=3,
                   help="timed searches per group and implementation (alternating order, medians)")
    p.add_argument("--max-repeat-seconds", type=float, default=10.0,
                   help="stop repeating a group's timing once public pta-learn has used this many seconds")
    p.add_argument("--max-transients", type=int, default=14,
                   help="larger groups use their first N transients (public's search doubles with each one)")
    p.add_argument("--min-lengths", default="0.1,1.0",
                   help="extra minimum_interval_length values checked with get_interval (0.3 is always checked)")
    p.add_argument("--synthetic-groups", type=int, default=16, help="slope-profile groups (half stable, half changing)")
    p.add_argument("--per-group", type=int, default=6, help="transients per synthetic group")
    p.add_argument("--models", default="all",
                   help=f"well-test model groups: all, none, or a list of {','.join(synthetic.MODELS)}")
    p.add_argument("--stress", default=",".join(synthetic.DEFAULT_STRESS),
                   help=f"stress scenarios (none to skip): {','.join(synthetic.STRESS)}")
    p.add_argument("--stress-sources", type=int, default=3, help="how many groups the stress variants are made from")
    p.add_argument("--labels", default="no_pattern,found_after_drop,ties",
                   help="detection-level scenarios (none to skip): " + ",".join(synthetic.LABEL_SCENARIOS))
    p.add_argument("--label-sizes", default="4,6,8,10,12,14", help="group sizes for the no_pattern scenario")
    p.add_argument("--label-other-sizes", default="6,10", help="group sizes for the other detection-level scenarios")
    p.add_argument("--repo-only-sizes", default="16,18,20",
                   help="no-pattern group sizes timed on the repo only (none to skip)")
    p.add_argument("--no-greedy", action="store_true", help="skip the opt-in greedy search")
    p.add_argument("--fuzz", type=int, default=400, help="random edge-case inputs (0 to skip)")
    p.add_argument("--no-edge-cases", action="store_true", help="skip named edge cases and random inputs")
    p.add_argument("--plot-groups", type=int, default=10, help="groups drawn in the report's stable-pattern plots")
    p.add_argument("--quick", action="store_true",
                   help="small run: 4 slope groups of 4, two models, two stress scenarios, groups up to 10, "
                        "100 random inputs")
    args = p.parse_args(argv)
    if args.quick:
        args.synthetic_groups, args.per_group = 4, 4
        args.models = "radial,sealing_fault" if args.models == "all" else args.models
        args.stress = "noisy,many" if args.stress == ",".join(synthetic.DEFAULT_STRESS) else args.stress
        args.label_sizes = "4,6,8,10" if args.label_sizes == "4,6,8,10,12,14" else args.label_sizes
        args.label_other_sizes = "6" if args.label_other_sizes == "6,10" else args.label_other_sizes
        args.repo_only_sizes = "16" if args.repo_only_sizes == "16,18,20" else args.repo_only_sizes
        args.stress_sources, args.fuzz, args.repeats = 2, 100, 1
    args.models = list(synthetic.MODELS) if args.models == "all" else [] if args.models == "none" else _csv_list(args.models)
    if set(args.models) - set(synthetic.MODELS):
        p.error(f"unknown models {sorted(set(args.models) - set(synthetic.MODELS))}")
    args.stress = [] if args.stress == "none" else _csv_list(args.stress)
    if set(args.stress) - set(synthetic.STRESS):
        p.error(f"unknown stress scenarios {sorted(set(args.stress) - set(synthetic.STRESS))}")
    args.labels = [] if args.labels == "none" else _csv_list(args.labels)
    if set(args.labels) - set(synthetic.LABEL_SCENARIOS):
        p.error(f"unknown label scenarios {sorted(set(args.labels) - set(synthetic.LABEL_SCENARIOS))}")
    args.label_sizes, args.label_other_sizes = _int_list(args.label_sizes), _int_list(args.label_other_sizes)
    args.repo_only_sizes = _int_list(args.repo_only_sizes)
    args.min_lengths = [float(x) for x in _csv_list(args.min_lengths)]
    return args


def main(argv=None):
    args = parse_args(argv)
    started = datetime.now(timezone.utc)
    out = Path(args.out or HERE / "results" / started.strftime("%Y%m%d-%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / OUTPUT_MARKER).write_text("Output of pattern_search_validation/run_validation.py.\n")

    stub_root = Path(tempfile.mkdtemp(prefix="pta_learn_validation_"))
    sys.path.insert(0, str(stub_root))
    os.environ["PYTHONPATH"] = os.pathsep.join([str(stub_root)] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x])

    candidate_src = Path(args.candidate_src).resolve()
    print("Resolving implementations")
    ref_src, ref_version, ref_origin = resolve_reference(args, candidate_src)
    ref = Implementation("reference", ref_src, ref_version, ref_origin, stub_root)
    git = _git_describe() if REPO_ROOT in candidate_src.parents else None
    cand = Implementation("candidate", candidate_src, _src_version(candidate_src) + (f"+git.{git}" if git else ""),
                          str(candidate_src) + (f" (git {git})" if git else ""), stub_root)
    for impl in (ref, cand):
        print(f"  {impl.label}: {impl.origin}")
    if ref.sha256 == cand.sha256:
        print("  ! reference and candidate sources are identical: this only checks the harness")

    print("Building inputs")
    try:
        base = repo_groups() + path_groups(args.paths, ref)
    except (ValueError, KeyError, pickle.UnpicklingError) as exc:
        sys.exit(f"Cannot read the inputs: {exc}")
    synth = synthetic_groups(args)
    groups = base + synth + stress_groups(args, base + synth) + label_groups(args)
    write_inputs(groups, out / "inputs")
    groups = [limit_group(g, args.max_transients) for g in groups]
    print(f"  {len(groups)} groups, {sum(g['transients'] for g in groups)} transients "
          f"(generated ones written to {out / 'inputs'})")
    detect_info = run_detections(groups, ref, args)
    skipped = [g for g in groups if g["pairs"] is None]
    groups = [g for g in groups if g["pairs"] is not None]

    timing_rows, equality_rows, pattern_rows, plots = [], [], [], []
    print("\nGroups (search time: get_interval as get_stable_pattern runs it)")
    for i, g in enumerate(groups, 1):
        results = run_group(g, ref, cand, args, timing_rows, equality_rows, pattern_rows)
        t = timing_rows[-1]
        ok = all(r["equal"] for r in equality_rows if r["group"] == g["name"])
        print(f"  [{'ok ' if ok else 'FAIL'}] {i:>3}/{len(groups)} {g['name'][:44]:<44} {g['transients']:>2} tr  "
              f"{t['ref_s']:8.3f} s -> {t['cand_s']:7.4f} s (x{t['speedup']:.0f})"
              + (f" | greedy {'same' if t['greedy_same'] else 'DIFFERS'}" if t["greedy_same"] is not None else ""))
        if len(plots) < args.plot_groups:
            pl = plot_payload(g, results)
            if pl and (g["kind"] in ("reference", "real") or len(plots) < args.plot_groups - 3
                       or g["scenario"] in ("found_after_drop", "many")):
                plots.append(pl)

    scaling = []
    if args.repo_only_sizes:
        print("\nRepo only (not compared): larger groups with no shared pattern")
        scaling = repo_only_scaling(cand, args)

    edge_rows, fuzz_summary, fuzz_failures = [], {}, []
    if not args.no_edge_cases:
        print("\nEdge cases")
        edge_rows = edge_cases.run_named(ref, cand)
        if args.fuzz:
            fuzz_summary, fuzz_failures = edge_cases.run_fuzz(ref, cand, args.fuzz, args.seed)
            print(f"    random inputs: {fuzz_summary['identical']}/{fuzz_summary['count']} identical "
                  f"({fuzz_summary['both_raise']} raise the same error in both)")
            for r in fuzz_failures[:20]:
                print(f"    [FAIL] {r['group']} {r['case']} {r['description']}: {r['detail']}")
        pd.DataFrame(edge_rows + fuzz_failures).to_csv(out / "edge_cases.csv", index=False)

    timing = pd.DataFrame(timing_rows).drop(columns=["subsets_public"], errors="ignore")
    equality = pd.DataFrame(equality_rows)
    patterns = pd.DataFrame(pattern_rows)
    totals = timing_totals(timing)
    timing.to_csv(out / "timing.csv", index=False)
    totals.to_csv(out / "timing_totals.csv", index=False)
    equality.to_csv(out / "equality.csv", index=False)
    patterns.to_csv(out / "patterns.csv", index=False)
    if scaling:
        pd.DataFrame(scaling).to_csv(out / "repo_only_scaling.csv", index=False)

    edges_ok = all(r["status"].startswith("identical") for r in edge_rows) and not fuzz_failures
    # a group public pta-learn's detect_features cannot process never reaches either search: listed, not failed
    passed = bool(len(equality) and equality["equal"].all()) and edges_ok
    run_info = {"started": started.isoformat(timespec="seconds"),
                "command": " ".join([Path(sys.argv[0]).name] + (argv if argv is not None else sys.argv[1:])),
                "args": {k: v for k, v in vars(args).items()},
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                                "scipy": importlib.metadata.version("scipy"),
                                "platform": platform.platform(), "cpu_count": os.cpu_count()},
                "implementations": [ref.info(), cand.info()],
                "detect_features_s": detect_info,
                "groups": [{k: v for k, v in g.items() if k not in ("frames", "pairs")} for g in groups],
                "skipped_groups": [{"group": g["name"], "reason": g.get("error", "")} for g in skipped],
                "totals": totals.to_dict(orient="records"),
                "greedy": greedy_summary(timing) if len(timing) else {},
                "repo_only_scaling": scaling,
                "edge_cases": {"named": edge_rows, "fuzz": fuzz_summary, "fuzz_failures": fuzz_failures},
                "passed": passed}
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
    write_summary(out, run_info, timing, totals, equality, patterns, edge_rows, fuzz_summary, scaling)
    report = report_html.write(out, run_info, groups, timing, totals, equality, patterns, edge_rows, fuzz_summary,
                               plots, scaling)
    shutil.rmtree(stub_root, ignore_errors=True)

    print("\nTotals (sum of per-group medians):")
    for _, r in totals.iterrows():
        print(f"  {r['kind']:<10} {r['scenario']:<17} {int(r['transients']):>4} tr  {r['ref_s']:8.2f} s -> "
              f"{r['cand_s']:7.3f} s (x{r['speedup']:.0f})")
    gs = run_info["greedy"]
    if gs.get("groups"):
        print(f"Opt-in greedy search: same result as public in {gs['same']}/{gs['groups']} groups (informational)")
    if skipped:
        print(f"Not compared (public detect_features failed, so neither search ran): {len(skipped)} group(s): " + "; ".join(
            f"{g['name']} ({g.get('error', '')})" for g in skipped))
    print(f"\n{'PASS' if passed else 'FAIL'}: {int(equality['equal'].sum()) if len(equality) else 0}/{len(equality)} "
          f"result checks, {sum(r['status'].startswith('identical') for r in edge_rows)}/{len(edge_rows)} edge cases, "
          f"{fuzz_summary.get('identical', 0)}/{fuzz_summary.get('count', 0)} random inputs identical.")
    print(f"Report: {report}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
