#!/usr/bin/env python
"""
Validate the faster PatternRecognition.detect_features against public pta-learn.

Runs public pta-learn (latest PyPI release by default) and this repository side by side on the same
transient groups and requires identical detections: every output frame, distance frame and optimized
parameter set, and the stable-pattern result built on them. It times both, sequentially and with the new
``n_jobs`` option, and in a fresh Python process (numba compile / cache load). Inputs:

* the reference transients in data/*_loglog_transient*.csv;
* optional folders given on the command line (CSV groups or app datasets with loglog_transients/);
* synthetic groups with many derivative slopes and eight well-test models (synthetic.py);
* stress variants of some groups (noise, dense sampling, wide spans, short late windows, many transients);
* edge cases and random inputs on the changed PTAClassifier methods (edge_cases.py).

Writes detect_features_validation_report.html, detect_features_validation_summary.md, CSV tables and run_info.json; see README.md. Exit code 0 when every check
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
os.environ.setdefault("PYTHONWARNINGS", "ignore")       # joblib workers inherit it
# numba's on-disk cache stores the module name a kernel was compiled under; the two implementations are
# imported under other names than pta_learn, so they get a cache folder of their own (before numba loads).
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path("~/.cache/pta-learn-detect-features-validation/numba").expanduser()))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import edge_cases  # noqa: E402
import report_html  # noqa: E402
import synthetic  # noqa: E402

COLUMNS = ["Time", "Pressure", "Derivative"]
CHANGED_FILES = ("feature_extraction.py", "pattern_recognition.py", "utils.py")
OUTPUT_MARKER = "DETECT_FEATURES_VALIDATION_OUTPUT"
REGIME_NAMES = ["Radial", "Linear-up", "Linear-down", "Boundary", "WBS"]


# ----------------------------------------------------------------------------------------
# Loading the two pta-learn implementations side by side
# ----------------------------------------------------------------------------------------

class Implementation:
    """One pta-learn source tree imported as ``_pta_learn_<role>``.

    A stub package in ``stub_root`` points its ``__path__`` at the source folder, so pta-learn's own
    ``__init__`` is not run and both trees load in one process. ``stub_root`` is also put on PYTHONPATH,
    so joblib worker processes (detect_features(n_jobs=...)) can import the same modules.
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
        self.utils = importlib.import_module(f"{self.alias}.utils")
        self.has_kernels = hasattr(self.utils, "theil_sen_rolling_slopes")
        self.has_n_jobs = "n_jobs" in inspect.signature(self.pr.PatternRecognition.detect_features).parameters
        h = hashlib.sha256()
        for f in CHANGED_FILES:
            h.update((self.src / f).read_bytes())
        self.sha256 = h.hexdigest()
        self.kind = "compiled kernels" + (" + n_jobs" if self.has_n_jobs else "") if self.has_kernels \
            else "Theil-Sen per window"
        self.label = f"{'public' if role == 'reference' else 'repo'} pta-learn {version} ({self.kind})"

    def info(self):
        return {"role": self.role, "version": self.version, "origin": self.origin, "src": str(self.src),
                "detect_features": self.kind, "sha256 (feature_extraction, pattern_recognition, utils)": self.sha256}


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


def group(name, kind, scenario, frames, description="", expected="", source="", manifest=None):
    return {"name": name, "kind": kind, "scenario": scenario, "frames": frames, "description": description,
            "expected": expected, "source": source, "manifest": manifest or []}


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

def detect(impl, frames, n_jobs, stable_max):
    """Run detect_features (and get_stable_pattern for small groups). Returns (result dict, seconds)."""
    import matplotlib.pyplot as plt
    pr = impl.pr.PatternRecognition()
    pr.fit([f.copy() for f in frames])
    res, exc, dt = {}, None, float("nan")
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        gc.collect()
        t0 = time.perf_counter()
        try:
            if n_jobs == 1:
                pr.detect_features()
            else:
                pr.detect_features(n_jobs=n_jobs)
            dt = time.perf_counter() - t0
            res = {"output": pr.output, "distance": pr.distance, "params": pr.params}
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


def regime_summary(out):
    """'WBS → Radial → Linear-up' with log-time ranges, from one output frame."""
    if not isinstance(out, pd.DataFrame) or "Regime" not in out or out.empty:
        return ""
    reg = out["Regime"].to_numpy()
    lt = out["Log_time"].to_numpy()
    parts, start = [], 0
    for i in range(1, len(reg) + 1):
        if i == len(reg) or reg[i] != reg[start]:
            r = reg[start]
            name = REGIME_NAMES[int(r)] if r == r and 0 <= int(r) < len(REGIME_NAMES) else str(r)
            parts.append(f"{name} [{lt[start]:.2f}, {lt[i - 1]:.2f}]")
            start = i
    return " → ".join(parts)


def run_group(g, ref, cand, args, timing_rows, equality_rows, detection_rows):
    frames = g["frames"]
    parallel = cand.has_n_jobs and not args.no_parallel and len(frames) >= 2
    times = {"ref": [], "cand": [], "par": []}
    first = {}
    for r in range(args.repeats):
        order = [("ref", ref, 1), ("cand", cand, 1)]
        if r % 2:
            order.reverse()
        if parallel:
            order.append(("par", cand, args.n_jobs))
        for key, impl, nj in order:
            outcome, dt = detect(impl, frames, nj, args.stable_pattern_max)
            times[key].append(dt)
            first.setdefault(key, outcome)
    checks = ("output", "distance", "params", "stable pattern")
    base = {"group": g["name"], "kind": g["kind"], "scenario": g["scenario"], "transients": len(frames)}
    for key, label in (("cand", "repo, n_jobs=1"), ("par", f"repo, n_jobs={args.n_jobs}")):
        if key in first:
            for row in compare_runs(first["ref"], first[key], checks):
                equality_rows.append({**base, "comparison": label, **row})
    med = {k: float(np.median(v)) if v else float("nan") for k, v in times.items()}
    if not parallel and cand.has_n_jobs and not args.no_parallel:
        med["par"] = med["cand"]          # one transient: detect_features(n_jobs) runs the sequential loop
    n_points = int(sum(len(f) for f in frames))
    timing_rows.append({**base, "n_points": n_points, "ref_s": med["ref"], "cand_s": med["cand"],
                        "par_s": med["par"], "ref_best_s": float(np.min(times["ref"])),
                        "cand_best_s": float(np.min(times["cand"])),
                        "speedup": med["ref"] / med["cand"], "speedup_parallel": med["ref"] / med["par"],
                        "saved_s": med["ref"] - med["cand"]})
    (rres, _), (cres, _) = first["ref"], first["cand"]
    for k in range(len(frames)):
        ro = rres.get("output", [None] * len(frames))[k] if rres else None
        co = cres.get("output", [None] * len(frames))[k] if cres else None
        rp = rres.get("params", [{}] * len(frames))[k] if rres else {}
        detection_rows.append({"group": g["name"], "kind": g["kind"], "scenario": g["scenario"], "transient": k + 1,
                               "points": len(frames[k]), "window length": rp.get("Window length"),
                               "filter value": rp.get("Filter value"),
                               "public regimes": regime_summary(ro),
                               "same in repo": edge_cases.same_value(ro, co)[0]})
    return first


def plot_payload(g, first):
    (rres, _), (cres, _) = first["ref"], first["cand"]
    if not rres or not cres:
        return None
    return {"name": g["name"], "description": g["description"], "expected": g["expected"],
            "ref": [o[["Log_time", "Log_pressure_derivative", "Regime"]] for o in rres["output"]],
            "cand": [o[["Log_time", "Log_pressure_derivative", "Regime"]] for o in cres["output"]]}


# ----------------------------------------------------------------------------------------
# Fresh-process timing (import + first call: numba compile or cache load)
# ----------------------------------------------------------------------------------------

COLD_SCRIPT = r"""
import json, os, sys, time, warnings, contextlib, io
warnings.filterwarnings("ignore")
t0 = time.perf_counter()
import importlib
pr_mod = importlib.import_module(sys.argv[1] + ".pattern_recognition")
t1 = time.perf_counter()
import pandas as pd
frames = [pd.read_csv(f) for f in sys.argv[2:]]
pr = pr_mod.PatternRecognition()
pr.fit(frames)
with contextlib.redirect_stdout(io.StringIO()):
    t2 = time.perf_counter()
    pr.detect_features()
    t3 = time.perf_counter()
    pr.detect_features()
    t4 = time.perf_counter()
print(json.dumps({"import_s": t1 - t0, "first_call_s": t3 - t2, "second_call_s": t4 - t3}))
"""


def cold_start(impls, files, runs):
    """Median over fresh interpreters; one extra run first fills numba's on-disk cache."""
    rows = []
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([impls[0].stub_root] + os.environ.get("PYTHONPATH", "").split(os.pathsep)))
    for impl in impls:
        samples = []
        for k in range(runs + 1):
            r = subprocess.run([sys.executable, "-c", COLD_SCRIPT, impl.alias, *map(str, files)],
                               capture_output=True, text=True, env=env)
            if r.returncode != 0:
                print(f"  ! fresh-process run failed for {impl.label}: {r.stderr.strip()[-300:]}")
                break
            if k:
                samples.append(json.loads(r.stdout.strip().splitlines()[-1]))
        if samples:
            s = pd.DataFrame(samples)
            rows.append({"implementation": impl.label, "runs": len(samples),
                         "import_s": float(s["import_s"].median()), "first_call_s": float(s["first_call_s"].median()),
                         "second_call_s": float(s["second_call_s"].median()),
                         "compile_overhead_s": float((s["first_call_s"] - s["second_call_s"]).median())})
    return rows


# ----------------------------------------------------------------------------------------
# Text report
# ----------------------------------------------------------------------------------------

def timing_totals(timing):
    if timing.empty:
        return timing
    t = timing.groupby(["kind", "scenario"], sort=False).agg(
        groups=("group", "size"), transients=("transients", "sum"), n_points=("n_points", "sum"),
        ref_s=("ref_s", "sum"), cand_s=("cand_s", "sum"), par_s=("par_s", "sum")).reset_index()
    t["speedup"] = t["ref_s"] / t["cand_s"]
    t["speedup_parallel"] = t["ref_s"] / t["par_s"]
    t["saved_s"] = t["ref_s"] - t["cand_s"]
    return t


def _md_table(df, floatfmt=".2f"):
    if df.empty:
        return "_none_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
                                       for v in r) + " |")
    return "\n".join(lines) + "\n"


def write_summary(out, run_info, timing, totals, equality, cold, edge_rows, fuzz_summary, ts_acc):
    ref_i, cand_i = run_info["implementations"]
    n_eq, n_ok = len(equality), int(equality["equal"].sum()) if len(equality) else 0
    lines = [f"# detect_features validation: {'PASS' if run_info['passed'] else 'FAIL'}\n",
             f"Public pta-learn {ref_i['version']} ({ref_i['detect_features']}) vs repo {cand_i['version']} "
             f"({cand_i['detect_features']}), {run_info['started']}.\n",
             f"- Result checks: {n_ok}/{n_eq} identical.",
             f"- Edge cases: {sum(r['status'].startswith('identical') for r in edge_rows)}/{len(edge_rows)} identical."]
    if fuzz_summary.get("count"):
        lines.append(f"- Random inputs: {fuzz_summary['identical']}/{fuzz_summary['count']} identical.")
    if ts_acc:
        lines.append(f"- Theil-Sen kernel vs scikit-learn: max slope difference {ts_acc['max_abs_slope_diff']:.2g} "
                     f"over {ts_acc['windows']:,} windows, {ts_acc['threshold_flips']} threshold flips.")
    if not timing.empty:
        r, c, p = timing["ref_s"].sum(), timing["cand_s"].sum(), timing["par_s"].sum()
        lines.append(f"- detect_features time, all groups: {r:.1f} s → {c:.1f} s sequential (x{r / c:.2f})"
                     + (f", {p:.1f} s with n_jobs={run_info['args']['n_jobs']} (x{r / p:.2f})" if p == p and p > 0 else "")
                     + ".")
    lines.append("\n## Totals by scenario\n")
    lines.append(_md_table(totals))
    if cold:
        lines.append("\n## Fresh Python process (3 reference transients)\n")
        lines.append(_md_table(pd.DataFrame(cold)))
    lines.append("\n## Per group\n")
    lines.append(_md_table(timing.drop(columns=["ref_best_s", "cand_best_s"], errors="ignore")))
    fails = equality[~equality["equal"].astype(bool)] if n_eq else equality
    lines.append("\n## Result checks that differ\n")
    lines.append(_md_table(fails))
    bad_edges = [r for r in edge_rows if not r["status"].startswith("identical")]
    lines.append("\n## Edge cases that differ\n")
    lines.append(_md_table(pd.DataFrame(bad_edges)))
    (out / "detect_features_validation_summary.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------------------

def _csv_list(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", help="optional inputs: CSV group folders (Time, Pressure, Derivative), "
                                            "folders of such folders, or app datasets with loglog_transients/")
    p.add_argument("--out", help="output folder (default: detect_features_validation/results/<timestamp>)")
    p.add_argument("--reference-version", default="latest", help="public pta-learn version to compare with")
    p.add_argument("--reference-src", help="path to a public pta_learn package folder to use as the reference")
    p.add_argument("--candidate-src", default=str(REPO_ROOT / "pta_learn"), help="pta_learn folder to test")
    p.add_argument("--cache-dir", default="~/.cache/pta-learn-detect-features-validation",
                   help="where the downloaded public wheel goes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1,
                   help="timed runs per group and implementation (alternating order); results come from the first")
    p.add_argument("--n-jobs", type=int, default=-1, help="n_jobs for the repo's parallel run (joblib convention)")
    p.add_argument("--no-parallel", action="store_true", help="skip the repo's n_jobs run")
    p.add_argument("--synthetic-groups", type=int, default=16, help="slope-profile groups (half stable, half changing)")
    p.add_argument("--per-group", type=int, default=4, help="transients per synthetic group")
    p.add_argument("--models", default="all",
                   help=f"well-test model groups: all, none, or a list of {','.join(synthetic.MODELS)}")
    p.add_argument("--stress", default=",".join(synthetic.STRESS),
                   help=f"stress scenarios (none to skip): {','.join(synthetic.STRESS)}")
    p.add_argument("--stress-sources", type=int, default=3, help="how many groups the stress variants are made from")
    p.add_argument("--stable-pattern-max", type=int, default=8,
                   help="run get_stable_pattern on groups up to this many transients (its search is 2^N)")
    p.add_argument("--fuzz", type=int, default=400, help="random edge-case inputs (0 to skip)")
    p.add_argument("--theil-sen-checks", type=int, default=40,
                   help="random series for the kernel vs scikit-learn accuracy check (0 to skip)")
    p.add_argument("--no-edge-cases", action="store_true", help="skip named edge cases and random inputs")
    p.add_argument("--cold-runs", type=int, default=3, help="fresh-process timing runs per implementation (0 to skip)")
    p.add_argument("--plot-groups", type=int, default=14, help="groups drawn in the report's detection plots")
    p.add_argument("--quick", action="store_true",
                   help="small run: 4 slope groups of 3, two models, two stress scenarios, 100 random inputs")
    args = p.parse_args(argv)
    if args.quick:
        args.synthetic_groups, args.per_group = 4, 3
        args.models = "radial,sealing_fault" if args.models == "all" else args.models
        args.stress = "late_window,mixed_lengths" if args.stress == ",".join(synthetic.STRESS) else args.stress
        args.stress_sources, args.fuzz, args.theil_sen_checks, args.cold_runs = 2, 100, 10, 1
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
    (out / OUTPUT_MARKER).write_text("Output of detect_features_validation/run_validation.py.\n")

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
    if not cand.has_n_jobs:
        args.no_parallel = True

    print("Building inputs")
    base = repo_groups() + path_groups(args.paths)
    synth = synthetic_groups(args)
    groups = base + synth + stress_groups(args, base + synth)
    write_inputs(groups, out / "inputs")
    print(f"  {len(groups)} groups, {sum(len(g['frames']) for g in groups)} transients "
          f"(generated ones written to {out / 'inputs'})")

    # warm-up: numba compile / cache load in this process and in the joblib workers
    print("Warm-up (first call in this process)")
    warm = {}
    warm_frames = base[0]["frames"] if base else groups[0]["frames"]
    for impl, nj in ((ref, 1), (cand, 1)) + (((cand, args.n_jobs),) if not args.no_parallel else ()):
        _, dt = detect(impl, warm_frames, nj, 0)
        warm[f"{'public' if impl is ref else 'repo'} n_jobs={nj}"] = dt
        print(f"  {impl.label}, n_jobs={nj}: {dt:.2f} s")
    if not args.no_parallel:
        # every worker process loads pta-learn and its compiled kernels on its first task: give each a few
        many = (warm_frames * 16)[:max(8, 3 * (os.cpu_count() or 1))]
        _, dt = detect(cand, many, args.n_jobs, 0)
        warm["repo workers"] = dt
        print(f"  worker processes warmed up on {len(many)} transients: {dt:.2f} s")

    timing_rows, equality_rows, detection_rows, plots = [], [], [], []
    print("\nGroups")
    for i, g in enumerate(groups, 1):
        first = run_group(g, ref, cand, args, timing_rows, equality_rows, detection_rows)
        t = timing_rows[-1]
        ok = all(r["equal"] for r in equality_rows if r["group"] == g["name"])
        print(f"  [{'ok ' if ok else 'FAIL'}] {i:>3}/{len(groups)} {g['name'][:52]:<52} {len(g['frames']):>2} tr  "
              f"{t['ref_s']:6.2f} s -> {t['cand_s']:5.2f} s (x{t['speedup']:.2f})"
              + (f" | n_jobs {t['par_s']:5.2f} s (x{t['speedup_parallel']:.2f})" if t['par_s'] == t['par_s'] else ""))
        if len(plots) < args.plot_groups and (g["kind"] != "stress" or len(plots) < args.plot_groups - 2):
            pl = plot_payload(g, first)
            if pl and (g["kind"] in ("reference", "real") or g["scenario"] == "models" or len(plots) < 4
                       or g["kind"] == "stress"):
                plots.append(pl)

    cold = []
    if args.cold_runs and base:
        print("\nFresh Python process (import + first detect_features on the first group)")
        files = sorted((REPO_ROOT / "data").glob("Stable_Pattern_loglog_transient*.csv"))
        if files:
            cold = cold_start([ref, cand], files, args.cold_runs)
            for r in cold:
                print(f"  {r['implementation']}: import {r['import_s']:.2f} s, first call {r['first_call_s']:.2f} s, "
                      f"second call {r['second_call_s']:.2f} s")

    edge_rows, fuzz_summary, fuzz_failures, ts_acc = [], {}, [], {}
    if not args.no_edge_cases:
        print("\nEdge cases")
        edge_rows = edge_cases.run_named(ref, cand, base[0]["frames"] if base else [])
        if args.fuzz:
            fuzz_summary, fuzz_failures = edge_cases.run_fuzz(ref, cand, args.fuzz, args.seed)
            print(f"    random inputs: {fuzz_summary['identical']}/{fuzz_summary['count']} identical "
                  f"({fuzz_summary['both_raise']} raise the same error in both)")
            for r in fuzz_failures[:20]:
                print(f"    [FAIL] {r['group']} {r['case']} {r['description']}: {r['detail']}")
        if args.theil_sen_checks and cand.has_kernels:
            ts_acc = edge_cases.theil_sen_accuracy(cand, args.theil_sen_checks, args.seed)
            print(f"    Theil-Sen kernel vs scikit-learn: max slope difference {ts_acc['max_abs_slope_diff']:.2g} "
                  f"over {ts_acc['windows']:,} windows, {ts_acc['threshold_flips']} threshold flips")
        pd.DataFrame(edge_rows + fuzz_failures).to_csv(out / "edge_cases.csv", index=False)

    timing = pd.DataFrame(timing_rows)
    equality = pd.DataFrame(equality_rows)
    detections = pd.DataFrame(detection_rows)
    totals = timing_totals(timing)
    timing.to_csv(out / "timing.csv", index=False)
    totals.to_csv(out / "timing_totals.csv", index=False)
    equality.to_csv(out / "equality.csv", index=False)
    detections.to_csv(out / "detections.csv", index=False)
    if cold:
        pd.DataFrame(cold).to_csv(out / "cold_start.csv", index=False)

    edges_ok = all(r["status"].startswith("identical") for r in edge_rows) and not fuzz_failures
    passed = bool(len(equality) and equality["equal"].all()) and edges_ok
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
                "cold_start": cold,
                "edge_cases": {"named": edge_rows, "fuzz": fuzz_summary, "fuzz_failures": fuzz_failures,
                               "theil_sen_accuracy": ts_acc},
                "passed": passed}
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
    write_summary(out, run_info, timing, totals, equality, cold, edge_rows, fuzz_summary, ts_acc)
    report = report_html.write(out, run_info, groups, timing, totals, equality, detections, cold,
                               edge_rows, fuzz_summary, ts_acc, plots)
    shutil.rmtree(stub_root, ignore_errors=True)

    print("\nTotals (sum of per-group medians):")
    for _, r in totals.iterrows():
        print(f"  {r['kind']:<10} {r['scenario']:<15} {int(r['transients']):>4} tr  {r['ref_s']:7.1f} s -> "
              f"{r['cand_s']:6.1f} s (x{r['speedup']:.2f})"
              + (f" | n_jobs {r['par_s']:6.1f} s (x{r['speedup_parallel']:.2f})" if r["par_s"] > 0 else ""))
    print(f"\n{'PASS' if passed else 'FAIL'}: {int(equality['equal'].sum()) if len(equality) else 0}/{len(equality)} "
          f"result checks, {sum(r['status'].startswith('identical') for r in edge_rows)}/{len(edge_rows)} edge cases, "
          f"{fuzz_summary.get('identical', 0)}/{fuzz_summary.get('count', 0)} random inputs identical.")
    print(f"Report: {report}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
