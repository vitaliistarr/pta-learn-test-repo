#!/usr/bin/env python
"""
Validate the faster transient quality scores (compute_scores) against public pta-learn.

Runs public pta-learn (latest PyPI release by default) and this repository side by side on the same well
histories and requires identical results: the scores table and rate percentiles from ``compute_scores``
(merge=True and merge=False) and the feature table from ``compute_features``. It times ``compute_scores``
for both. Inputs:

* the repository's own history in data/ti_p.csv and data/ti_r.csv, with transients from ti_workflow;
* app datasets given on the command line (``<dataset>/_aw/state.json`` with the BHP and RATE pickles, the same
  layout as bourdet_validation);
* synthetic well histories with different noise, quantisation, period lengths, gaps and drift (synthetic.py);
* stress variants: raw 1-minute series, a three-year record, many overlapping transients, unsorted and
  duplicated timestamps, a tz-aware index and irregular sampling;
* edge cases and random inputs on the public functions of transient_quality_scores (edge_cases.py).

Writes quality_scores_validation_report.html, quality_scores_validation_summary.md, CSV tables and run_info.json; see README.md. Exit code 0 when every check
passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import edge_cases  # noqa: E402
import report_html  # noqa: E402
import synthetic  # noqa: E402

CHANGED_FILES = ("transient_quality_scores.py",)
OUTPUT_MARKER = "QUALITY_SCORES_VALIDATION_OUTPUT"
SCORE_COLUMNS = ["pressure_stability_score", "rate_stability_score", "rate_change_significance_score"]
TI_COLUMNS = ["start/timestamp", "end/timestamp", "duration/hr"]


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
        self.qs = importlib.import_module(f"{self.alias}.transient_quality_scores")
        h = hashlib.sha256()
        for f in CHANGED_FILES:
            h.update((self.src / f).read_bytes())
        self.sha256 = h.hexdigest()
        if hasattr(self.qs, "_signed_rank_permutation_pvalue"):
            self.kind = "binary-search windows, exact tied Wilcoxon count"
        elif hasattr(self.qs, "_time_window"):
            self.kind = "binary-search windows"
        else:
            self.kind = "boolean masks, scipy Wilcoxon"
        self.label = f"{'public' if role == 'reference' else 'repo'} pta-learn {version} ({self.kind})"

    def module(self, name):
        return importlib.import_module(f"{self.alias}.{name}")

    def info(self):
        return {"role": self.role, "version": self.version, "origin": self.origin, "src": str(self.src),
                "quality scores": self.kind, "sha256 (transient_quality_scores.py)": self.sha256}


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
        if (wanted is None or dist.version == wanted) and (loc / "transient_quality_scores.py").is_file() \
                and not inside_repo:
            return loc, dist.version, f"installed distribution ({loc})"
    except importlib.metadata.PackageNotFoundError:
        pass
    if wanted is None:
        sys.exit("Cannot locate a public pta-learn release: install it (pip install pta-learn) "
                 "or pass --reference-src / --reference-version.")
    cache = Path(args.cache_dir).expanduser() / f"pta-learn-{wanted}"
    if not (cache / "pta_learn" / "transient_quality_scores.py").is_file():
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
# Inputs: well histories (pressure, rate, TI table)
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


def case(name, kind, scenario, pressure, rate, transients, description="", source="", resample="",
         raw_pressure=None, raw_rate=None, stored=None):
    return {"name": name, "kind": kind, "scenario": scenario, "pressure": pressure, "rate": rate,
            "transients": transients, "description": description, "source": source, "resample": resample,
            "raw_pressure": raw_pressure, "raw_rate": raw_rate, "stored": stored}


def _resample_label(args):
    return f"pressure {args.pressure_resample}, rate {args.rate_resample}"


def repo_case(ref):
    """data/ti_p.csv + data/ti_r.csv with the transients public pta-learn's ti_workflow finds in them."""
    fp, fr = REPO_ROOT / "data" / "ti_p.csv", REPO_ROOT / "data" / "ti_r.csv"
    if not (fp.is_file() and fr.is_file()):
        return []

    def read(f):
        d = pd.read_csv(f, index_col=0)
        return pd.Series(d.iloc[:, 1].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(d["Timestamp"])),
                         name=d.columns[1])

    p, r = read(fp), read(fr)
    misc, tiw = ref.module("ti_misc"), ref.module("ti_workflow")
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        res = tiw.ti_workflow(misc.to_dataframe(p), misc.to_dataframe_rate(r), p=None, interval_shutin=5,
                              interval_injection=5)
    ti = pd.concat([res[0], res[1]]).reset_index(drop=True)
    return [case("repo_ti_data", "reference", "original", p, r, ti,
                 f"data/ti_p.csv and ti_r.csv ({len(p)} points, about hourly), {len(ti)} transients from "
                 "public ti_workflow", "data/ti_p.csv, data/ti_r.csv", "none (data is about hourly)")]


def find_datasets(paths):
    found = []
    for p in map(Path, paths):
        if p.name == "_aw" and (p / "state.json").is_file():
            found.append(p.resolve())
        elif (p / "_aw" / "state.json").is_file():
            found.append((p / "_aw").resolve())
        elif p.is_dir():
            root = p.resolve()
            for state in sorted(root.rglob("_aw/state.json")):
                # skip this suite's own output folders found below the given folder (generated inputs)
                if not any((parent / OUTPUT_MARKER).exists() for parent in state.parents if root in parent.parents):
                    found.append(state.parent.resolve())
        else:
            sys.exit(f"Not a dataset or folder: {p}")
    if paths and not found:
        sys.exit("No datasets found (expected <dataset>/_aw/state.json).")
    return list(dict.fromkeys(found))


def _pick_file(aw, preferred, pattern):
    if (aw / preferred).is_file():
        return aw / preferred
    matches = sorted(aw.glob(pattern))
    return matches[0] if len(matches) == 1 else None


def _to_datetime(values):
    try:
        return pd.to_datetime(values, format="ISO8601")
    except (ValueError, TypeError):
        return pd.to_datetime(values, format="mixed")


def _match_time_zones(ti, pressure, mode):
    """Give the TI times the pressure index's time-zone kind (compute_scores cannot compare the two)."""
    tz_series = getattr(pressure.index, "tz", None)
    tz_ti = ti["start/timestamp"].dt.tz
    if mode != "match" or (tz_series is None) == (tz_ti is None):
        return ti, ""
    ti = ti.copy()
    for c in ("start/timestamp", "end/timestamp"):
        if tz_series is None:   # keep the wall-clock times as written in the TI table
            ti[c] = ti[c].dt.tz_localize(None)
        else:
            ti[c] = ti[c].dt.tz_localize(tz_series)
    return ti, (f"TI times {'without' if tz_ti is None else 'with'} a time zone, series "
                f"{'without' if tz_series is None else 'in ' + str(tz_series)}: TI times "
                f"{'taken as wall-clock times' if tz_series is None else 'localised to ' + str(tz_series)}")


def _state_series(cols, value_name):
    if not cols or "Timestamp" not in cols or value_name not in cols:
        return None
    return pd.Series(np.asarray(cols[value_name], float), index=pd.DatetimeIndex(_to_datetime(cols["Timestamp"])),
                     name=value_name)


def dataset_case(aw, args):
    """One app dataset: BHP and RATE series (pickles, else state.json df_p / df_q) and the TI table."""
    state = json.loads((aw / "state.json").read_text(encoding="utf-8"))
    ti_store = state.get("store", {}).get("ti_store", {})
    desc = ti_store.get("description", {}) or {}
    well = desc.get("well") or "WELL"
    name = aw.parent.name
    notes = []
    series = {}
    for key, label, pattern, value_name, state_key in (("pressure", desc.get("pressure label", "BHP"), "*_BHP.pkl",
                                                        "Pressure", "df_p"),
                                                       ("rate", desc.get("rate label", "RATE"), "*_RATE.pkl",
                                                        "Rate", "df_q")):
        f = _pick_file(aw, f"{well}_{label}.pkl", pattern)
        if f is not None:
            s = safe_read_pickle(f)
            if isinstance(s, pd.DataFrame) and s.shape[1] == 1:
                s = s.iloc[:, 0]
            series[key], src = s, f.name
        else:
            series[key], src = _state_series(ti_store.get(state_key), value_name), f"state.json {state_key}"
        if series[key] is None:
            sys.exit(f"{aw}: no {key} series ({well}_{label}.pkl, {pattern} or state.json {state_key})")
        notes.append(f"{key} from {src} ({len(series[key])} points)")
    rows = state.get("table", {}).get("ti_table_state", {}).get("data")
    if not rows:
        sys.exit(f"{aw}: state.json has no TI table (table.ti_table_state.data)")
    ti = pd.DataFrame(rows)
    missing = [c for c in TI_COLUMNS if c not in ti.columns]
    if missing:
        sys.exit(f"{aw}: TI table in state.json lacks columns {missing}")
    stored = ti[[c for c in SCORE_COLUMNS if c in ti.columns]].copy() if any(c in ti for c in SCORE_COLUMNS) else None
    keep = [c for c in ("start/hr", "end/hr", "duration/hr", "start/timestamp", "end/timestamp", "status")
            if c in ti.columns]
    ti = ti[keep].copy()
    for c in ("start/timestamp", "end/timestamp"):
        ti[c] = _to_datetime(ti[c])                        # state.json stores them as text
    ti["duration/hr"] = ti["duration/hr"].astype(float)
    raw_p, raw_r = series["pressure"], series["rate"]
    ti, tz_note = _match_time_zones(ti, raw_p, args.ti_timezone)
    if tz_note:
        notes.append(tz_note)
        print(f"  {name}: {tz_note}")
    return case(f"data_{name}", "dataset", "original", synthetic.resample(raw_p, args.pressure_resample),
                synthetic.resample(raw_r, args.rate_resample), ti,
                f"app dataset {name}: well {well}, {len(ti)} TI transients; " + "; ".join(notes),
                str(aw), _resample_label(args), raw_p, raw_r, stored)


def synthetic_cases(args):
    out = []
    for name, prof, desc, days, p, r, ti in synthetic.synthetic_cases(args.synthetic_cases, args.seed, args.models):
        out.append(case(name, "synthetic", prof, synthetic.resample(p, args.pressure_resample),
                        synthetic.resample(r, args.rate_resample), ti, desc, "synthetic.make_history",
                        _resample_label(args), p, r))
    return out


def stress_cases(args):
    if not args.stress:
        return []
    p, r, ti = synthetic.make_history(365, args.seed + 4242)
    base = {"raw_pressure": p, "raw_rate": r, "transients": ti}
    out = []
    for k, scen in enumerate(args.stress):
        sp, sr, sti = synthetic.stress_case(scen, base, args.seed + k, args.pressure_resample, args.rate_resample)
        if scen == "many":                       # keep the 6 h windows to the first 60 days: ~700 transients
            sti = sti[sti["start/timestamp"] < sti["start/timestamp"].iloc[0] + pd.Timedelta(days=60)]
        res = "none (raw)" if scen in ("raw", "irregular") else _resample_label(args)
        out.append(case(f"stress_{scen}", "stress", scen, sp, sr, sti.reset_index(drop=True),
                        synthetic.STRESS[scen], "one-year baseline history" if scen != "long" else "make_history(1095)",
                        res))
    return out


def write_inputs(cases, dest):
    """Generated histories as app datasets (raw BHP/RATE pickles + state.json TI table), reusable as inputs."""
    for c in cases:
        if c["kind"] != "synthetic":
            continue
        aw = dest / c["name"] / "_aw"
        aw.mkdir(parents=True, exist_ok=True)
        c["raw_pressure"].rename("BHP").to_pickle(aw / "WELL_BHP.pkl")
        c["raw_rate"].rename("RATE").to_pickle(aw / "WELL_RATE.pkl")
        ti = c["transients"].copy()
        for col in ("start/timestamp", "end/timestamp"):
            ti[col] = ti[col].map(lambda t: t.isoformat())
        state = {"store": {"ti_store": {"description": {"well": "WELL", "pressure label": "BHP", "rate label": "RATE",
                                                        "comment": c["description"]}}},
                 "table": {"ti_table_state": {"data": ti.to_dict(orient="records")}}}
        (aw / "state.json").write_text(json.dumps(state), encoding="utf-8")


# ----------------------------------------------------------------------------------------
# Running compute_scores
# ----------------------------------------------------------------------------------------

def _call(fn):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        gc.collect()
        t0 = time.perf_counter()
        try:
            res = fn()
            return (res, None), time.perf_counter() - t0
        except Exception as exc:  # noqa: BLE001 - compared like any result
            return (None, exc), float("nan")


def score_call(impl, c, merge=True):
    tr, r, p = c["transients"].copy(), c["rate"].copy(), c["pressure"].copy()
    return lambda: list(impl.qs.compute_scores(tr, r, p, merge=merge))


def features_call(impl, c):
    tr, r, p = c["transients"].copy(), c["rate"].copy(), c["pressure"].copy()
    return lambda: impl.qs.compute_features(tr, r, p)


def run_case(c, ref, cand, args, timing_rows, equality_rows, score_rows):
    times = {"ref": [], "cand": []}
    first = {}
    for k in range(args.repeats):
        if k and sum(times["ref"]) > args.max_repeat_seconds:
            break                                   # slow public call: timed fewer times
        order = [("ref", ref), ("cand", cand)]
        if k % 2:
            order.reverse()
        for key, impl in order:
            outcome, dt = _call(score_call(impl, c))
            times[key].append(dt)
            first.setdefault(key, outcome)
    base = {"case": c["name"], "kind": c["kind"], "scenario": c["scenario"], "transients": len(c["transients"])}
    checks = [("compute_scores (merge=True)", "scores", first["ref"], first["cand"])]
    (ra, _), (rb, _) = first["ref"], first["cand"]
    checks[0] = ("compute_scores (merge=True)", "scores table", (ra[0] if ra else None, first["ref"][1]),
                 (rb[0] if rb else None, first["cand"][1]))
    checks.append(("compute_scores (merge=True)", "rate percentiles", (ra[1] if ra else None, first["ref"][1]),
                   (rb[1] if rb else None, first["cand"][1])))
    if not args.no_extra_checks:
        checks.append(("compute_scores (merge=False)", "scores table", _call(score_call(ref, c, False))[0],
                       _call(score_call(cand, c, False))[0]))
        checks.append(("compute_features", "features table", _call(features_call(ref, c))[0],
                       _call(features_call(cand, c))[0]))
    for call_name, check, a, b in checks:
        status, detail = edge_cases.compare_outcomes(a, b)
        equality_rows.append({**base, "call": call_name, "check": check, "equal": status.startswith("identical"),
                              "detail": detail or status})
    med = {k: float(np.median(v)) if v else float("nan") for k, v in times.items()}
    n_p, n_r = len(c["pressure"]), len(c["rate"])
    timing_rows.append({**base, "pressure_points": n_p, "rate_points": n_r, "n_points": n_p + n_r,
                        "ref_s": med["ref"], "cand_s": med["cand"], "ref_best_s": float(np.min(times["ref"])),
                        "cand_best_s": float(np.min(times["cand"])), "speedup": med["ref"] / med["cand"],
                        "saved_s": med["ref"] - med["cand"],
                        "ms_per_transient_public": 1e3 * med["ref"] / max(len(c["transients"]), 1),
                        "ms_per_transient_repo": 1e3 * med["cand"] / max(len(c["transients"]), 1)})
    if ra:
        s = ra[0]
        same = rb is not None and edge_cases.same_value(ra[0], rb[0])[0]
        score_rows.append({**base, **{f"mean {col.replace('_score', '').replace('_', ' ')}": float(s[col].mean())
                                      for col in SCORE_COLUMNS if col in s},
                           "NaN scores": int(s[[x for x in SCORE_COLUMNS if x in s]].isna().sum().sum()),
                           "same in repo": same})
    return first


def compare_with_stored(c, first):
    """Public scores vs scores already stored in the dataset's TI table (informational)."""
    (ra, _) = first["ref"]
    if c["stored"] is None or ra is None:
        return []
    rows = []
    for col in c["stored"].columns:
        st = pd.to_numeric(c["stored"][col], errors="coerce").to_numpy(float)
        pub = ra[0][col].to_numpy(float)
        if len(st) != len(pub):
            rows.append({"case": c["name"], "score": col, "result": f"{len(st)} stored vs {len(pub)} computed rows"})
            continue
        d = np.abs(st - pub)
        same = np.isclose(st, pub, rtol=1e-9, atol=1e-12) | (np.isnan(st) & np.isnan(pub))
        rows.append({"case": c["name"], "score": col, "result": "same" if same.all() else
                     f"{int((~same).sum())} of {len(st)} differ (max abs {np.nanmax(d) if np.isfinite(d).any() else float('nan'):.3g})"})
    return rows


def plot_payload(c, first, max_points=6000):
    (ra, _), (rb, _) = first["ref"], first["cand"]
    if ra is None or rb is None:
        return None
    p = c["pressure"]
    if not isinstance(p.index, pd.DatetimeIndex) or not p.index.is_monotonic_increasing:
        return None
    p = p.dropna()
    step = max(1, len(p) // max_points)
    tr = c["transients"]
    mid = pd.to_datetime(tr["start/timestamp"]) + (pd.to_datetime(tr["end/timestamp"]) - pd.to_datetime(tr["start/timestamp"])) / 2
    return {"name": c["name"], "description": c["description"], "pressure": p.iloc[::step],
            "start": pd.to_datetime(tr["start/timestamp"]), "end": pd.to_datetime(tr["end/timestamp"]),
            "status": tr["status"] if "status" in tr else None, "mid": mid,
            "ref": ra[0][SCORE_COLUMNS], "cand": rb[0][SCORE_COLUMNS]}


# ----------------------------------------------------------------------------------------
# Text report
# ----------------------------------------------------------------------------------------

def timing_totals(timing):
    if timing.empty:
        return timing
    t = timing.groupby(["kind", "scenario"], sort=False).agg(
        cases=("case", "size"), transients=("transients", "sum"), n_points=("n_points", "sum"),
        ref_s=("ref_s", "sum"), cand_s=("cand_s", "sum")).reset_index()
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


def write_summary(out, run_info, timing, totals, equality, edge_rows, fuzz_summary, stored_rows):
    ref_i, cand_i = run_info["implementations"]
    n_eq, n_ok = len(equality), int(equality["equal"].sum()) if len(equality) else 0
    lines = [f"# Transient quality scores validation: {'PASS' if run_info['passed'] else 'FAIL'}\n",
             f"Public pta-learn {ref_i['version']} ({ref_i['quality scores']}) vs repo {cand_i['version']} "
             f"({cand_i['quality scores']}), {run_info['started']}.\n",
             f"- Result checks: {n_ok}/{n_eq} identical.",
             f"- Edge cases: {sum(r['status'].startswith('identical') for r in edge_rows)}/{len(edge_rows)} identical."]
    if fuzz_summary.get("count"):
        lines.append(f"- Random inputs: {fuzz_summary['identical']}/{fuzz_summary['count']} identical.")
    timed = timing.dropna(subset=["speedup"]) if not timing.empty else timing
    if not timed.empty:
        r, c = timed["ref_s"].sum(), timed["cand_s"].sum()
        best = timed.loc[timed["speedup"].idxmax()]
        lines.append(f"- compute_scores time, all cases: {r:.2f} s → {c:.2f} s (x{r / c:.2f}); largest speed-up "
                     f"x{best['speedup']:.1f} on {best['case']} ({int(best['n_points']):,} points).")
    lines.append("\n## Totals by scenario\n")
    lines.append(_md_table(totals))
    lines.append("\n## Per case\n")
    lines.append(_md_table(timing.drop(columns=["ref_best_s", "cand_best_s"], errors="ignore")))
    if stored_rows:
        lines.append("\n## Public scores vs scores stored in the datasets (informational)\n")
        lines.append(_md_table(pd.DataFrame(stored_rows)))
    fails = equality[~equality["equal"].astype(bool)] if n_eq else equality
    lines.append("\n## Result checks that differ\n")
    lines.append(_md_table(fails))
    bad_edges = [r for r in edge_rows if not r["status"].startswith("identical")]
    lines.append("\n## Edge cases that differ\n")
    lines.append(_md_table(pd.DataFrame(bad_edges)))
    (out / "quality_scores_validation_summary.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------------------

def _csv_list(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", help="optional app datasets: dataset folders (containing _aw), _aw folders, "
                                            "or parent folders searched for _aw/state.json")
    p.add_argument("--out", help="output folder (default: quality_scores_validation/results/<timestamp>)")
    p.add_argument("--reference-version", default="latest", help="public pta-learn version to compare with")
    p.add_argument("--reference-src", help="path to a public pta_learn package folder to use as the reference")
    p.add_argument("--candidate-src", default=str(REPO_ROOT / "pta_learn"), help="pta_learn folder to test")
    p.add_argument("--cache-dir", default="~/.cache/pta-learn-quality-scores-validation",
                   help="where the downloaded public wheel goes")
    p.add_argument("--pressure-resample", default="5min",
                   help="pressure bins passed to compute_scores for datasets and synthetic histories "
                        "(pandas rule, 'none' for the raw series; compute_scores recommends 5 min)")
    p.add_argument("--rate-resample", default="1h",
                   help="rate bins ('none' for the raw series; compute_scores recommends 1 h)")
    p.add_argument("--ti-timezone", choices=("match", "keep"), default="match",
                   help="datasets whose TI times and series differ in having a time zone: 'match' (default) gives "
                        "the TI times the series' kind (wall-clock times kept), 'keep' leaves them, so both "
                        "implementations raise TypeError")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=3,
                   help="timed runs per case and implementation (alternating order); results come from the first")
    p.add_argument("--max-repeat-seconds", type=float, default=5.0,
                   help="stop repeating a case's timing once public pta-learn has used this many seconds")
    p.add_argument("--synthetic-cases", type=int, default=16, help="synthetic histories (cycling through profiles)")
    p.add_argument("--models", "--profiles", dest="models", default="all",
                   help=f"synthetic histories: all, none, or a list of {','.join(synthetic.PROFILES)}")
    p.add_argument("--stress", default=",".join(synthetic.STRESS),
                   help=f"stress scenarios (none to skip): {','.join(synthetic.STRESS)}")
    p.add_argument("--no-repo-data", action="store_true", help="skip data/ti_p.csv + ti_r.csv")
    p.add_argument("--no-extra-checks", action="store_true",
                   help="compare only compute_scores(merge=True), not merge=False and compute_features")
    p.add_argument("--fuzz", type=int, default=2000, help="random edge-case inputs (0 to skip)")
    p.add_argument("--no-edge-cases", action="store_true", help="skip named edge cases and random inputs")
    p.add_argument("--plot-datasets", type=int, default=4, help="cases drawn in the report's score plots")
    p.add_argument("--write-inputs", action="store_true",
                   help="write the synthetic histories as app datasets to <out>/inputs (large)")
    p.add_argument("--quick", action="store_true",
                   help="small run: 8 synthetic histories, three stress scenarios, one repeat, 300 random inputs")
    args = p.parse_args(argv)
    if args.quick:
        args.synthetic_cases, args.repeats, args.fuzz = min(args.synthetic_cases, 8), 1, min(args.fuzz, 300)
        args.stress = "raw,unsorted,many" if args.stress == ",".join(synthetic.STRESS) else args.stress
    args.models = list(synthetic.PROFILES) if args.models == "all" else \
        [] if args.models == "none" else _csv_list(args.models)
    unknown = set(args.models) - set(synthetic.PROFILES)
    if unknown:
        p.error(f"unknown models {sorted(unknown)}")
    if not args.models:
        args.synthetic_cases = 0
    args.stress = [] if args.stress == "none" else _csv_list(args.stress)
    if set(args.stress) - set(synthetic.STRESS):
        p.error(f"unknown stress scenarios {sorted(set(args.stress) - set(synthetic.STRESS))}")
    return args


def main(argv=None):
    args = parse_args(argv)
    started = datetime.now(timezone.utc)
    out = Path(args.out or HERE / "results" / started.strftime("%Y%m%d-%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / OUTPUT_MARKER).write_text("Output of quality_scores_validation/run_validation.py.\n")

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
    if ref.sha256 == cand.sha256:
        print("  ! reference and candidate sources are identical: this only checks the harness")

    print("Building inputs")
    base = ([] if args.no_repo_data else repo_case(ref)) + [dataset_case(aw, args) for aw in find_datasets(args.paths)]
    cases = base + synthetic_cases(args) + stress_cases(args)
    if args.write_inputs:
        write_inputs(cases, out / "inputs")
    print(f"  {len(cases)} cases, {sum(len(c['transients']) for c in cases):,} transients, "
          f"{sum(len(c['pressure']) + len(c['rate']) for c in cases):,} series points")

    # warm-up: first call imports scipy's test machinery and fills pandas' caches in this process
    if cases:
        warm = cases[0]
        for impl in (ref, cand):
            _call(score_call(impl, {**warm, "transients": warm["transients"].iloc[:3]}))

    timing_rows, equality_rows, score_rows, plots, stored_rows = [], [], [], [], []
    print("\nCases")
    for i, c in enumerate(cases, 1):
        first = run_case(c, ref, cand, args, timing_rows, equality_rows, score_rows)
        t = timing_rows[-1]
        ok = all(r["equal"] for r in equality_rows if r["case"] == c["name"])
        print(f"  [{'ok ' if ok else 'FAIL'}] {i:>3}/{len(cases)} {c['name'][:40]:<40} {len(c['transients']):>5} tr "
              f"{t['n_points']:>9,} pts  {t['ref_s']:7.3f} s -> {t['cand_s']:6.3f} s (x{t['speedup']:.2f})")
        if first["ref"][1] is not None:
            err = first["ref"][1]
            print(f"        ! public compute_scores raised {type(err).__name__}: {str(err)[:120]} "
                  "(check the series and TI table, e.g. time zones; no timing for this case)")
        stored_rows += compare_with_stored(c, first)
        if len(plots) < args.plot_datasets and c["kind"] != "stress":
            pl = plot_payload(c, first)
            if pl is not None:
                plots.append(pl)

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

    timing = pd.DataFrame(timing_rows)
    equality = pd.DataFrame(equality_rows)
    scores = pd.DataFrame(score_rows)
    totals = timing_totals(timing)
    timing.to_csv(out / "timing.csv", index=False)
    totals.to_csv(out / "timing_totals.csv", index=False)
    equality.to_csv(out / "equality.csv", index=False)
    scores.to_csv(out / "scores.csv", index=False)

    edges_ok = all(r["status"].startswith("identical") for r in edge_rows) and not fuzz_failures
    passed = bool(len(equality) and equality["equal"].all()) and edges_ok
    import scipy
    run_info = {"started": started.isoformat(timespec="seconds"),
                "command": " ".join([Path(sys.argv[0]).name] + (argv if argv is not None else sys.argv[1:])),
                "args": {k: v for k, v in vars(args).items()},
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                                "scipy": scipy.__version__, "platform": platform.platform(),
                                "cpu_count": os.cpu_count()},
                "implementations": [ref.info(), cand.info()],
                "cases": [{"name": c["name"], "kind": c["kind"], "scenario": c["scenario"],
                           "description": c["description"], "source": c["source"], "resample": c["resample"],
                           "transients": len(c["transients"]), "pressure_points": len(c["pressure"]),
                           "rate_points": len(c["rate"])} for c in cases],
                "totals": totals.to_dict(orient="records"),
                "stored_scores": stored_rows,
                "edge_cases": {"named": edge_rows, "fuzz": fuzz_summary, "fuzz_failures": fuzz_failures},
                "passed": passed}
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
    write_summary(out, run_info, timing, totals, equality, edge_rows, fuzz_summary, stored_rows)
    report = report_html.write(out, run_info, timing, totals, equality, scores, edge_rows, fuzz_summary,
                               stored_rows, plots)
    shutil.rmtree(stub_root, ignore_errors=True)

    print("\nTotals (sum of per-case medians):")
    for _, r in totals.iterrows():
        print(f"  {r['kind']:<10} {r['scenario']:<15} {int(r['transients']):>6} tr  {r['ref_s']:7.2f} s -> "
              f"{r['cand_s']:6.2f} s (x{r['speedup']:.2f})")
    print(f"\n{'PASS' if passed else 'FAIL'}: {int(equality['equal'].sum()) if len(equality) else 0}/{len(equality)} "
          f"result checks, {sum(r['status'].startswith('identical') for r in edge_rows)}/{len(edge_rows)} edge cases, "
          f"{fuzz_summary.get('identical', 0)}/{fuzz_summary.get('count', 0)} random inputs identical.")
    print(f"Report: {report}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
