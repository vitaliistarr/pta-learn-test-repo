#!/usr/bin/env python3
"""
Reliability validation: public pta-learn (old) vs this repository (new) for the audit's three top fixes.

The audit of pta-learn 1.1.0 ranked three high-severity reliability issues first. This repository fixes them:

1. **Missed shut-ins** (``tpmr`` / ``ti_workflow``): a shut-in whose pressure drop is below the find_peaks
   prominence was missed, merged with its neighbour, and the merged interval was relabelled as flowing.
   ``ti_workflow`` now cross-checks the shut-ins against the rate data.
2. **Time unit** (``PTAClassifier``): the same transient in hours, seconds or days got different labels.
   ``PTAClassifier(time_unit=...)`` converts to hours internally.
3. **Non-positive derivative** (``PTAClassifier.fit``): zero, negative or missing derivative points became
   log-derivative 0 and moved labels far from them. They are now left out and interpolated across.

For each fix the script runs old and new side by side on the audit's reproduction cases, on more synthetic
cases with a known answer and on real data, and sorts every result into one of three outcomes:

- **same**: old and new give identical results (expected wherever the fix does not apply);
- **intended change**: the result changes and the change is the fix working (checked against the known answer);
- **unexpected**: anything else. Any unexpected result makes the run FAIL.

It also checks that nothing else moved: ``TPMR`` without rate data, ``ti_workflow`` with the cross-check turned
off, classification of clean data in hours, ``PatternRecognition`` on the repository's pattern sets, and the
repository's own test suite.

Results go to ``<out>/reliability_validation_report.html`` (the easy-to-read report), ``reliability_validation_summary.md``,
``results.csv`` (every check), ``fix1_histories.csv``, ``fix2_units.csv``, ``fix3_points.csv`` and ``run_info.json``.
The default ``<out>`` is ``reliability_validation/results/<timestamp>``. Exit code: 0 PASS, 1 FAIL.

Usage::

    python reliability_validation/run_validation.py [--quick] [--app-data PATH ...] [options]
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
# pta-learn caches numba functions next to its sources under the module name it was imported with. Old and new are
# imported here under other names, so give this run its own cache: a cache written by a normal `import pta_learn`
# (pytest, notebooks) would otherwise try to import `pta_learn` and fail.
import tempfile  # noqa: E402
_NUMBA_CACHE = tempfile.mkdtemp(prefix="pta_reliability_numba_")
os.environ["NUMBA_CACHE_DIR"] = _NUMBA_CACHE

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import cases  # noqa: E402
import report_html  # noqa: E402

SAME, INTENDED, UNEXPECTED, NOTE, SKIPPED = "same", "intended change", "unexpected", "note", "skipped"
REGIMES = ["Radial", "Linear-up", "Linear-down", "Boundary", "WBS"]
MATCH_TOL_H = 3.0   # a detected shut-in matches a true one when the starts are within 3 hours


# ----------------------------------------------------------------------------------------
# Old and new pta-learn side by side
# ----------------------------------------------------------------------------------------

class Implementation:
    """One pta-learn source tree imported as ``_pta_learn_<role>`` (pta-learn's own __init__ is not run)."""

    def __init__(self, role, src, version, origin, stub_root):
        self.role, self.src, self.version, self.origin = role, Path(src).resolve(), version, origin
        alias = f"_pta_learn_{role}"
        pkg = Path(stub_root) / alias
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text(f"__path__[:] = [{str(self.src)!r}]\n", encoding="utf-8")
        if str(stub_root) not in sys.path:
            sys.path.insert(0, str(stub_root))
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.tw = importlib.import_module(f"{alias}.ti_workflow")
            self.tpmr_mod = importlib.import_module(f"{alias}.tpmr")
            self.misc = importlib.import_module(f"{alias}.ti_misc")
            self.fe = importlib.import_module(f"{alias}.feature_extraction")
            self.pr = importlib.import_module(f"{alias}.pattern_recognition")
        self.label = "old" if role == "reference" else "new"
        self.sha = {f: hashlib.sha256((self.src / f).read_bytes()).hexdigest()[:12]
                    for f in ("tpmr.py", "ti_workflow.py", "feature_extraction.py", "pattern_recognition.py")}

    # -- transient identification
    def frames(self, pressure, rate):
        return self.misc.to_dataframe(pressure), self.misc.to_dataframe_rate(rate)

    def ti_workflow(self, df_bhp, df_rate, **kw):
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = self.tw.ti_workflow(df_bhp, df_rate, p=None, interval_shutin=5, interval_injection=5, **kw)
        return res, [str(x.message) for x in w if "TPMR" in str(x.message)]

    def tpmr_alone(self, df_bhp):
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.tpmr_mod.TPMR(df_bhp, None, 5)

    # -- classification
    def classify(self, df, **kw):
        """Fresh PTAClassifier, fit + predict_optimize. Returns labels, filter value, output frame, warnings."""
        import matplotlib.pyplot as plt
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                clf = self.fe.PTAClassifier(**kw)
                clf.fit(np.asarray(df.values, dtype=float))
                out, _, _ = clf.predict_optimize()
            except Exception as exc:  # noqa: BLE001 - an error is a result too (all 500 labels count as different)
                plt.close("all")
                return {"labels": np.full(500, -1), "filter": np.nan, "window": np.nan, "out": None,
                        "warnings": [str(x.message) for x in w], "error": f"{type(exc).__name__}: {exc}"}
            plt.close("all")
        msgs = [str(x.message) for x in w if "PTAClassifier" in str(x.message)]
        return {"labels": out.Regime.values.astype(int).copy(), "filter": float(clf.filter_value),
                "window": float(clf.window_length), "out": out.copy(), "warnings": msgs, "error": ""}

    def patterns(self, data):
        import matplotlib.pyplot as plt
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pr = self.pr.PatternRecognition()
            pr.fit([d.copy() for d in data])
            pr.detect_features()
            pr.get_stable_pattern()
            plt.close("all")
        return pr


def _src_version(src):
    pyproject = Path(src).parent / "pyproject.toml"
    if pyproject.is_file():
        for line in pyproject.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("version"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    for dist_info in Path(src).parent.glob("pta_learn-*.dist-info"):
        return dist_info.name[len("pta_learn-"):-len(".dist-info")]
    return "unknown"


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def resolve_reference(args):
    """Public pta-learn: --reference-src, or the PyPI wheel (default 1.1.0, the version the audit read)."""
    if args.reference_src:
        src = Path(args.reference_src).resolve()
        return src, _src_version(src), f"--reference-src {src}"
    wanted = args.reference_version
    if wanted == "latest":
        with urllib.request.urlopen("https://pypi.org/pypi/pta-learn/json", timeout=15) as r:
            wanted = json.load(r)["info"]["version"]
    cache = Path(args.cache_dir).expanduser() / f"pta-learn-{wanted}"
    if not (cache / "pta_learn" / "tpmr.py").is_file():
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
# Helpers
# ----------------------------------------------------------------------------------------

class Results:
    def __init__(self):
        self.rows = []

    def add(self, fix, check, case, expect, outcome, old="", new="", note=""):
        self.rows.append(dict(fix=fix, check=check, case=case, expect=expect, outcome=outcome,
                              old=str(old), new=str(new), note=note))
        mark = {SAME: "=", INTENDED: "+", UNEXPECTED: "!", NOTE: "i", SKIPPED: "-"}[outcome]
        print(f"   [{mark}] {fix} | {check} | {case}: {outcome}" + (f" ({note})" if note and outcome == UNEXPECTED
                                                                     else ""))

    def frame(self):
        return pd.DataFrame(self.rows, columns=["fix", "check", "case", "expect", "outcome", "old", "new", "note"])


def frames_equal(a, b):
    """Same values, NaN positions, dtypes, index and columns."""
    if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
        try:
            pd.testing.assert_frame_equal(a, b, check_exact=True)
            return True
        except AssertionError:
            return False
    return a == b


def tuples_equal(a, b, n):
    return all(frames_equal(x, y) for x, y in zip(a[:n], b[:n]))


def counts(labels):
    lab = np.asarray(labels, dtype=int)
    return dict(zip(REGIMES, np.bincount(lab[lab >= 0], minlength=5).tolist()))


def counts_text(labels):
    if np.all(np.asarray(labels) < 0):
        return "error"
    c = counts(labels)
    return ", ".join(f"{k} {v}" for k, v in c.items() if v)


# ----------------------------------------------------------------------------------------
# Fix 1: missed shut-ins
# ----------------------------------------------------------------------------------------

def score_history(true_si, res, changes=None, t_end=None):
    """Compare a ti_workflow result with the true shut-ins (and the true rate changes, for flowing splits)."""
    shut, flow = res[0], res[1]
    starts = shut["start/hr"].to_numpy(dtype=float) if len(shut) else np.array([])
    found, errors, relabelled = [], [], 0
    for s, e in true_si:
        d = np.abs(starts - s) if len(starts) else np.array([np.inf])
        hit = bool(d.min() < MATCH_TOL_H)
        found.append(hit)
        if hit:
            errors.append(float(d.min()))
        else:
            mid = 0.5 * (s + e)
            if len(flow) and ((flow["start/hr"] <= mid) & (flow["end/hr"] >= mid)).any():
                relabelled += 1
    false = int(sum(1 for st in starts if not any(abs(st - s) < MATCH_TOL_H for s, _ in true_si)))
    spurious = 0
    if changes is not None and len(flow):
        bounds = np.unique(np.concatenate([flow["start/hr"].to_numpy(float), flow["end/hr"].to_numpy(float)]))
        inner = bounds[(bounds > MATCH_TOL_H) & (bounds < (t_end or np.inf) - MATCH_TOL_H)]
        spurious = int(sum(1 for b in inner if np.min(np.abs(changes - b)) >= MATCH_TOL_H))
    flow_h = float((flow["end/hr"] - flow["start/hr"]).sum()) if len(flow) else 0.0
    return dict(found=int(sum(found)), found_mask=found, relabelled=relabelled, false=false, spurious=spurious,
                flowing_h=flow_h, flowing_n=len(flow),
                start_err=float(np.median(errors)) if errors else np.nan)


def fix1(old, new, args, R):
    print("\n== Fix 1: missed shut-ins (rate cross-check in ti_workflow)")
    rows = []
    hist = [(s, n, False) for s in range(args.seeds) for n in (0.02, 0.2)]
    hist += [(s, 0.02, True) for s in range(args.end_seeds)]
    spotlight = None
    for seed, noise, end in hist:
        name = f"seed {seed}, noise {noise:g} bar" + (", ends in a shut-in" if end else "")
        sp, sr, true_si = cases.make_history(n_days=40 if end else 60, seed=seed, noise=noise, end_in_shutin=end)
        b_old, r_old = old.frames(sp, sr)
        b_new, r_new = new.frames(sp, sr)
        res_o, _ = old.ti_workflow(b_old, r_old)
        res_n, warn_n = new.ti_workflow(b_new, r_new)
        changes, t_end = cases.rate_change_times(sr), float(b_new["Time"].iloc[-1])
        so, sn = score_history(true_si, res_o, changes, t_end), score_history(true_si, res_n, changes, t_end)
        identical = tuples_equal(res_o, res_n, 6)
        lost = [i for i, (a, b) in enumerate(zip(so["found_mask"], sn["found_mask"])) if a and not b]
        worse = []
        if lost:
            worse.append(f"new misses {len(lost)} shut-in(s) old found")
        if sn["false"] > so["false"]:
            worse.append(f"new reports {sn['false'] - so['false']} more shut-in(s) that are not real")
        outcome = SAME if identical else (UNEXPECTED if worse else INTENDED)
        note = "; ".join(worse)
        R.add("Fix 1", "Every real shut-in found (synthetic histories)", name,
              "no shut-in lost or invented", outcome, f"{so['found']}/{len(true_si)}", f"{sn['found']}/{len(true_si)}",
              note)
        rows.append(dict(history=name, seed=seed, noise_bar=noise, ends_in_shutin=end, true_shutins=len(true_si),
                         old_found=so["found"], new_found=sn["found"], old_relabelled_flowing=so["relabelled"],
                         new_relabelled_flowing=sn["relabelled"], old_false=so["false"], new_false=sn["false"],
                         old_flowing_intervals=so["flowing_n"], new_flowing_intervals=sn["flowing_n"],
                         old_extra_splits=so["spurious"], new_extra_splits=sn["spurious"],
                         old_flowing_h=round(so["flowing_h"], 1), new_flowing_h=round(sn["flowing_h"], 1),
                         old_extra_splits_per_100h=round(100 * so["spurious"] / max(so["flowing_h"], 1e-9), 2),
                         new_extra_splits_per_100h=round(100 * sn["spurious"] / max(sn["flowing_h"], 1e-9), 2),
                         old_start_err_h=so["start_err"], new_start_err_h=sn["start_err"],
                         added_by_rate_check=sum("rate data shows" in w for w in warn_n),
                         starts_moved=sum("moved" in w for w in warn_n), identical=identical, outcome=outcome))
        if seed == 3 and noise == 0.02 and not end:
            spotlight = _spotlight(sp, sr, true_si, res_o, res_n, b_new)
        # without rate: TPMR alone must not change
        t_o, t_n = old.tpmr_alone(b_old), new.tpmr_alone(b_new)
        R.add("Unchanged", "TPMR without rate data", name, "identical", SAME if tuples_equal(t_o, t_n, 4)
              else UNEXPECTED)
        off, _ = new.ti_workflow(b_new, r_new, check_shutins_with_rate=False)
        R.add("Unchanged", "ti_workflow with check_shutins_with_rate=False", name, "identical",
              SAME if tuples_equal(res_o, off, 6) else UNEXPECTED)

    # real data: expected identical (TPMR finds every shut-in there already)
    real = []
    ti = cases.load_repo_ti()
    if ti is not None:
        real.append(("data/ti_p.csv + ti_r.csv", *ti))
    c5 = cases.load_c5(download=not args.offline)
    if c5 is not None:
        real.append(("C5R (pta-datasets)", *c5))
    else:
        R.add("Fix 1", "Real data unchanged", "C5R (pta-datasets)", "identical", SKIPPED,
              note="could not load C5R (offline?)")
    for name, p, r in real + [(n, p, r) for n, p, r in cases.find_app_datasets(args.app_data)]:
        b_old, r_old = old.frames(p, r)
        b_new, r_new = new.frames(p, r)
        res_o, _ = old.ti_workflow(b_old, r_old)
        res_n, warn_n = new.ti_workflow(b_new, r_new)
        same = tuples_equal(res_o, res_n, 6)
        so_n, sn_n = len(res_o[0]), len(res_n[0])
        if same:
            R.add("Fix 1", "Real data unchanged", name, "identical unless a shut-in was missed", SAME,
                  f"{so_n} shut-ins", f"{sn_n} shut-ins")
        else:
            # a change on real data is only acceptable if the rate check added/moved shut-ins; flag it for review
            R.add("Fix 1", "Real data unchanged", name, "identical unless a shut-in was missed", UNEXPECTED,
                  f"{so_n} shut-ins", f"{sn_n} shut-ins",
                  "; ".join(warn_n) or "outputs differ without a rate-check message")
        t_o, t_n = old.tpmr_alone(b_old), new.tpmr_alone(b_new)
        R.add("Unchanged", "TPMR without rate data", name, "identical", SAME if tuples_equal(t_o, t_n, 4)
              else UNEXPECTED)
    return pd.DataFrame(rows), spotlight


def _spotlight(sp, sr, true_si, res_o, res_n, df_bhp, lo=760.0, hi=1000.0):
    t = df_bhp["Time"].to_numpy()
    keep = (t >= lo) & (t <= hi)
    step = 10
    def iv(res, k):
        d = res[k]
        if not len(d):
            return []
        d = d[(d["end/hr"] >= lo) & (d["start/hr"] <= hi)]
        return [[round(float(a), 2), round(float(b), 2)] for a, b in zip(d["start/hr"], d["end/hr"])]
    def wr(res):
        w = res[5]
        w = w[(w["End Time"] >= lo) & (w["Start Time"] <= hi)]
        return [[round(float(a), 2), round(float(b), 2), round(float(q), 1)]
                for a, b, q in zip(w["Start Time"], w["End Time"], w["Weighted Averaged Rate"])]
    return dict(time=t[keep][::step].round(3).tolist(), pressure=sp.values[keep][::step].round(3).tolist(),
                rate=sr.values[keep][::step].round(1).tolist(),
                true=[[round(a, 2), round(b, 2)] for a, b in true_si if b >= lo and a <= hi],
                old_shutin=iv(res_o, 0), new_shutin=iv(res_n, 0), old_flowing=iv(res_o, 1), new_flowing=iv(res_n, 1),
                old_wrate=wr(res_o), new_wrate=wr(res_n), window=[lo, hi])


# ----------------------------------------------------------------------------------------
# Fix 2: time unit
# ----------------------------------------------------------------------------------------

UNITS = [("seconds", 3600.0), ("minutes", 60.0), ("days", 1 / 24)]


def fix2(old, new, transients, R):
    print("\n== Fix 2: labels independent of the time unit (PTAClassifier time_unit)")
    rows = []
    for name, df in transients.items():
        o_h, n_h = old.classify(df), new.classify(df)
        same_h = np.array_equal(o_h["labels"], n_h["labels"]) and frames_equal(o_h["out"], n_h["out"])
        R.add("Unchanged", "Hours (default): same labels and output as before", name, "identical",
              SAME if same_h else UNEXPECTED, counts_text(o_h["labels"]), counts_text(n_h["labels"]))
        row = dict(transient=name, hours_counts=counts_text(n_h["labels"]), old_filter_hours=round(o_h["filter"], 3),
                   new_filter_hours=round(n_h["filter"], 3))
        for unit, f in UNITS:
            scaled = df.copy()
            scaled["Time"] = scaled["Time"] * f
            o_u = old.classify(scaled)
            n_u = new.classify(scaled, time_unit=unit)
            d_old = int((o_u["labels"] != o_h["labels"]).sum())
            d_new = int((n_u["labels"] != n_h["labels"]).sum())
            row.update({f"old_{unit}_changed": d_old, f"new_{unit}_changed": d_new,
                        f"old_{unit}_counts": counts_text(o_u["labels"]), f"old_{unit}_filter": round(o_u["filter"], 3),
                        f"new_{unit}_filter": round(n_u["filter"], 3)})
            if d_new == 0:
                outcome = INTENDED if d_old else SAME
            else:
                outcome = UNEXPECTED
            R.add("Fix 2", f"Time in {unit} gives the same labels as hours", name,
                  "0 of 500 labels differ from hours", outcome, f"{d_old} of 500 differ", f"{d_new} of 500 differ",
                  "" if d_new == 0 else "new labels still depend on the unit")
        # limitation: seconds passed without saying so
        scaled = df.copy()
        scaled["Time"] = scaled["Time"] * 3600.0
        n_s = new.classify(scaled)
        d = int((n_s["labels"] != n_h["labels"]).sum())
        warned = any("time_unit" in w for w in n_s["warnings"])
        row.update(new_seconds_undeclared_changed=d, new_seconds_undeclared_warned=warned)
        R.add("Fix 2", "Limit: seconds passed without time_unit", name, "warning shown", NOTE if warned else UNEXPECTED,
              "", f"{d} of 500 differ, warning {'shown' if warned else 'NOT shown'}",
              "" if warned else "no warning for time values in seconds")
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# Fix 3: non-positive derivative points
# ----------------------------------------------------------------------------------------

def _break(df, kind, n, seed):
    rng = np.random.default_rng(seed)
    lo, hi = int(0.4 * len(df)), int(0.92 * len(df))
    idx = np.sort(rng.choice(np.arange(lo, hi), size=min(n, hi - lo), replace=False))
    broken = df.copy()
    if kind == "negative":
        broken.loc[idx, "Derivative"] = -0.1 * broken.loc[idx, "Derivative"]
    elif kind == "zero":
        broken.loc[idx, "Derivative"] = 0.0
    else:
        broken.loc[idx, "Derivative"] = np.nan
    return broken, df.drop(index=idx).reset_index(drop=True)


def fix3(old, new, transients, variants, R):
    print("\n== Fix 3: non-positive derivative points")
    rows = []
    for ti, (name, df) in enumerate(transients.items()):
        o_c, n_c = old.classify(df), new.classify(df)
        same = np.array_equal(o_c["labels"], n_c["labels"]) and frames_equal(o_c["out"], n_c["out"])
        R.add("Unchanged", "Clean derivative: same labels and output as before", name, "identical",
              SAME if same else UNEXPECTED, counts_text(o_c["labels"]), counts_text(n_c["labels"]))
        for kind, n in variants:
            broken, dropped = _break(df, kind, n, seed=1000 + ti)
            truth = new.classify(dropped)["labels"]  # the same transient without those points
            o_b, n_b = old.classify(broken), new.classify(broken)
            d_old, d_new = int((o_b["labels"] != truth).sum()), int((n_b["labels"] != truth).sum())
            warned = any(f"{n} of" in w for w in n_b["warnings"])
            outcome = (INTENDED if d_old else SAME) if (d_new == 0 and warned) else UNEXPECTED
            case = f"{name}: {n} {kind}"
            R.add("Fix 3", "Bad points do not move other labels", case,
                  "0 of 500 labels differ from the transient without those points", outcome,
                  f"{d_old} of 500 differ", f"{d_new} of 500 differ",
                  "" if outcome != UNEXPECTED else ("labels differ" if d_new else "no warning"))
            rows.append(dict(transient=name, kind=kind, bad_points=n, old_changed=d_old, new_changed=d_new,
                             truth_counts=counts_text(truth), old_counts=counts_text(o_b["labels"]),
                             new_counts=counts_text(n_b["labels"]),
                             old_radial=counts(o_b["labels"])["Radial"], new_radial=counts(n_b["labels"])["Radial"],
                             truth_radial=counts(truth)["Radial"], warned=warned, outcome=outcome))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# Nothing else changed
# ----------------------------------------------------------------------------------------

def unchanged_patterns(old, new, R):
    print("\n== Unchanged: PatternRecognition on the repository's pattern sets")
    for kind, data in cases.pattern_sets().items():
        po, pn = old.patterns(data), new.patterns(data)
        same = all(frames_equal(a, b) for a, b in zip(po.output, pn.output)) and \
            frames_equal(po.stable_pattern_intervals, pn.stable_pattern_intervals) and \
            po.pattern_recognized == pn.pattern_recognized
        def fmt(pr):
            iv = pr.stable_pattern_intervals
            parts = [f"{c} {iv[c]['start']:.3g}-{iv[c]['end']:.3g} h" for c in iv.columns if not iv[c].isna().any()]
            return "; ".join(parts) or "none"
        R.add("Unchanged", "PatternRecognition stable pattern", f"{kind} pattern (3 transients)", "identical",
              SAME if same else UNEXPECTED, fmt(po), fmt(pn))


def repo_tests(R):
    print("\n== Repository tests (pytest)")
    t0 = time.time()
    env = dict(os.environ)
    env.pop("NUMBA_CACHE_DIR", None)  # this run's cache holds functions compiled under the side-by-side names
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                          cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    tail = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1:] or ["no output"]
    R.add("Unchanged", "Repository tests (pytest)", "tests/", "all pass", SAME if proc.returncode == 0 else UNEXPECTED,
          "", tail[0], "" if proc.returncode == 0 else proc.stdout[-2000:])
    return dict(returncode=proc.returncode, summary=tail[0], seconds=round(time.time() - t0, 1))


# ----------------------------------------------------------------------------------------
# Summary and main
# ----------------------------------------------------------------------------------------

def write_summary(out, info, res, h1, u2, p3):
    def tab(df):
        if df.empty:
            return "_none_\n"
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        def cell(v):
            if isinstance(v, (float, np.floating)):
                return "" if pd.isna(v) else f"{v:.3g}"
            return str(v).replace("|", "/")
        for _, r in df.iterrows():
            lines.append("| " + " | ".join(cell(r[c]) for c in cols) + " |")
        return "\n".join(lines) + "\n"
    by = res.groupby(["fix", "outcome"]).size().unstack(fill_value=0)
    md = [f"# Reliability validation: {'PASS' if info['passed'] else 'FAIL'}\n",
          f"Old: {info['reference']['origin']}. New: this repository ({info['candidate']['git']}). "
          f"{info['started']}, {info['duration_s']:.0f} s.\n",
          "## Verdict\n", *[f"- {v}\n" for v in info["verdict_lines"]],
          "\n## Checks by outcome\n", tab(by.reset_index()),
          "\n## Fix 1: missed shut-ins\n", tab(h1),
          "\n## Fix 2: time unit\n", tab(u2),
          "\n## Fix 3: non-positive derivative\n", tab(p3),
          "\n## Every check\n", tab(res)]
    (out / "reliability_validation_summary.md").write_text("".join(md), encoding="utf-8")


def verdict_lines(res, h1, u2, p3):
    lines = []
    if len(h1):
        lines.append(f"Fix 1: real shut-ins found in {len(h1)} synthetic histories went from "
                     f"{int(h1.old_found.sum())} to {int(h1.new_found.sum())} of {int(h1.true_shutins.sum())}; "
                     f"real shut-ins relabelled as flowing went from {int(h1.old_relabelled_flowing.sum())} to "
                     f"{int(h1.new_relabelled_flowing.sum())}.")
        lines.append(f"Fix 1 side effect: flowing intervals went from {int(h1.old_flowing_intervals.sum())} to "
                     f"{int(h1.new_flowing_intervals.sum())}, because recovered shut-ins split long intervals; LMIR "
                     f"(unchanged) splits where the rate did not change {h1.old_extra_splits.sum():.0f} → "
                     f"{h1.new_extra_splits.sum():.0f} times, "
                     f"{100 * h1.old_extra_splits.sum() / max(1.0, h1.old_flowing_h.sum()):.1f} → "
                     f"{100 * h1.new_extra_splits.sum() / max(1.0, h1.new_flowing_h.sum()):.1f} per 100 flowing hours.")
    if len(u2):
        old_max = max(int(u2[c].max()) for c in u2.columns if c.startswith("old_") and c.endswith("_changed"))
        new_max = max(int(u2[c].max()) for c in u2.columns if c.startswith("new_") and c.endswith("_changed")
                      and "undeclared" not in c)
        lines.append(f"Fix 2: with time_unit set, seconds, minutes and days give the hours labels on all {len(u2)} "
                     f"transients (largest difference {new_max} of 500 labels, was {old_max}).")
    if len(p3):
        lines.append(f"Fix 3: on {len(p3)} broken transients, labels moved by bad derivative points: "
                     f"{int(p3.new_changed.max())} at most (was up to {int(p3.old_changed.max())}, "
                     f"{p3.old_changed.mean():.0f} on average).")
    u = res[res.fix == "Unchanged"]
    lines.append(f"Elsewhere: {int((u.outcome == SAME).sum())} of {len(u)} 'should not change' checks are identical.")
    n_bad = int((res.outcome == UNEXPECTED).sum())
    lines.append("No unexpected changes." if n_bad == 0 else f"{n_bad} unexpected result(s): see the report.")
    return lines


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="the audit's cases only (a few minutes)")
    ap.add_argument("--app-data", nargs="*", default=[],
                    help="app dataset folders (with _aw/<well>_BHP.pkl and _RATE.pkl) to add to the real-data check")
    ap.add_argument("--reference-src", help="folder of the old pta_learn package (default: PyPI wheel)")
    ap.add_argument("--reference-version", default="1.1.0", help="public pta-learn version (default 1.1.0; 'latest')")
    ap.add_argument("--cache-dir", default="~/.cache/pta-learn-validation")
    ap.add_argument("--out", help="output folder (default reliability_validation/results/<timestamp>)")
    ap.add_argument("--seeds", type=int, help="synthetic injector seeds (x2 noise levels); default 10, quick 6")
    ap.add_argument("--end-seeds", type=int, help="histories that end in a shut-in; default 6, quick 4")
    ap.add_argument("--synthetic", type=int, help="synthetic transients besides the 6 repo ones; default 6, quick 0")
    ap.add_argument("--no-pytest", action="store_true", help="skip the repository's test suite")
    ap.add_argument("--offline", action="store_true", help="do not download the C5R dataset")
    ap.add_argument("--skip", nargs="*", default=[], choices=["fix1", "fix2", "fix3", "patterns"])
    a = ap.parse_args(argv)
    a.seeds = a.seeds if a.seeds is not None else (6 if a.quick else 10)
    a.end_seeds = a.end_seeds if a.end_seeds is not None else (4 if a.quick else 6)
    a.synthetic = a.synthetic if a.synthetic is not None else (0 if a.quick else 6)
    return a


def main(argv=None):
    args = parse_args(argv)
    started = datetime.now(timezone.utc)
    out = Path(args.out) if args.out else HERE / "results" / started.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    stub = out / ".stubs"
    t0 = time.time()

    print("Loading old and new pta-learn")
    ref_src, ref_ver, ref_origin = resolve_reference(args)
    old = Implementation("reference", ref_src, ref_ver, ref_origin, stub)
    new = Implementation("candidate", REPO_ROOT / "pta_learn", _src_version(REPO_ROOT / "pta_learn"),
                         "this repository", stub)
    print(f"  old: {ref_origin}\n  new: {new.src}")

    R = Results()
    h1, spot, u2, p3 = pd.DataFrame(), None, pd.DataFrame(), pd.DataFrame()
    transients = cases.reference_transients()
    transients.update(cases.synthetic_transients(args.synthetic))
    if "fix1" not in args.skip:
        h1, spot = fix1(old, new, args, R)
    if "fix2" not in args.skip:
        t2 = dict(list(transients.items())[:2]) if args.quick else transients
        u2 = fix2(old, new, t2, R)
    if "fix3" not in args.skip:
        clean = cases.synthetic_transients(2 if args.quick else 4, seed=11)
        clean = {f"clean {k}": v for k, v in clean.items()}
        t3 = {**dict(list(transients.items())[:2 if args.quick else 6]), **clean}
        variants = [("negative", 6), ("zero", 6)] if args.quick else \
            [("negative", 1), ("negative", 6), ("negative", 20), ("zero", 6), ("nan", 6)]
        p3 = fix3(old, new, t3, variants, R)
    if "patterns" not in args.skip:
        unchanged_patterns(old, new, R)
    tests = None if args.no_pytest else repo_tests(R)

    res = R.frame()
    passed = bool((res.outcome != UNEXPECTED).all())
    info = dict(started=started.strftime("%Y-%m-%d %H:%M UTC"), duration_s=time.time() - t0, passed=passed,
                quick=args.quick, args={k: v for k, v in vars(args).items()},
                reference=dict(version=old.version, origin=old.origin, src=str(old.src), sha256=old.sha),
                candidate=dict(version=new.version, git=_git("rev-parse", "--short", "HEAD") or "unknown",
                               branch=_git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
                               src=str(new.src), sha256=new.sha),
                pytest=tests,
                env=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                         platform=platform.platform(), plotly=report_html.plotly_version()),
                counts=res.outcome.value_counts().to_dict())
    info["verdict_lines"] = verdict_lines(res, h1, u2, p3)

    res.to_csv(out / "results.csv", index=False)
    h1.to_csv(out / "fix1_histories.csv", index=False)
    u2.to_csv(out / "fix2_units.csv", index=False)
    p3.to_csv(out / "fix3_points.csv", index=False)
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    write_summary(out, info, res, h1, u2, p3)
    report_html.write(out, info, res, h1, spot, u2, p3)
    shutil.rmtree(stub, ignore_errors=True)
    shutil.rmtree(_NUMBA_CACHE, ignore_errors=True)

    print(f"\n{'PASS' if passed else 'FAIL'}: " + " ".join(info["verdict_lines"]))
    print(f"Report: {out / report_html.REPORT_NAME}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
