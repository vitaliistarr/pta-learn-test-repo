# Reliability validation: the audit's three top fixes, old vs new

This folder checks the three high-severity reliability fixes on this branch against the public pta-learn release
(1.1.0 from PyPI, the version the audit read). It runs both side by side and writes an easy-to-read
`reliability_validation_report.html`: a verdict at the top, then one section per fix with what was wrong, what the
fix does, what a user will notice, before/after charts and tables.

| Fix | Where | What changes |
|---|---|---|
| 1. One missed shut-in corrupts its neighbours | `tpmr.py`, `ti_workflow.py` | `ti_workflow` cross-checks shut-ins against the rate data: a zero-rate period with no pressure valley gets one, and a shut-in start that sits hours before the rate stopped is moved to where it stopped. `check_shutins_with_rate=False` restores the old path; `TPMR()` without rate data is unchanged. |
| 2. Regime labels depend on the time unit | `feature_extraction.py`, `pattern_recognition.py` | `PTAClassifier(time_unit='hours')` (also `'minutes'`, `'seconds'`, `'days'`) converts time to hours inside; output time stays in the unit passed. Hours: unchanged. |
| 3. Non-positive derivative points distort labels | `feature_extraction.py` | `PTAClassifier.fit` leaves out zero, negative or missing derivative points (interpolated across) and warns with their count. Clean data: unchanged. |

Every result is sorted into **same** (old = new, expected where a fix doesn't apply), **intended change** (the
result changed and matches the known answer) or **unexpected** (anything else; the run then fails).

| File | What it does |
|---|---|
| `run_validation.py` | Entry point: loads old and new side by side, runs all checks, writes the reports |
| `cases.py` | Inputs: synthetic injector histories with known shut-ins, synthetic log-log transients, the repository's data, the C5R dataset, app datasets |
| `report_html.py` | Self-contained HTML report (plotly embedded, opens offline) |

## Running it

Needs pta-learn's dependencies (numpy, pandas, scipy, scikit-learn, scikit-optimize, numba, kneebow, matplotlib) and
plotly for the charts. Run from the repository root:

```bash
# default run: 26 synthetic injector histories, 12 transients in 3 time units, 50 broken transients,
# real data (ti_p/ti_r and C5R), pattern recognition and the repository's tests (about 4 minutes)
python reliability_validation/run_validation.py

# quick check: the audit's cases only (about a minute)
python reliability_validation/run_validation.py --quick

# add your own pressure/rate histories (folders with _aw/<well>_BHP.pkl and _aw/<well>_RATE.pkl)
python reliability_validation/run_validation.py --app-data path/to/datasets
```

Open `<out>/reliability_validation_report.html`; the default `<out>` is `reliability_validation/results/<timestamp>/`.
Exit code 0 means PASS (no unexpected change), 1 means FAIL.

Other options: `--reference-src PATH` (an old `pta_learn` folder instead of the PyPI wheel), `--reference-version`,
`--seeds`, `--end-seeds`, `--synthetic`, `--skip fix1 fix2 fix3 patterns`, `--no-pytest`, `--offline` (don't
download C5R).

## What is checked

**Fix 1.** Synthetic injectors (60 days of 1-minute data, 1 to 3 rate steps per injection, shut-ins of 12 to 48 h,
noise 0.02 and 0.2 bar, plus records that end in a shut-in). A detected shut-in counts as found when it starts within
3 h of the true start. Intended change: no shut-in that old found is lost, none are invented, and the found count
does not drop. Real data (`data/ti_*.csv`, C5R) must be identical. `TPMR` without rate data and `ti_workflow` with
`check_shutins_with_rate=False` must be identical to old on every input.

**Fix 2.** The six repository transients and six synthetic ones, in hours, seconds, minutes and days. New with
`time_unit` set must give exactly the hours labels; new in hours must be identical to old in hours. Seconds passed
without `time_unit` is shown as a known limit (a warning is expected).

**Fix 3.** Transients with 1, 6 or 20 negative, 6 zero and 6 missing derivative points. New must give exactly the
labels of the same transient with those points removed, and warn. Clean transients must be identical to old.

**Elsewhere.** `PatternRecognition` on the Stable and Changing sets must be identical, and the repository's pytest
suite must pass.

## Outputs

`reliability_validation_report.html`, `reliability_validation_summary.md`, `results.csv` (every check),
`fix1_histories.csv`, `fix2_units.csv`, `fix3_points.csv`, `run_info.json`.
