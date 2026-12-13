# Transient quality scores validation

This folder checks the faster `transient_quality_scores.compute_scores` in this repository against the public
pta-learn release (latest on PyPI): same scores, how much faster, on app datasets, the repository's own data,
synthetic well histories, stress variants and edge cases. It writes an interactive `quality_scores_validation_report.html`.

| File | What it does |
|---|---|
| `run_validation.py` | Entry point: datasets, synthetic histories, stress scenarios, both implementations side by side, timing, result checks, reports |
| `synthetic.py` | Synthetic well histories (pressure, rate and a TI table) with different noise, rounding, period lengths, gaps and drift; stress variants |
| `edge_cases.py` | Named edge cases and random inputs on the public functions of `transient_quality_scores`, compared strictly between the two implementations |
| `report_html.py` | Self-contained HTML report (plotly embedded, opens offline) |

## Running it

Needs Python with numpy, pandas, scipy and plotly. These are pta-learn's own dependencies; plotly is only
used for the charts. Run from the repository root:

```bash
# default run: repository data, 16 synthetic histories, 7 stress scenarios, 271 edge cases and
# 2000 random inputs (about 15 minutes on 4 CPUs, most of it public pta-learn on rounded rates)
python quality_scores_validation/run_validation.py

# one dataset, or every dataset under a folder (searched recursively for _aw/state.json)
python quality_scores_validation/run_validation.py path/to/e2_boundary_case
python quality_scores_validation/run_validation.py path/to/datasets --out my_results

# only your datasets, quickly: no synthetic histories, no stress, fewer random inputs
python quality_scores_validation/run_validation.py path/to/datasets --models none --stress none --fuzz 300

# quick check of everything (a few minutes)
python quality_scores_validation/run_validation.py --quick

# the app resamples differently? set the bins given to compute_scores ('none' = raw series)
python quality_scores_validation/run_validation.py path/to/datasets --pressure-resample none --rate-resample 1h
```

Open `<out>/quality_scores_validation_report.html` in a browser; the default `<out>` is `quality_scores_validation/results/<timestamp>/`.
The exit code is 0 when every check passes and 1 otherwise.

### Dataset layout

The same layout as `bourdet_validation`:

```
<dataset>/
  _aw/
    state.json                      TI table (table.ti_table_state.data) and well description (store.ti_store)
    <well>_BHP.pkl                  pressure series (DatetimeIndex)
    <well>_RATE.pkl                 rate series (DatetimeIndex)
```

- The BHP and RATE file names come from `state.json` (`well`, `pressure label`, `rate label`). If those files
  are missing, the script looks for a single `*_BHP.pkl` / `*_RATE.pkl`, then for `df_p` / `df_q` in
  `state.json`. Pickles are loaded with a restricted unpickler that accepts only numpy and pandas objects.
- The TI table needs `start/timestamp`, `end/timestamp` and `duration/hr` (text timestamps are parsed).
  `start/hr`, `end/hr` and `status` are kept when present; other columns are dropped, so only what
  `compute_scores` uses goes in.
- `compute_scores` is given the series resampled to 5 min pressure and 1 h rate (mean of each bin), as its
  docstring recommends (`--pressure-resample`, `--rate-resample`).
- If the TI table already holds `pressure_stability_score`, `rate_stability_score` or
  `rate_change_significance_score`, public pta-learn's scores from this run are compared with them for
  information only. They differ when the app used other resampling; that does not affect the verdict.

`--write-inputs` saves the synthetic histories in this layout under `<out>/inputs/`, so they can be fed back
in like any dataset.

### Which implementations are compared

- **Reference:** public pta-learn, by default the latest release on PyPI. The script uses the installed
  `pta-learn` when it is that version and is not this repository. Otherwise it downloads the wheel once
  into `~/.cache/pta-learn-quality-scores-validation`. Use `--reference-version 1.1.0` to pin a version, or
  `--reference-src DIR` to point at a `pta_learn` folder.
- **Candidate:** `pta_learn/` from this repository (`--candidate-src` to change it).

Both are imported side by side in one process under their own names (`_pta_learn_reference`,
`_pta_learn_candidate`).

## What it checks

1. **Well histories.** For every case, public pta-learn and the repo run on copies of the same inputs. These
   must be identical, with no tolerance (values, dtypes, index, columns; or the same exception):
   - the scores table and rate percentiles from `compute_scores(transients, rate, pressure)`;
   - the scores table from `compute_scores(..., merge=False)` and the feature table from `compute_features`
     (`--no-extra-checks` skips these two).

   Inputs:
   - `data/ti_p.csv` and `data/ti_r.csv` with the transients public `ti_workflow` finds in them;
   - datasets given on the command line;
   - **synthetic histories** (`--synthetic-cases`, `--models`), 30 to 730 days of 1-minute pressure and rate
     with injection periods and shut-ins: `baseline`, `noisy`, `quantized` (rates in steps of 50, pressure to 0.1 bar),
     `constant_rate` (flat rates, so many tied Wilcoxon samples), `short_periods`, `long_periods`, `gaps`
     (missing stretches) and `drift`;
   - **stress variants** (`--stress`) of one one-year history: `raw` (1-minute series, no resampling),
     `long` (three years), `many` (a 6 h transient every 2 h for 60 days, overlapping), `unsorted` (shuffled
     index), `duplicates` (repeated timestamps), `tz_aware` (index and TI times with a time zone) and `irregular` (random
     sampling times).
2. **Edge cases**, which call `extract_pressure_features`, `extract_rate_features`,
   `extract_stat_test_results`, `compute_features` and `compute_scores` directly:
   - windows before, at, across and after the series; empty and one-point windows; bounds exactly on samples;
   - sorted, unsorted, duplicated, tz-aware, second-resolution, integer and non-time indexes;
   - NaN, inf, huge and tiny values, float32, int, nullable and object data, DataFrames;
   - durations of 0, NaN, inf, negative and around the Wilcoxon size limits;
   - every Wilcoxon path (exact, permutation, normal approximation, zero differences) and 72 tie patterns
     with 3 to 13 pairs;
   - `compute_scores` on odd TI tables: empty, text timestamps, NaT, NaN durations, overlapping, unsorted;
   - `--fuzz` random inputs (default 2000) across these functions.

   Each must give identical results or raise the same exception type in both implementations.
3. **Timing.** `compute_scores` time per case for public and repo after a warm-up call in the same process
   (`--repeats` alternating runs, medians; a case stops repeating once public pta-learn has used
   `--max-repeat-seconds`, default 5 s). `--plot-datasets` sets how many cases the report draws.

## Output

| Path | Contents |
|---|---|
| `quality_scores_validation_report.html` | Verdict, what changed, KPIs, speed-up charts, sortable per-case table, pressure with transients and the three scores (public vs repo) for a few cases, result checks, edge cases, inputs |
| `quality_scores_validation_summary.md` | The same results as text |
| `timing.csv`, `timing_totals.csv` | Per case and per scenario: transients, points, public / repo time, speed-up, time saved, ms per transient |
| `equality.csv` | Every comparison (case, call, check) and its outcome |
| `scores.csv` | Per case: mean of each public score, NaN scores, whether the repo's scores are identical |
| `edge_cases.csv` | Every named edge case and any random input that differed |
| `run_info.json` | Arguments, environment, implementations (version, source, sha256), cases, totals, stored-score comparison |
| `inputs/<case>/_aw/` | With `--write-inputs`: synthetic histories as datasets |
