# Bourdet derivative validation

This folder checks the vectorized `der()` in this repository against the public pta-learn release
(latest on PyPI): same results, how much faster, on real datasets, synthetic datasets and edge cases.
It writes an interactive `report.html`.

| File | What it does |
|---|---|
| `run_validation.py` | Entry point: datasets, stress scenarios, synthetic datasets, edge cases, timing, outputs, reports |
| `synthetic.py` | Well-test models (Laplace space + Stehfest) that produce pressure responses with different derivative shapes |
| `edge_cases.py` | Named edge cases, full-pipeline cases and random inputs, compared strictly between the two implementations |
| `report_html.py` | Self-contained HTML report (plotly embedded, opens offline) |

## Running it

Needs Python with numpy, pandas, scipy and plotly. These are pta-learn's own dependencies; plotly is only
used for the charts.

```bash
# one dataset
python bourdet_validation/run_validation.py path/to/e2_boundary_case

# every dataset under a folder (searched recursively for _aw/state.json)
python bourdet_validation/run_validation.py path/to/datasets --out my_results

# quicker: no densified scenarios, no synthetic datasets, fewer random inputs
python bourdet_validation/run_validation.py path/to/datasets --densify "" --synthetic none --fuzz 300

# bigger stress (1 s sampling is ~10 million points for a 3000 h record)
python bourdet_validation/run_validation.py path/to/datasets --densify 1min,10s,1s
```

Open `<out>/report.html` in a browser; the default `<out>` is `bourdet_validation/results/<timestamp>/`. The
exit code is 0 when every check passes and 1 otherwise.

### Dataset layout

```
<dataset>/
  _aw/
    state.json                      TI table, breakpoints, weighted rates (store.ti_store, table.ti_table_state)
    <well>_BHP.pkl                  pressure series (DatetimeIndex)
    <well>_RATE.pkl                 rate series (DatetimeIndex)
    loglog_transients/              optional: loglogs already computed by the app
      _info.csv
      <well>_<start>_<hours>.pkl
```

The BHP and RATE file names come from `state.json` (`well`, `pressure label`, `rate label`). If those files
are missing, the script looks for a single `*_BHP.pkl` / `*_RATE.pkl`. Pickles are loaded with a restricted
unpickler that accepts only numpy and pandas objects.

### Which implementations are compared

- **Reference:** public pta-learn, by default the latest release on PyPI. The script uses the installed
  `pta-learn` when it is that version and is not this repository. Otherwise it downloads the wheel once
  into `~/.cache/pta-learn-bourdet-validation`. Use `--reference-version 1.1.0` to pin a version, or
  `--reference-src DIR` to point at a `pta_learn` folder.
- **Candidate:** `pta_learn/` from this repository (`--candidate-src` to change it).

Only `bourdet_derivative.py` and `superposition_calculation.py` are imported from each, under separate
names, so both run side by side in one process.

## What it checks

For each transient whose `loglog` flag is set in the TI table (`--all-transients` for all of them):

1. **Original data.** Calls `cal_loglog_inj` (L = 0.2) or `cal_loglog_shut` (L = 0.1) on the dataset with
   both implementations, as the app does. The whole output frame must match, including `Superposition`.
   Then `der` is compared over extra smoothing factors (`--L-sweep`).
2. **Stress scenarios** (`--densify`, default `1min,10s`). The pressure series is resampled to a denser,
   irregular grid. Every original sample is kept, extra points are linearly interpolated, and the grid gets
   ±25% jitter plus 0.001 bar noise. Both implementations run on these much longer transients.
3. **Synthetic datasets** (`--synthetic`, default all eight models). The original pressure is fitted with
   a radial-flow model (pressure scale, skin). Each model then keeps that fit and adds one feature:

   | Model | Expected derivative |
   |---|---|
   | `radial` | flat |
   | `wellbore_storage` | unit slope, hump, then flat |
   | `fracture` (infinite conductivity) | half slope, then flat |
   | `dual_porosity` | flat, dip, flat |
   | `sealing_fault` | flat, then doubles |
   | `channel` (two parallel faults) | flat, then half slope |
   | `closed_boundary` | rises in drawdowns, falls in build-ups |
   | `constant_pressure` | falls |

   Pressures are computed at the dataset's own timestamps by superposing the model over the weighted rate
   history in `state.json`, so the TI table still applies. Each synthetic dataset is written as a complete
   app dataset to `<out>/synthetic_datasets/<dataset>__synthetic_<model>/_aw`:
   - new `<well>_BHP.pkl`, the `resampled/` pressure copies, `df_p` and the pressure traces in the stored
     figures;
   - loglogs from public pta-learn in `loglog_transients/` and `state.json`.

   Results computed from the old loglogs are removed: performance indicators (WPI/RPI/CPI/BFD), stable
   patterns and the PR stores, tables and figures. The TI table's stability columns still describe the
   original data. These datasets are then validated like real ones. `--synthetic-noise` adds gauge noise.
4. **Edge cases**, which need no dataset:
   - named cases: empty and short inputs, ties, NaN/inf, overflow, unsorted times, int/float32/nullable
     columns, odd L values, repeated superposition (ZeroDivisionError), a 200 000-point transient;
   - full `cal_loglog` cases on hand-made series;
   - `--fuzz` random inputs (default 3000).

   Each must give an identical frame (values, NaN positions, dtypes, index) or the same exception type.
5. **Timing** of `der` alone (the changed function) and of the full `cal_loglog_*` call, per transient
   and scenario, with the same input for both implementations. Repeats alternate between the two; the
   report gives medians (`--repeats`, `--stress-repeats`, `--min-time`).

## Output

| Path | Contents |
|---|---|
| `report.html` | Verdict, summary of changes, KPIs, speed-up charts, sortable per-transient table, public-vs-repo derivative overlays (real and synthetic), result checks, edge cases, dataset details |
| `summary.md` | The same results as text |
| `timing.csv`, `timing_totals.csv` | Per transient/scenario and per dataset/scenario: points, path used, median and best times for both implementations, speed-up, time saved |
| `equality.csv`, `edge_cases.csv` | Every comparison and its outcome |
| `run_info.json` | Arguments, environment, implementations (version, source, sha256), dataset notes, totals |
| `datasets/<dataset>__public-<ver>/_aw`, `datasets/<dataset>__repo-<ver>/_aw` | App-loadable copies with loglogs from each implementation. The public copy is the dataset with every loglog regenerated from its own pressure data. |
| `synthetic_datasets/<dataset>__synthetic_<model>/_aw` | App-loadable synthetic datasets |

The report also compares the recomputed loglogs with the loglogs stored in each input dataset. That check is
informational: it flags stored files that don't match their own pressure data, such as an edited transient.
Pass or fail is decided by public vs repo.
