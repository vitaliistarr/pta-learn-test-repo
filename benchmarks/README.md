# Bourdet derivative stress test

`bourdet_stress_test.py` checks that the vectorized `der()` in this repository gives the same loglog
transients as the public pta-learn release, and measures how much faster it is. It runs on any dataset
folder laid out the way the app saves it:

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
are missing, the script looks for a single `*_BHP.pkl` / `*_RATE.pkl`.

## Running it

Needs Python with numpy and pandas (the versions pta-learn pins: numpy 2.1.3, pandas 2.2.3). Nothing
else from pta-learn has to be installed.

```bash
# one dataset
python benchmarks/bourdet_stress_test.py path/to/e2_boundary_case

# every dataset under a folder (searched recursively for _aw/state.json)
python benchmarks/bourdet_stress_test.py path/to/datasets --out results_run1

# bigger stress scenarios (1 s sampling makes ~10 million points for a 3000 h record)
python benchmarks/bourdet_stress_test.py path/to/datasets --densify 1min,10s,1s
```

The exit code is 0 when every equality check passes and 1 otherwise.

### Which implementations are compared

- **Reference:** the public pta-learn release, by default the latest on PyPI. The script uses the
  installed `pta-learn` when it is that version and is not this repository (editable installs are
  skipped). Otherwise it downloads the wheel once into `~/.cache/pta-learn-bourdet-stress`. Use
  `--reference-version 1.1.0` to pin a version, or `--reference-src DIR` to point at a `pta_learn` folder.
- **Candidate:** `pta_learn/` from this repository (`--candidate-src` to change it).

Only `bourdet_derivative.py` and `superposition_calculation.py` are imported from each, under separate
names, so both versions run side by side in one process. The report records each version, where it came
from, a sha256 of its `bourdet_derivative.py`, and whether its `der` is the loop or the vectorized one.

## What it does

For every transient whose `loglog` flag is set in the TI table (`--all-transients` for all of them):

1. **Original data.** Calls `cal_loglog_inj` (L = 0.2) or `cal_loglog_shut` (L = 0.1) on the dataset with
   both implementations, as the app does. The whole output frame must be equal, including `Superposition`.
   Then `der` is checked over extra smoothing factors (`--L-sweep`, default 0.05 to 1.0).
2. **Stress scenarios** (`--densify`, default `1min,10s`). The pressure series is resampled to a denser,
   irregular grid. Every original sample is kept, so transient starts and jumps are unchanged, extra points
   are linearly interpolated, and the grid gets ±25% jitter plus 0.001 bar noise (`--jitter`, `--noise`,
   `--seed`). Both implementations run again on these much longer transients.
3. **Timing** for every transient and scenario, using the same input for both implementations:
   - `der` on its own, which is the function that changed;
   - the full `cal_loglog_*` call, which also includes data selection and superposition time.

   Repeats alternate between the two implementations; the report gives the median and best of
   `--repeats` (original data) or `--stress-repeats` (stress scenarios). Tiny inputs are run in a loop so
   that each sample lasts at least `--min-time` seconds.
4. **App-loadable outputs.** For each implementation the script writes a copy of the dataset at
   `<out>/datasets/<dataset>__public-<version>/_aw` and `<out>/datasets/<dataset>__repo-<version>/_aw`.
   Each copy contains:
   - `loglog_transients/*.pkl`: DataFrames with `Delta_Time`, `Delta_Pressure`, `Derivative` and a
     RangeIndex;
   - `loglog_transients/_info.csv`;
   - `state.json`, with `store.ti_store.loglog[<id>].dt_dp_drv` replaced by the new results.

   File names, `_info.csv` rows, `q`, `q_`, `type` and `bourdet_dp` are taken from the input dataset when
   it has them, and computed as the app does when it doesn't. Everything else in `state.json` is unchanged.
   Load either folder in the app to look at the results. `--outputs-only` skips copying the other `_aw`
   files.
5. **Consistency checks against the input.** Recomputed loglogs are compared with the input dataset's own
   `loglog_transients/*.pkl` and `state.json` loglogs. These checks are informational; only the public vs
   repo comparison decides pass or fail. The script also checks that the BHP pkl is the same series as
   `state.json` `df_p`, which the TI table times refer to. If it isn't, it uses `df_p` and says so
   (`--pressure-source` overrides this).

## Output

| File | Contents |
|---|---|
| `summary.md` | Verdict, implementations, speed-up totals, per-dataset notes and per-transient timings |
| `timing.csv` | One row per transient and scenario: points, rows out, L, median and best times (s) for `der` and `cal_loglog`, both implementations |
| `timing_totals.csv` | Per dataset and scenario: summed median times, time saved and speed-up |
| `equality.csv` | Every equality check: rows, max abs and rel difference, equal, bit-identical |
| `run_info.json` | Arguments, environment (Python, numpy, pandas, CPU), implementations, dataset notes, totals |
| `datasets/` | App-loadable dataset copies, one per implementation |

Speed-up is the public median time divided by the repo median time. On very short transients (about 10
points) the vectorized `der` can be slightly slower, because NumPy's fixed overhead is larger than the work
saved. The gain grows with the number of points; see the stress scenarios.

Pickles in a dataset are loaded with a restricted unpickler that only accepts numpy and pandas objects.
