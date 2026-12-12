# Weighted average rate validation

This folder checks the faster `ti_workflow.calculate_weighted_averaged_rate` in this repository against the
public pta-learn release (latest on PyPI): same weighted rates to the last bit, and how much faster. It runs on
your app datasets, the repository's reference data, synthetic rate histories, stress variants and edge cases,
and writes an interactive `weighted_rate_validation_report.html`.

| File | What it does |
|---|---|
| `run_validation.py` | Entry point: datasets, both implementations side by side, stress scenarios, timing, result checks, reports |
| `synthetic.py` | Synthetic rate histories (steps, noise, ramps, gaps, odd sampling, many intervals, a year of 1-minute data), written as app datasets |
| `edge_cases.py` | Named edge cases and random inputs, compared strictly between the two implementations |
| `report_html.py` | Self-contained HTML report (plotly embedded, opens offline) |

## Running it

Needs numpy and pandas. pta-learn's other dependencies (scipy, kneebow) are needed for the full `ti_workflow`
check, and plotly for the charts; without them those parts are skipped and the report says so. Run from the
repository root:

```bash
# default run: repository data, 8 synthetic datasets, stress scenarios, 66 edge cases, 3000 random inputs
python weighted_rate_validation/run_validation.py

# quick check (about a minute)
python weighted_rate_validation/run_validation.py --quick

# your datasets: a dataset folder, its _aw folder, or a parent folder searched recursively for _aw/state.json
python weighted_rate_validation/run_validation.py path/to/datasets --out my_results

# only your data, no built-in inputs
python weighted_rate_validation/run_validation.py path/to/datasets --models none --no-repo-data

# heavier stress: denser rates and shorter intervals
python weighted_rate_validation/run_validation.py path/to/datasets --densify 1min,10s,1s --split 1h,10min
```

Open `<out>/weighted_rate_validation_report.html` in a browser; the default `<out>` is `weighted_rate_validation/results/<timestamp>/`.
The exit code is 0 when every check passes and 1 otherwise.

### Dataset layout

The same layout as the Bourdet and detect_features suites (what the app saves):

```
<dataset>/
  _aw/
    state.json                      breakpoints, weighted rates, rate series (store.ti_store)
    <well>_BHP.pkl                  pressure series (DatetimeIndex), used by the full ti_workflow check
    <well>_RATE.pkl                 rate series (DatetimeIndex)
```

From `state.json` the script reads `store.ti_store`:

- `all_breakpoints`: the breakpoints (`Time`, `Timestamp`, `label`) the weighted rates were computed on;
- `w_rate`: the weighted rates the app stored, compared with public pta-learn's result for information;
- `df_q`: the rate series the app used, if the `RATE.pkl` differs from it (`--rate-source auto|pkl|state`);
- `description`: `well`, `pressure label`, `rate label` give the pickle names. If those files are missing,
  the script looks for a single `*_BHP.pkl` / `*_RATE.pkl`.

Tables may be stored as a dict of columns, a list of records or pandas' `split` layout; timestamps as ISO
text or epoch numbers. Pickles are loaded with a restricted unpickler that accepts only numpy and pandas
objects.

### Which implementations are compared

- **Reference:** public pta-learn, by default the latest release on PyPI. The script uses the installed
  `pta-learn` when it is that version and is not this repository. Otherwise it downloads the wheel once into
  `~/.cache/pta-learn-weighted-rate-validation`. Use `--reference-version 1.1.0` to pin a version, or
  `--reference-src DIR` to point at a `pta_learn` folder.
- **Candidate:** `pta_learn/` from this repository (`--candidate-src` to change it).

Both `ti_workflow` modules are imported side by side in one process under their own names
(`_pta_learn_reference`, `_pta_learn_candidate`). If scipy or kneebow is missing, `ti_workflow.py` is loaded on
its own with numpy and pandas, which is all the weighted rate needs.

## What it checks

1. **Datasets.** For every dataset, `calculate_weighted_averaged_rate(rate, all_breakpoints)` runs with public
   pta-learn and with the repo three ways: with the app's automatic shut-in threshold, with no threshold (the
   raw averages), and with the breakpoints as object columns (the way `ti_workflow` can build them). The
   output tables must be identical: values bit for bit, NaN positions, dtypes, index, columns and the type of
   every timestamp cell. Both run on private copies, and the inputs must come back unchanged.
2. **Stress scenarios** of every dataset:
   - `densified-<step>` (`--densify`, default `1min,10s`): the rate with extra samples every step (jittered by
     `--jitter`, rate held from the previous sample with `--noise` relative noise), original samples kept;
   - `split-<step>` (`--split`, default `1h`): every interval cut into intervals of that length;
   - `densified-<step>+split-<step>`: both.

   A scenario whose samples × intervals exceeds `--max-work` (default 2e9) is skipped with a note, because the
   public version would take minutes on it.
3. **Built-in inputs** (skip with `--no-repo-data`, `--models none`):
   - the repository's `data/ti_p.csv` and `data/ti_r.csv`, with breakpoints from public `ti_workflow` (or at
     every rate change when `ti_workflow` cannot run);
   - synthetic rate histories (`--models`, `--synthetic-scale`):

     | Model | What it stresses |
     |---|---|
     | `step_rate` | steps and shut-ins sampled like `data/ti_r.csv` |
     | `noisy_steps` | many samples per interval |
     | `ramps` | rate changes inside intervals |
     | `gaps` | intervals with few or no samples |
     | `irregular` | duplicate and sub-second timestamps, odd spacing |
     | `many_intervals` | hundreds of intervals |
     | `near_threshold` | zeroing of small averages |
     | `long_record` | one year of 1-minute samples with 400 intervals (the audit's slow case) |

   They are written to `<out>/inputs/<name>/_aw` as app datasets.
4. **Full `ti_workflow`** (needs scipy and kneebow; `--no-pipeline` to skip): run with both implementations on
   the repository data, the synthetic datasets and every dataset with a BHP series (`--ti-interval`, default 5 as in the tests); all
   seven outputs must be identical.
5. **Edge cases**: empty and one-sample series, breakpoints on, between, before and after samples, empty and
   zero-length intervals, NaT, unsorted and duplicate timestamps, time units from seconds to nanoseconds, time
   zones, dates outside the nanosecond range, object, text and shut-in-tool breakpoints, missing or duplicate
   columns, NaN, inf, integer, float32 and nullable rates, threshold options, and `--fuzz` random inputs
   (default 3000). Each must give identical results or raise the same exception type in both implementations.
6. **Timing**: `calculate_weighted_averaged_rate` per call for public and repo on every dataset and scenario
   (`--repeats` on the original data, `--stress-repeats` on stress scenarios, alternating, medians). A public
   call slower than `--max-repeat-seconds` is timed once.

## Output

| Path | Contents |
|---|---|
| `weighted_rate_validation_report.html` | Verdict, KPIs, what changed, speed-up charts, totals and per-dataset timing, weighted rates (public vs repo) over the rate samples, result checks, edge cases, inputs |
| `weighted_rate_validation_summary.md` | The same results as text |
| `timing.csv`, `timing_totals.csv` | Per dataset and scenario, and per scenario: samples, intervals, public / repo time, speed-up, time saved |
| `equality.csv` | Every comparison (dataset, scenario, check) and its outcome |
| `edge_cases.csv` | Every named edge case and any random input that differed |
| `run_info.json` | Arguments, environment, implementations (version, source, sha256), datasets |
| `inputs/<name>/_aw` | Built-in datasets in the app layout |
