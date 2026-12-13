# detect_features validation

This folder checks the faster `PatternRecognition.detect_features` in this repository against the public
pta-learn release (latest on PyPI): same detections, how much faster, on the repository's reference data,
synthetic transients with many derivative slopes, well-test models, stress variants and edge cases. It writes
an interactive `detect_features_validation_report.html`.

| File | What it does |
|---|---|
| `run_validation.py` | Entry point: inputs, both implementations side by side, timing (sequential, `n_jobs`, fresh process), result checks, reports |
| `synthetic.py` | Synthetic transients: slope profiles (derivative slopes from -1 to +1), eight well-test models (Laplace space + Stehfest), stress variants |
| `edge_cases.py` | Named edge cases and random inputs on the changed `PTAClassifier` methods, compared strictly between the two implementations; Theil-Sen kernel accuracy against scikit-learn |
| `report_html.py` | Self-contained HTML report (plotly embedded, opens offline) |

## Running it

Needs pta-learn's own dependencies (numpy, pandas, scipy, scikit-learn, scikit-optimize, numba, matplotlib,
plotly). Run from the repository root:

```bash
# default run: repository data, 16 slope groups, 8 well-test models (stable and changing), 6 stress scenarios,
# edge cases and 400 random inputs (about 8 minutes on 4 CPUs)
python detect_features_validation/run_validation.py

# quick check (a few minutes)
python detect_features_validation/run_validation.py --quick

# add your own transients: CSV folders (Time, Pressure, Derivative), folders of such folders,
# or app datasets with _aw/loglog_transients/*.pkl
python detect_features_validation/run_validation.py path/to/groups path/to/dataset --out my_results

# more load: bigger groups, three timed repeats
python detect_features_validation/run_validation.py --synthetic-groups 40 --per-group 6 --repeats 3
```

Open `<out>/detect_features_validation_report.html` in a browser; the default `<out>` is `detect_features_validation/results/<timestamp>/`.
The exit code is 0 when every check passes and 1 otherwise.

### Which implementations are compared

- **Reference:** public pta-learn, by default the latest release on PyPI. The script uses the installed
  `pta-learn` when it is that version and is not this repository. Otherwise it downloads the wheel once into
  `~/.cache/pta-learn-detect-features-validation`. Use `--reference-version 1.1.0` to pin a version, or
  `--reference-src DIR` to point at a `pta_learn` folder.
- **Candidate:** `pta_learn/` from this repository (`--candidate-src` to change it).

Both are imported side by side in one process under their own names (`_pta_learn_reference`,
`_pta_learn_candidate`); the same names are importable by joblib's worker processes, so the repo's
`n_jobs` path runs for real. numba's on-disk cache for both goes to
`~/.cache/pta-learn-detect-features-validation/numba`, so it does not mix with the cache of a normal
`import pta_learn`.

## What it checks

1. **Groups of transients.** For every group, `detect_features()` runs with public pta-learn and with the repo,
   sequentially and with `n_jobs=-1` (`--n-jobs`). Each output frame and distance frame (values, dtypes, index,
   columns) and each optimized parameter set must be identical, with no tolerance. For groups of up to 8
   transients (`--stable-pattern-max`), `get_stable_pattern()` is compared too: recognized flag, intervals and
   confidence. Inputs:
   - `data/Stable_Pattern_loglog_transient*.csv` and `data/Changing_Pattern_loglog_transient*.csv`;
   - folders given on the command line;
   - **slope profiles** (`--synthetic-groups`, `--per-group`): wellbore-storage unit slope, a hump, radial flow,
     then a middle regime with slope 0, ±0.1, ±0.176, ±0.25, ±0.364 or ±0.5 and a late regime from -1 to +1.
     Even groups keep the middle slope (stable pattern), odd groups change it (changing pattern);
   - **well-test models** (`--models`), each as a stable and a changing group:

     | Model | Expected derivative | Moves in the changing group |
     |---|---|---|
     | `radial` | unit slope, hump, flat | wellbore storage |
     | `fracture` | half slope, then flat | fracture length |
     | `dual_porosity` | flat, dip, flat | interporosity flow |
     | `sealing_fault` | flat, then doubles | fault distance |
     | `channel` | flat, then half slope | channel width |
     | `closed_boundary` | flat, then unit slope | reservoir radius |
     | `constant_pressure` | flat, then falls | boundary distance |
     | `composite_falloff` | unit slope, hump, flat, falls | wellbore storage |

   - **stress variants** (`--stress`) of the first groups (`--stress-sources`): `noisy` (8% noise on the
     derivative), `dense` (3000 raw points per transient), `wide` (11 log cycles, more windows), `late_window`
     (cut at 1–10 h, so the smaller smoothing window is used), `mixed_lengths` (long and cut transients
     alternating, so the smoothing window changes inside the group and the parallel path has to re-run
     transients), `many` (12 transients in a group).

   Generated groups are written to `<out>/inputs/<group>/transient_NN.csv` with a `manifest.csv`.
2. **Edge cases**, which call the changed methods directly:
   - `detect_boundary` on series of 0 to 500 points, windows of 0 to 600, exact lines (Theil-Sen ties), window
     means exactly at the threshold, duplicate and unsorted times, NaN, inf, 1e150 values, float32;
   - `regime_detection` with short and long windows, steps that do not divide the window, filters that leave
     0–2 points, a boundary tail, smoothing, NaN, inf, float32;
   - `fit_predict` on odd raw data (2 points, negative, zero or NaN derivative, duplicates, int and float32
     arrays, 5000 points), `predict_optimize`, and `detect_features` with `n_jobs` where the smoothing window
     drops on the first, a middle or the last transient;
   - `--fuzz` random inputs (default 400) across these methods.

   Each must give identical results or raise the same exception type in both implementations.
3. **Theil-Sen accuracy** (`--theil-sen-checks`): the compiled estimator against scikit-learn's
   `TheilSenRegressor` on random series; reports the largest slope difference and whether any boundary decision
   moved. Informational: the strict check is the end-to-end comparison above.
4. **Timing.** `detect_features` time per group for public, repo (`n_jobs=1`) and repo (`n_jobs`), after a
   warm-up call in the same process (`--repeats` alternating runs, medians). A fresh-process measurement
   (`--cold-runs`) imports pta-learn in a new interpreter and calls `detect_features` twice on the three
   Stable_Pattern transients, which shows numba compile or cache-load time.

## Output

| Path | Contents |
|---|---|
| `detect_features_validation_report.html` | Verdict, what changed, KPIs, speed-up charts, fresh-process timing, sortable per-group table, detected regimes (public vs repo) for a selection of groups, result checks, detections per transient, edge cases, inputs |
| `detect_features_validation_summary.md` | The same results as text |
| `timing.csv`, `timing_totals.csv` | Per group and per scenario: transients, points, public / repo / repo n_jobs time, speed-ups, time saved |
| `cold_start.csv` | Fresh-process import, first and second call times |
| `equality.csv` | Every comparison (group, sequential or n_jobs, output / distance / params / stable pattern) and its outcome |
| `detections.csv` | Per transient: optimized window length and filter value, the regimes public pta-learn detected with their log-time ranges, and whether the repo's output is identical |
| `edge_cases.csv` | Every named edge case and any random input that differed |
| `run_info.json` | Arguments, environment, implementations (version, source, sha256), groups, totals |
| `inputs/<group>/` | Generated transients as CSV with a manifest |
