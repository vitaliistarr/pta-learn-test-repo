# hyperparam_search validation

This folder checks the faster parameter search in `PTAClassifier.bayesian_optimization` (opt-in:
`detect_features(fast_search=True)`, `predict_optimize(fast_search=True)`) against the public pta-learn
release (latest on PyPI): how much faster it is, and for every transient whether the detections stay the same
and, where they do not, by how much. It writes an interactive `hyperparam_search_validation_report.html`.

It has the same layout, command-line flags and input formats as `detect_features_validation/` and
`bourdet_validation/`.

| File | What it does |
|---|---|
| `run_validation.py` | Entry point: inputs, public / repo default / repo `fast_search` side by side, timing, result checks, reports |
| `synthetic.py` | Synthetic transients: slope profiles (derivative slopes from -1 to +1), eight well-test models, stress variants (same file as in `detect_features_validation/`) |
| `edge_cases.py` | Checks of the new search code against `skopt.gp_minimize` on named surfaces and random ones, and odd transients through `predict_optimize` and `detect_features` |
| `report_html.py` | Self-contained HTML report (plotly embedded, opens offline) |

## What changed

The public search is `skopt.gp_minimize`: 15 random (window, filter) points, then 5 Gaussian-process steps
(30 and 20 with `deep_search`). The objective takes a few milliseconds; each Gaussian-process step costs tens
of milliseconds, so the steps are most of the search time. About half of real transients get the same flat
0.1 penalty ("fragmented") at every random point, and then the Gaussian process has nothing to learn from.

With `fast_search=True` (`pta_learn/hyperparam_search.py`):

1. **Flat start:** the remaining calls go to cheap space-filling points (each the point farthest from those
   tried so far). If one finds a different value, the calls left go back to the Gaussian process with all
   points so far. If none does, the result is the first random point, as in `gp_minimize`.
2. **Not flat:** `gp_minimize`'s own steps, without the model fit it makes after its last evaluation for a
   point it never evaluates. The result is identical.

The default (`fast_search=False`) is unchanged and must give exactly the public result.

## Running it

Needs pta-learn's own dependencies (numpy, pandas, scipy, scikit-learn, scikit-optimize, numba, matplotlib,
plotly). Run from the repository root:

```bash
# default run: repository data, 16 slope groups, 8 well-test models (stable and changing), 6 stress scenarios,
# 6 deep_search groups, edge cases and 200 random surfaces
python hyperparam_search_validation/run_validation.py

# quick check (a few minutes)
python hyperparam_search_validation/run_validation.py --quick

# your own transients: CSV folders (Time, Pressure, Derivative), folders of such folders,
# or app datasets with loglog_transients/*.pkl
python hyperparam_search_validation/run_validation.py path/to/groups path/to/dataset --out my_results

# stress: three seeds of synthetic groups (each a full set), two timed runs per group
python hyperparam_search_validation/run_validation.py --seeds 0,1,2 --repeats 2

# fewer detection plots in the report
python hyperparam_search_validation/run_validation.py --plot-datasets 4
```

Open `<out>/hyperparam_search_validation_report.html` in a browser; the default `<out>` is `hyperparam_search_validation/results/<timestamp>/`.
The exit code is 0 when every check passes and 1 otherwise. On a machine with several cores, set
`OMP_NUM_THREADS=1` if you run other heavy work at the same time; the Gaussian-process steps are sensitive to
thread contention and timings get noisy.

### Input formats

- **CSV group:** a folder of CSV files, one transient each, with columns `Time`, `Pressure`, `Derivative`
  (the format of `data/*_loglog_transient*.csv`). A folder of such folders is read as several groups.
- **App dataset:** a folder with `loglog_transients/_info.csv` and one `*.pkl` per transient (as written by the
  app next to `_aw/state.json`, `<well>_BHP.pkl`, `<well>_RATE.pkl`); each dataset is one group.

### Which implementations are compared

- **Reference:** public pta-learn, by default the latest release on PyPI. The script uses the installed
  `pta-learn` when it is that version and is not this repository. Otherwise it downloads the wheel once into
  `~/.cache/pta-learn-hyperparam-search-validation`. Use `--reference-version 1.1.0` to pin a version, or
  `--reference-src DIR` to point at a `pta_learn` folder.
- **Candidate:** `pta_learn/` from this repository (`--candidate-src` to change it), run twice: default and
  `fast_search=True`.

## What it checks

1. **Repo default = public (PASS/FAIL).** For every group, each output frame, distance frame, optimized
   parameter set and, for groups of up to 8 transients (`--stable-pattern-max`), the `get_stable_pattern()`
   result must be identical, with no tolerance.
2. **fast_search against public (measured).** Per transient, one of: identical; same labels, other values;
   same regimes with boundaries within 0.1 log cycle; same regimes with boundaries moved further; different
   regimes; error only with fast_search (fails the run); error in both; error only in public. For differing
   transients it reports the share of points with another regime label, the largest boundary shift (log time),
   the change in filter value and window length, and the objective each search reached. Also whether the
   stable pattern is the same. Inputs:
   - `data/Stable_Pattern_loglog_transient*.csv` and `data/Changing_Pattern_loglog_transient*.csv`;
   - folders given on the command line;
   - **slope profiles** (`--synthetic-groups`, `--per-group`) and **well-test models** (`--models`) for each
     seed in `--seeds`;
   - **stress variants** (`--stress`, `--stress-sources`): noisy, dense, wide, late_window, mixed_lengths, many;
   - **deep_search** re-runs of the first groups (`--deep-groups`).
3. **Edge cases** (`--no-edge-cases` to skip): the random points reproduce `gp_minimize`'s exactly for many
   bounds and sizes; the search equals `gp_minimize` exactly when the start is not flat; flat, NaN, raising
   and degenerate surfaces; odd transients (2 or 10 points, cut short, flat, zero or negative derivative,
   duplicate times, noise, 5000 points) through `predict_optimize` and `detect_features`; `--fuzz` random
   surfaces (default 200), counting where one search found a lower value the other missed.
4. **Timing.** `detect_features` time per group for public, repo default and repo `fast_search`
   (`--repeats` alternating runs, medians; a group stops repeating once public has used `--max-repeat-seconds`, default 10), and the parameter search alone (`predict_optimize`) per transient.

## Output

| Path | Contents |
|---|---|
| `hyperparam_search_validation_report.html` | Verdict, what changed, KPIs, speed charts, how often fast_search keeps the result (by input set and per transient), detected regimes public vs fast_search for differing transients, result checks (repo default vs public), edge cases, inputs |
| `hyperparam_search_validation_summary.md` | The same results as text |
| `timing.csv`, `timing_totals.csv` | Per group and per scenario: transients, public / repo / fast_search time, search time, speed-ups |
| `transients.csv` | Per transient: search path (gp, flat, explored), result category, labels differ %, boundary shift, filter and window change, objectives, regimes |
| `equality.csv` | Every repo-default vs public comparison and its outcome |
| `edge_cases.csv` | Every named edge case and any random surface that failed |
| `run_info.json` | Arguments, environment, implementations (version, source, sha256), totals |
| `inputs/<group>/` | Generated transients as CSV with a manifest |
