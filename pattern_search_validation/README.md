# Pattern search validation

This folder checks the faster pattern search in `PatternRecognition.get_interval` / `get_stable_pattern` in this
repository against the public pta-learn release (latest on PyPI): same stable patterns, how much faster, on the
repository's reference data, synthetic transients with many derivative slopes, well-test models, stress variants,
detection-level groups that force the full search, and edge cases. It writes an interactive `pattern_search_validation_report.html`.

| File | What it does |
|---|---|
| `run_validation.py` | Entry point: inputs, `detect_features` once per group, both searches side by side, timing, result checks, reports |
| `synthetic.py` | Synthetic transients: slope profiles, eight well-test models (Laplace space + Stehfest), stress variants, and detection-level groups (regime labels built directly) |
| `edge_cases.py` | Named edge cases and random inputs on `get_interval` / `get_stable_pattern`, compared strictly between the two implementations |
| `report_html.py` | Self-contained HTML report (plotly embedded, opens offline) |

## Running it

Needs pta-learn's own dependencies (numpy, pandas, scipy, scikit-learn, scikit-optimize, numba, matplotlib,
plotly). Run from the repository root:

```bash
# default run: repository data, 16 slope groups, 8 well-test models (stable and changing), 4 stress scenarios,
# detection-level groups of 4 to 14 transients, edge cases and 400 random inputs (about 15 minutes on 4 CPUs,
# most of it public pta-learn's search and the one-off detect_features, which is cached for the next run)
python pattern_search_validation/run_validation.py

# quick check (a few minutes)
python pattern_search_validation/run_validation.py --quick

# add your own data: CSV folders (Time, Pressure, Derivative), folders of such folders, app datasets
# (<dataset>/_aw with loglog_transients/*.pkl or loglogs stored in state.json),
# or CSV folders that already hold detect_features output (Time and Regime columns)
python pattern_search_validation/run_validation.py path/to/groups path/to/dataset --out my_results

# only your data, no synthetic groups
python pattern_search_validation/run_validation.py path/to/data --synthetic-groups 0 --models none \
    --stress none --labels none --repo-only-sizes none
```

Open `<out>/pattern_search_validation_report.html` in a browser; the default `<out>` is `pattern_search_validation/results/<timestamp>/`.
The exit code is 0 when every check passes and 1 otherwise.

### Which implementations are compared

- **Reference:** public pta-learn, by default the latest release on PyPI. The script uses the installed
  `pta-learn` when it is that version and is not this repository. Otherwise it downloads the wheel once into
  `~/.cache/pta-learn-pattern-search-validation`. Use `--reference-version 1.1.0` to pin a version, or
  `--reference-src DIR` to point at a `pta_learn` folder.
- **Candidate:** `pta_learn/` from this repository (`--candidate-src` to change it).

Both are imported side by side in one process under their own names (`_pta_learn_reference`,
`_pta_learn_candidate`).

### How inputs reach the search

The pattern search works on `detect_features` output (regime labels per point), not on raw transients.
`detect_features` is not changed here, so it runs once per group with public pta-learn, in parallel worker
processes (`--workers`), and the result is cached on disk (`--no-cache` to recompute). Both searches then get
the same labels. Groups larger than `--max-transients` (default 14) use their first 14 transients, because
public pta-learn's search time doubles with each transient (about 30 s at 14, minutes beyond).

For an app dataset the loglog transients come from `_aw/loglog_transients/*.pkl` (in `_info.csv` order), else
from the loglogs stored in `state.json`. A dataset with neither stops with a message: compute the loglogs in
the app first, or run `bourdet_validation` on it, which writes app-loadable copies with `loglog_transients/`.
Pickles are read with a loader that only accepts numpy and pandas objects.

## What it checks

1. **Groups of transients.** For every group, `get_stable_pattern()` (minimum length 0.3) and `get_interval()` at
   the other minimum lengths (`--min-lengths`, default 0.1 and 1.0) run with public pta-learn and with the repo.
   `pattern_recognized`, `stable_pattern_intervals` (values, dtypes, index, columns), `confidence` and the printed
   search log (without its timing line) must be identical, with no tolerance. Inputs:
   - `data/Stable_Pattern_loglog_transient*.csv` and `data/Changing_Pattern_loglog_transient*.csv`;
   - folders given on the command line;
   - **slope profiles** (`--synthetic-groups`, `--per-group`) and **well-test models** (`--models`), the same
     generators as the detect_features suite;
   - **stress variants** (`--stress`): `noisy`, `wide` (11 log cycles), `mixed_lengths` (long and cut transients,
     so the common time range moves), `many` (12 transients); also available: `dense`, `late_window`;
   - **detection-level groups** (`--labels`): regime labels built directly, so the search sees exactly the case
     wanted. `no_pattern` (no run reaches the minimum length, so every subset is searched; sizes
     `--label-sizes`, default 4 to 14), `found_after_drop` (a radial run shared once 1 to 3 transients are left
     out), `ties` (identical transients, so several subsets tie and the first must win).

   Generated groups are written to `<out>/inputs/<group>/transient_NN.csv` with a `manifest.csv` and can be run
   again as inputs.
2. **Edge cases**, which call `get_interval` / `get_stable_pattern` directly on hand-made labels: 0 to 10
   transients, drop limits from -1 to above N, minimum lengths 0, negative, NaN, inf and exactly at or one float
   step either side of a run length, empty, one- and two-point transients, missing columns, NaN, zero, negative,
   unsorted, reversed and duplicate times, non-overlapping, touching and 1e-9-wide ranges, times from 1e-300 to 1e300, int,
   float32, bool and nullable dtypes, fractional and unknown regime labels, ties, a second call on the same
   object, and 2 or 4 regime columns. Plus `--fuzz` random inputs (default 400). Each must give identical results
   or raise the same exception type in both implementations.
3. **Timing.** `get_interval` called as `get_stable_pattern` calls it (minimum length 0.3, up to N − 2
   transients left out), per group, `--repeats` alternating runs, medians; a group stops repeating once public
   pta-learn has used `--max-repeat-seconds`. Larger groups (`--repo-only-sizes`, default 16, 18, 20) are
   timed on the repo only.
4. **Opt-in greedy search.** The repo's `search='greedy'` runs on every group and the report counts how often it
   finds the same result as public pta-learn. It is not the default and not part of the verdict.

## Output

| Path | Contents |
|---|---|
| `pattern_search_validation_report.html` | Verdict, KPIs, what changed, search time and speed-up charts, totals, sortable per-group table, stable patterns (public vs repo) for a selection of groups, result checks, edge cases, inputs |
| `pattern_search_validation_summary.md` | The same results as text |
| `timing.csv`, `timing_totals.csv` | Per group and per scenario: transients, public / repo / greedy search time, speed-up, time saved, `get_stable_pattern` time |
| `equality.csv` | Every comparison (group, `get_stable_pattern` or `get_interval` at a minimum length) and its outcome |
| `patterns.csv` | Per group: whether public found a pattern, how many transients it left out, the intervals and confidence, whether the repo and the greedy search match |
| `repo_only_scaling.csv` | Repo-only times for the larger groups |
| `edge_cases.csv` | Every named edge case and any random input that differed |
| `run_info.json` | Arguments, environment, implementations (version, source, sha256), groups, totals |
| `inputs/<group>/` | Generated groups as CSV with a manifest |
