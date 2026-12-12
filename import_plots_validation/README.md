# import and plotting validation

This folder checks two changes in this repository against the public pta-learn release (latest on PyPI):
`import pta_learn` no longer loads scikit-learn, scikit-optimize, matplotlib, plotly, kneebow and parts of
SciPy until they are used, and pta-learn's plotting calls no longer leave every figure open in pyplot in
scripts and batch runs. It measures how much faster the import is and how much memory a batch run keeps, and
confirms that every result and figure is identical, on the repository's data, your own data, synthetic
inputs, edge cases and random inputs. It writes an interactive `import_plots_validation_report.html`.

| File | What it does |
|---|---|
| `run_validation.py` | Entry point: inputs, both implementations side by side, fresh-process import and first-call timing, batch memory run, result checks, reports |
| `synthetic.py` | Synthetic transients (slope profiles, eight well-test models, stress variants, as in the other suites) and pressure/rate histories with injection and shut-in periods |
| `edge_cases.py` | Public names, odd plot inputs, pyplot state after mixed operations, other backends, fresh-process cases, random inputs; compared strictly between the two implementations |
| `report_html.py` | Self-contained HTML report (plotly embedded, opens offline) |
| `_interactive_backend.py` | A stand-in interactive matplotlib backend, used to check that notebooks and GUIs keep every figure |

## What changed

- **Deferred imports** (`pta_learn/_lazy.py`): the heavy libraries are bound to small placeholders that import
  the library on first use and then put the real object back into the module. Public names, signatures and
  results are unchanged. numba, numpy, pandas and SciPy's base package still load at import.
- **Figure release**: `PTAClassifier.plot` (which `PatternRecognition.detect_features` calls for every transient) and
  `PatternRecognition.get_stable_pattern` create a new figure each call. Under a non-interactive backend
  (Agg, pdf, svg, ps, ...: scripts and batch jobs) the repo now closes its previous figure in pyplot when it
  draws the next one. The returned figure objects stay usable (save, show in a notebook, pickle), and the
  newest one stays current, so `plt.savefig()` right after a call still saves it.
- **Unchanged**: notebooks (inline backend) and GUI backends keep every figure open, as before.
- **Intended difference**: in scripts, pyplot lists only the newest pta-learn figure, so `plt.get_fignums()` is
  shorter, new figure numbers are lower, and `plt.close()` on the newest figure no longer makes an older
  pta-learn figure current. The report shows this case on its own row.

## Running it

Needs pta-learn's own dependencies (numpy, pandas, scipy, scikit-learn, scikit-optimize, numba, matplotlib,
plotly, kneebow); `psutil` is optional (memory is read from `/proc` without it). Run from the repository root:

```bash
# default run: 30 fresh-process imports each, first-call timing, a batch of 400 plots and 8 full
# PatternRecognition runs, repository data, synthetic transients and 5 pressure/rate histories,
# edge cases and 200 random inputs (about 20 minutes)
python import_plots_validation/run_validation.py

# quick check (a few minutes)
python import_plots_validation/run_validation.py --quick

# add your own data: app datasets (the same format as the Bourdet and detect_features suites),
# CSV folders of transients, or folders of such folders
python import_plots_validation/run_validation.py path/to/dataset path/to/groups --out my_results

# more load: more import runs, a longer batch, three timed repeats of each workflow
python import_plots_validation/run_validation.py --import-runs 100 --batch-plots 2000 --batch-runs 20 --repeats 3
```

Open `<out>/import_plots_validation_report.html` in a browser; the default `<out>` is `import_plots_validation/results/<timestamp>/`.
The exit code is 0 when every check passes and 1 otherwise.

### Input format

- **App dataset**: a folder `<dataset>/_aw/` (or the `_aw` folder itself) with `state.json` (the well name and
  pressure/rate labels are read from `store.ti_store.description`), `<well>_BHP.pkl` and `<well>_RATE.pkl`
  (pandas Series with a DatetimeIndex) and optionally `loglog_transients/*.pkl` (Time, Pressure, Derivative
  frames, in `_info.csv` order). The BHP/RATE pair is a pressure/rate history; the loglog transients are a
  transient group. Pickles are loaded with a restricted unpickler that accepts numpy and pandas objects only.
- **CSV transients**: a folder of CSV files with columns `Time, Pressure, Derivative` (or `Delta_Time,
  Delta_Pressure, Pressure_derivative`) is one group; a folder of such folders is several groups.
- Folders that hold this script's own output (marked by `IMPORT_PLOTS_VALIDATION_OUTPUT`) are skipped.

### Which implementations are compared

- **Reference:** public pta-learn, by default the latest release on PyPI. The script uses the installed
  `pta-learn` when it is that version and is not this repository. Otherwise it downloads the wheel once into
  `~/.cache/pta-learn-import-plots-validation`. Use `--reference-version 1.1.0` to pin a version, or
  `--reference-src DIR` to point at a `pta_learn` folder.
- **Candidate:** `pta_learn/` from this repository (`--candidate-src` to change it).

For the result checks both are imported side by side in one process under their own names
(`_pta_learn_reference`, `_pta_learn_candidate`), each through its own real `__init__.py`. Timing, memory and
fresh-process checks start a new Python interpreter that imports each one as plain `pta_learn`.

## What it checks

1. **Import time.** `--import-runs` (default 30) new interpreters per implementation run only
   `import pta_learn`, alternating public and repo, after two untimed runs each so bytecode and caches are
   ready. Reports the median, 10th and 90th percentile, memory after import, and which heavy libraries the
   import loaded. The repo must load none of them.
2. **Time to first result.** `--cold-runs` (default 5) new interpreters per entry point import pta-learn and make one first
   call on the repository's data: `PTAClassifier` fit/predict/plot, `PatternRecognition.detect_features` +
   `get_stable_pattern` on three transients, and `ti_workflow` + `TPMR` + `compute_scores`. The deferred
   libraries load inside the first call instead, so this shows what a new session saves overall. `ti_workflow`
   still loads matplotlib and scikit-learn on its first call, because `TPMR` uses kneebow, which imports them.
3. **Batch memory.** One new interpreter per implementation with the Agg backend runs `--batch-plots`
   `PTAClassifier.plot` calls, then `--batch-runs` full PatternRecognition runs, with no `plt.close` by the
   caller. It samples process memory (RSS), figures held by pyplot and live `Figure` objects. The repo must
   hold at most one pta-learn figure.
4. **Results.** In one warm process, the same calls run with both implementations on every input; results must
   be identical, with no tolerance:
   - transient groups: `detect_features` output and distance frames, parameters, every figure (artists, data,
     colours, labels, and a hash of the rendered pixels), and for groups of up to 8 transients
     (`--stable-pattern-max`) `get_stable_pattern` (flag, intervals, confidence, figure) and the plotly
     correlation plot;
   - pressure/rate histories: `ti_workflow`, `TPMR` and `compute_scores` outputs, and the `ti_misc.plot_whole`
     and `plot_target` figures for histories up to 60,000 samples (`--plot-points-max`);
   - `LMIR` on `data/lmir_p.csv`;
   - printed text (pta-learn's own run-time line is masked).

   Inputs: the repository's `data/` files, paths on the command line, slope-profile and well-test-model groups
   (`--synthetic-groups`, `--per-group`, `--models`), stress variants (`--stress`), and synthetic histories
   (`--histories`): `regular` (30 days, 12 h injections), `short_shutins`, `long` (a year of hourly data),
   `rate_steps`, and `dense` (a year at one sample per minute, 525,600 samples). Workflow times are reported
   too; the numeric code did not change, so they should match within noise.
5. **Edge cases**, compared strictly (identical outcome, or the same exception in both):
   - every public name of every module, and what each deferred name resolves to;
   - `PTAClassifier.plot` with odd inputs (2 and 10 points, constant or negative derivative, NaN, duplicates, unsorted rows, values x1e±150,
     int and float32 arrays, 5000 points), figure sizes and flags, plot before predict;
   - PatternRecognition on 1 and 2 transients, the same transient twice, an empty group, odd figure sizes;
   - what a user reaches through pyplot after sequences of pta-learn plots, own figures, `plt.savefig`,
     `plt.title` and `plt.close` (saved images, current figure, own figures still open);
   - the pdf, svg and ps backends and an interactive backend (which must keep every figure);
   - released figures saved as PNG and SVG and pickled;
   - fresh processes: 8 threads using a deferred import at once, the backend switched after import, no
     `MPLBACKEND` set, pyplot imported first, `ti_workflow` without plotting libraries;
   - `--fuzz` random inputs (default 200): classifier plots on random transients with NaN, duplicates, unsorted
     rows, scaling and negative values, and random sequences of pyplot operations.

## Output

| Path | Contents |
|---|---|
| `import_plots_validation_report.html` | Verdict, KPIs, what changed, import-time chart, first-call chart, batch memory charts, result checks with figures side by side, workflow time, edge cases, inputs |
| `import_plots_validation_summary.md` | The same results as text |
| `import_time.csv`, `import_time_runs.csv` | Import time per implementation (summary and every run) and the libraries loaded |
| `first_use.csv` | Fresh-process import and first-call time per entry point |
| `batch_memory.csv` | Memory, pyplot figures and live figures sampled through the batch run |
| `timing.csv`, `timing_totals.csv` | Warm workflow time per input and per scenario |
| `equality.csv` | Every result check and its outcome |
| `edge_cases.csv` | Every named edge case and any random input that differed |
| `run_info.json` | Arguments, environment, implementations (version, source, sha256), inputs, results |
| `inputs/` | Generated inputs, reusable as inputs: CSV transient groups and `_aw/WELL_BHP.pkl` + `WELL_RATE.pkl` histories |
