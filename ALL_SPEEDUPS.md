# All six speed-ups on one branch

Branch `speedup-combined`: public pta-learn 1.1.0 (test-repo `main` ea2bd2b) with the six speed-up branches
merged in. Each speed-up keeps the default results identical to public 1.1.0; the one opt-in change
(`fast_search=True`) is off by default.

| speed-up | branch merged | change notes | validation suite |
|---|---|---|---|
| detect_features (compiled kernels, `n_jobs`) | `speedup-detect-features` 3f54ec0 | DETECT_FEATURES_CHANGES.md | `detect_features_validation/` |
| hyper-parameter search (`fast_search`) | `speedup-hyperparam-search` 4eb010d | hyperparam_search_validation/README.md | `hyperparam_search_validation/` |
| pattern search across transients | `speedup-pattern-search` 4aeeb30 | PATTERN_SEARCH_CHANGES.md | `pattern_search_validation/` |
| weighted average rate | `speedup-weighted-rate` 80d77ac | WEIGHTED_RATE_CHANGES.md | `weighted_rate_validation/` |
| transient quality scores | `speedup-quality-scores` 4928b55 | QUALITY_SCORES_CHANGES.md | `quality_scores_validation/` |
| import time and plotting | `speedup-import-plots` d250a7a | IMPORT_PLOTS_CHANGES.md | `import_plots_validation/` |

## Run every suite on your data

```
python run_all_validations.py path/to/datasets --out my_results
```

It runs the six suites one after another on the same folder (each also adds its own synthetic and edge
cases), then writes `my_results/all_validations_report.html` (one page with each suite's verdict, speed and a
link to its full report), `all_validations_summary.md` and `all_validations.json`. Each suite's own report is
in `my_results/<suite>/`. Exit code 0 when all six pass, 1 when one fails, 2 when one could not run.

- `--data-only`: no synthetic or stress groups, so the speed figures come from your data (the repository's two
  small reference groups and the built-in edge cases still run).
- `--quick`: each suite's smaller run.
- `--suites detect_features,pattern_search`: only some suites.
- `--detect_features-args "--n-jobs 2"`: extra options for one suite (see `python <suite>_validation/run_validation.py --help`).

What each suite reads from the folder: app datasets `<dataset>/_aw/` with `loglog_transients/*.pkl`
(detect_features, hyper-parameter search, pattern search, import and plotting), with `state.json` and the
`<well>_BHP.pkl` / `<well>_RATE.pkl` series (weighted rate, quality scores, import and plotting); the first four
also take CSV folders of transients (Time, Pressure, Derivative). A suite that finds none of its inputs
stops with a message and shows as "DID NOT RUN".

## Merge notes

Git conflicts, all in `pta_learn/pattern_recognition.py` and `pta_learn/feature_extraction.py`:

1. pattern search + detect_features: the parallel worker helper (`_optimize_transient`) and the subset search
   (`_SubsetSearch`) were added at the same place; both are kept.
2. import and plotting + detect_features: the imports are the lazy ones from import and plotting, plus the
   compiled kernels from `utils`; `joblib` (used by `n_jobs`) is lazy too.
3. hyper-parameter search + detect_features: `detect_features` takes both `fast_search` and `n_jobs`;
   `fast_search` is passed to the parallel workers as well, and `hyperparam_search` (which imports
   scikit-optimize) loads on first use.

Found by the tests, not by git:

4. quality scores imported `scipy.stats` internals when the module loaded, so `import pta_learn` loaded
   `scipy.stats` again. They now load on first use (`_load_scipy_core`), same results.
5. import and plotting's public-API check compared the whole API with public 1.1.0, so the other speed-ups'
   new options (`n_jobs`, `fast_search`, `search`) and helpers counted as differences. It now accepts additions
   that leave every public call working as before, and still fails on anything removed or changed.
6. detect_features' suite now names its outputs like the others (`detect_features_validation_report.html`).

## Last full run (13 Dec 2026, commit 3f76c9e)

`python run_all_validations.py <stand-in data>`: 4 CPUs, Python 3.13, numpy 2.1.3, pandas 2.2.3, scipy 1.15.0,
against public pta-learn 1.1.0 from PyPI. No real field data was available; the data folder held three
generated app datasets. All six suites PASS (76 min).

| suite | results vs public | speed |
|---|---|---|
| detect_features | 428/428 identical | 189 s → 100 s (×1.9), 50 s with `n_jobs=-1` (×3.7) |
| hyper-parameter search | 238/238 default identical; `fast_search` keeps 220 of 231 transients | 237 s → 94 s with `fast_search` (×2.5) |
| pattern search | 186/186 identical | 55.5 s → 1.2 s (×46); 14 transients without a shared pattern ×440 |
| weighted average rate | 258/258 identical | ×27 to ×63 by scenario; full `ti_workflow` ×1.1 |
| quality scores | 108/108 identical | 193 s → 37 s (×5.3) |
| import and plotting | 327/327 identical, 1 intended difference | import 1.36 s → 0.43 s (×3.1); pyplot keeps 1 figure instead of 400 |
