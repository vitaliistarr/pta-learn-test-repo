# Faster `import pta_learn` and no figure build-up in scripts

Branch `speedup-import-plots`: public pta-learn 1.1.0 plus deferred imports and figure release. The changes
are in `pta_learn/_lazy.py` (new) and the imports of `feature_extraction.py`, `pattern_recognition.py`,
`tpmr.py`, `lmir.py`, `transient_quality_scores.py` and `ti_misc.py`. Tools to validate it against public
pta-learn are in `import_plots_validation/`.

## Improvements vs public pta-learn 1.1.0 (short note)

- **Import is about 3× faster.** `import pta_learn` in a fresh Python process takes 0.36 s instead of 1.15 s
  (median of 30 runs), and the process uses 124 MB instead of 240 MB right after the import.
- **Batch runs no longer pile up figures.** In a script (Agg backend), 400 `PTAClassifier.plot` calls left 400
  figures open in pyplot and grew memory by 208 MB; now pyplot holds 1 and memory grows by 4 MB. Each plot also
  takes 25 ms instead of 51 ms, because pyplot slows down as open figures accumulate.
- **Same results.** Every public name, result and figure is identical to public 1.1.0 (285 result checks,
  75 edge cases, 200 random inputs), with one intended difference in what pyplot lists (below).
- **Limits.** A first call that needs the deferred libraries still loads them, so a new session that
  immediately runs `detect_features` saves only about 0.5 s overall (5.5 s → 5.0 s) and `PTAClassifier.plot`
  about nothing. `ti_workflow` still loads matplotlib and scikit-learn on its first call, because `TPMR` uses
  kneebow, which imports them. Warm workflow times are unchanged (87.8 s → 87.1 s over all inputs).

## What changed

- **Deferred imports.** scikit-learn, scikit-optimize, matplotlib, plotly, kneebow and `scipy.signal`,
  `scipy.stats`, `scipy.interpolate` are bound to small placeholders (`_lazy.LazyImport`). The first call or
  attribute access imports the library and puts the real object back into the module, so later code sees the
  real class or function. numba, numpy, pandas and SciPy's base package still load at import (numba decorates
  functions at import time).
- **Figure release.** `PTAClassifier.plot` (also called by `PatternRecognition.detect_features` for every
  transient) and `PatternRecognition.get_stable_pattern` create a new figure each call. Under matplotlib's
  built-in non-interactive backends (Agg, pdf, svg, ps, ...) pta-learn now closes its own previous figure in
  pyplot when it draws the next one. The returned figure objects are unchanged and stay usable (save, pickle,
  display), and the newest one stays current, so `plt.savefig()` right after a call still saves it. Notebook
  (inline) and GUI backends keep every figure, as before.

## Intended difference

In scripts, pyplot lists only the newest pta-learn figure, so `plt.get_fignums()` is shorter, new figure
numbers are lower, and `plt.close()` on the newest pta-learn figure no longer makes an older pta-learn figure
current. Code that keeps the figure returned by pta-learn, or calls `plt.savefig()` right after the call, is
not affected.

## Tests

- `tests/test_import_plots.py`: the import loads none of the deferred libraries; public names are present;
  placeholders resolve to the real objects and forward calls; deferred names are only called or dereferenced
  (an AST check, so a future `isinstance(x, LinearRegression)` would be caught); figure release under Agg keeps
  one figure and leaves released figures intact; an interactive backend keeps every figure.
- `import_plots_validation/`: side-by-side comparison with public pta-learn; see its README.
