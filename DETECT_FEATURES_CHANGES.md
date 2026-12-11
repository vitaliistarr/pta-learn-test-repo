# Faster `PatternRecognition.detect_features`

Branch `speedup-detect-features`: public pta-learn 1.1.0 plus a faster `detect_features`. The changes are in
`pta_learn/feature_extraction.py`, `pta_learn/pattern_recognition.py` and `pta_learn/utils.py`. Tools to
validate it against public pta-learn are in `detect_features_validation/`.

## Improvements vs public pta-learn 1.1.0 (short note)

- **Faster, same results.** `detect_features` runs about 1.9× faster with the default `n_jobs=1`: 133.0 s → 70.9 s
  over 208 transients in 51 groups (repository data, synthetic slopes, well-test models and stress variants).
  Every output frame, distance frame, optimized parameter set and stable-pattern result is identical to public
  1.1.0, with no tolerance.
- **Optional parallel run.** `detect_features(n_jobs=-1)` optimizes transients in separate processes: 33.4 s for
  the same 208 transients on 4 CPUs (about 4× faster than public). Results are identical to the sequential run.
- **New sessions start faster.** The first `detect_features` call in a fresh Python process takes 0.9 s instead
  of 3.1 s on the three Stable_Pattern reference transients, because the compiled code is cached on disk.
- **Nothing degraded.** Unusual inputs (float32 arrays, NaN or inf, values above 1e6, odd window sizes) run the
  original code, so they give the same values and raise the same errors as before.

The remaining time is mostly the Bayesian search (scikit-optimize), which is unchanged.

## What changed

- **Boundary detection** (`PTAClassifier.detect_boundary`, about half of the old run time). It fitted one
  scikit-learn `TheilSenRegressor` per rolling window. `PTAClassifier.rolling_theil_sen_slopes` now computes the
  same estimator for every window in one compiled call (`utils.theil_sen_rolling_slopes`): all pairwise slopes,
  then the same modified Weiszfeld spatial median as scikit-learn (300 iterations, tol 1e-3).
  - Slopes can differ from scikit-learn's by less than the iteration tolerance; in practice the largest
    difference measured is 2.4e-7.
  - Only the boundary decision (window mean > `slope_threshold`) uses the slopes. Windows whose mean lies within
    2e-3 of the threshold are recomputed with scikit-learn, so every decision is the one scikit-learn gives,
    including exact ties.
  - Input that is not float64, has NaN or inf, has values above 1e6, or has a window that is not a positive
    integer smaller than the series runs the original scikit-learn loop.
- **Distances** (`distance_calculation_logic`). One compiled call (`utils.distance_calculation_kernel`) computes
  every window's distance to the five reference slopes. It reproduces NumPy's pairwise summation, so the
  distances are bit-identical. Non-float64 input uses the original NumPy code (`distance_calculation_python`).
- **Regime votes** (`regime_detection`). The per-window accumulation loop runs as one compiled call
  (`utils.accumulate_windows_kernel`). Non-float64 time uses the original loop with `_process_window`.
- **Compile cost.** The old `_process_window` helper was compiled again in every new session. The new kernels
  use numba's on-disk cache.
- **`detect_features(n_jobs=1)`.** The default runs the original loop unchanged.
  - With `n_jobs` ≠ 1, each transient is optimized in a worker with a fresh `PTAClassifier` (joblib).
  - The only value the sequential loop carries from one transient to the next is the smoothing window `dsw`,
    which `data_smoothing` lowers to 5 on short filtered series. The parallel path checks it along the chain and
    re-runs the transients that started with the wrong `dsw`. At most one extra round is needed, because `dsw`
    never goes back up.
  - Plots and outputs are assembled in the main process in the original order.
- **Unchanged.** The signatures (apart from the new `n_jobs` argument), outputs, plots, the Bayesian search,
  filtering, regime combination, `get_interval` and `get_stable_pattern`.

## Tests: `tests/test_detect_features_speedup.py`

- The Theil-Sen kernel matches scikit-learn on the reference data (atol 1e-9).
- Boundary decisions match scikit-learn's at the threshold (exact lines, means equal to the threshold, noisy
  near-threshold data).
- NaN and inf raise `ValueError` as before; 1e150 values and float32 input give exactly the original loop's
  slopes.
- float32 distances match the original NumPy code exactly.
- `detect_features(n_jobs=2)` matches the sequential run exactly.

With `tests/test_PatternRecognition.py` and `tests/test_PTAClassifier.py`, 29 tests pass.

## Validation against public pta-learn: `detect_features_validation/`

`python detect_features_validation/run_validation.py` compares public pta-learn (latest PyPI release) with this
repository. See its README for options and outputs. Last full run (4 CPUs):

| Check | Result |
|---|---|
| Result checks (outputs, distances, parameters, stable pattern; sequential and `n_jobs=-1`) | 404/404 identical |
| Named edge cases (`detect_boundary`, `regime_detection`, `fit_predict`, `predict_optimize`, `detect_features` with `n_jobs`) | 88/88 identical |
| Random inputs | 400/400 identical |
| Theil-Sen kernel vs scikit-learn | max slope difference 2.4e-7, 0 boundary decisions moved |

| Scenario | Transients | Public | Repo, n_jobs=1 | Repo, n_jobs=-1 |
|---|---|---|---|---|
| Repository data | 6 | 3.4 s | 2.0 s (×1.73) | 1.0 s (×3.60) |
| Slope profiles | 64 | 43.2 s | 23.0 s (×1.88) | 10.3 s (×4.19) |
| Well-test models | 64 | 41.5 s | 22.4 s (×1.85) | 10.5 s (×3.95) |
| Stress: noisy, dense, wide | 30 | 18.9 s | 9.4 s (×2.02) | 3.7 s (×5.05) |
| Stress: late window, mixed lengths | 20 | 11.2 s | 6.3 s (×1.78) | 5.4 s (×2.08) |
| Stress: 12 transients per group | 24 | 14.8 s | 7.8 s (×1.90) | 2.6 s (×5.82) |
| **All** | **208** | **133.0 s** | **70.9 s (×1.88)** | **33.4 s (×3.98)** |

The parallel gain is smallest when the smoothing window changes inside a group (late window, mixed lengths),
because those transients need a second round. The first parallel call in a session also starts the worker
processes, which load pta-learn and its compiled code (about 1 s); the timings above are after that warm-up.

The first run of the suite found six edge-case differences in an earlier version of this branch:

- ties at the boundary threshold;
- NaN and inf input (scikit-learn raised, the kernel did not);
- values around 1e150;
- float32 distances (3e-13).

The fallbacks and the threshold recheck above were added for them. None of these inputs occurs in the normal
`detect_features` pipeline on float64 data, and the 46 benchmark groups compared earlier were already identical.
