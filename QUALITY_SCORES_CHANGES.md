# Faster transient quality scores (`compute_scores`)

Branch `speedup-quality-scores`: public pta-learn 1.1.0 plus a faster `transient_quality_scores.compute_scores`.
The change is in `pta_learn/transient_quality_scores.py`. Tools to validate it against public pta-learn are in
`quality_scores_validation/`.

## Improvements vs public pta-learn 1.1.0 (short note)

- **Same results.** Scores, rate percentiles and the feature table are identical to public 1.1.0, with no
  tolerance, on every case, edge case and random input of the validation suite.
- **Faster on every input, most on steady or rounded rates.** Over the 24 cases of the default validation run
  (11,754 transients): 138.3 s → 26.7 s (×5.2).
  - Histories of 30 to 730 days, 5 min pressure and 1 h rate (the resampling `compute_scores` recommends):
    ×1.2 to ×2.1.
  - Rates that are steady or rounded (ties or equal values in the Wilcoxon samples): ×54 to ×65. Public
    pta-learn spent about 0.25 s per Wilcoxon test there.
  - Raw 1-minute series without resampling: ×7.7.
- **Nothing degraded.** Inputs the fast paths do not cover (unsorted indexes, non-Timestamp
  bounds, float32 or NaN rates, other scipy versions) run the original code, so they give the same values and raise
  the same errors as before.

## What changed

- **Time windows by binary search** (`_time_window`). `extract_pressure_features`, `extract_rate_features` and
  `extract_stat_test_results` selected each window with a boolean mask over the whole series
  (`series[(index >= start) & (index < end)]`), five times per transient. On a sorted, NaT-free nanosecond
  `DatetimeIndex` with `Timestamp` bounds of the same time-zone kind, those rows are one contiguous block, so
  two `np.searchsorted` calls find it. Anything else uses the original mask.
- **Lighter Wilcoxon call** (`_wilcoxon_pvalue`). `scipy.stats.wilcoxon` wraps its core
  (`scipy.stats._wilcoxon._wilcoxon_nd`) in a generic axis/NaN handler that costs more than the test on short
  samples. For 1-D, finite, equal-length float64 samples of 3 or more values that wrapper passes the arrays
  through unchanged, so the core is called directly with the same arguments. Only on scipy 1.15 (the version
  pta-learn pins); any other version calls `scipy.stats.wilcoxon`.
- **Exact count instead of a permutation test** (`_signed_rank_permutation_pvalue`). For 3 to 13 pairs with ties
  or zero differences, scipy runs `permutation_test` over all 2<sup>n</sup> sign flips and recomputes the
  signed-rank statistic for each one. Flipping signs does not change the ranks, so each flip's statistic is a sum
  of whole or half ranks; these sums are counted exactly by dynamic programming, and the p-value is formed with
  scipy's own comparisons (including its relative tolerance) and arithmetic. scipy's own `_wilcoxon_statistic`
  still computes the observed statistic and decides whether the permutation test applies. Same scipy 1.15
  condition. This one was found by the validation suite: public pta-learn took 17 to 36 s on half-year and
  one-year histories with rounded or constant rates.
- **Not done, because the results would not be identical:**
  - computing the rolling mean once for the whole series (the per-transient rolling mean restarts at each
    transient, and pandas' running sums depend on where they start);
  - running all Wilcoxon tests in one batched call (scipy decides on ties and the method across the whole batch).
- **Unchanged.** Signatures, formulas, score transforms, rate percentiles, the order of operations and all error
  messages. The remaining time is pandas' per-slice work (rolling mean, std, quantiles) and scipy's Wilcoxon core
  for larger or tie-free samples.

## Tests: `tests/test_quality_scores_speedup.py`

- `compute_scores` and `compute_features` match the original code exactly (masks and `scipy.stats.wilcoxon`
  switched back in), with noisy and with rounded rates.
- `_time_window` matches the mask on sorted, tz-aware, duplicated, reversed, second-resolution and empty indexes.
- `_wilcoxon_pvalue` matches `scipy.stats.wilcoxon` (value and type, or the same `ValueError`) on 300 random
  samples with and without ties.
- The exact count is used for small tied samples and left to scipy otherwise.

10 tests pass. The rest of the repository's tests: 39 pass; 30 others need the external C5R dataset from GitHub,
which could not be downloaded where this was run, and do not touch quality scores.

## Validation against public pta-learn: `quality_scores_validation/`

`python quality_scores_validation/run_validation.py [datasets ...]` compares public pta-learn (latest PyPI release)
with this repository. It reads app datasets in the same layout as `bourdet_validation` (`_aw/state.json` with the
TI table, `<well>_BHP.pkl`, `<well>_RATE.pkl`). See its README for options and outputs. Last full run (default
options, about 15 minutes on 4 CPUs):

| Check | Result |
|---|---|
| Result checks (scores + percentiles, `merge=False`, `compute_features`) on 24 cases | 96/96 identical |
| Named edge cases | 271/271 identical |
| Random inputs | 2000/2000 identical |

| Scenario | Cases | Transients | Public | Repo |
|---|---|---|---|---|
| Repository data (`data/ti_p.csv`, `ti_r.csv`) | 1 | 13 | 0.07 s | 0.05 s (×1.5) |
| Synthetic: baseline, noisy, gaps, drift, long periods | 10 | 1,001 | 5.7 s | 3.4 s (×1.7) |
| Synthetic: quantized, constant rate | 4 | 564 | 79.1 s | 1.3 s (×60.7) |
| Synthetic: short periods (1–6 h) | 2 | 7,474 | 26.8 s | 13.8 s (×1.9) |
| Stress: raw 1-minute series | 1 | 246 | 5.0 s | 0.65 s (×7.7) |
| Stress: three years, overlapping transients | 2 | 1,472 | 8.3 s | 4.4 s (×1.9) |
| Stress: unsorted, duplicates, tz-aware, irregular | 4 | 984 | 13.3 s | 3.2 s (×4.2) |
| **All** | **24** | **11,754** | **138.3 s** | **26.7 s (×5.2)** |

Unsorted indexes gain least (×1.1), because they use the original masks.

No real app dataset was available for this run: datasets in the app layout were tested by writing the synthetic
histories in that layout (`--write-inputs`) and reading them back. How the app resamples the series before
`compute_scores` is not known here; the suite uses 5 min pressure and 1 h rate means, and
`--pressure-resample` / `--rate-resample` change that.
