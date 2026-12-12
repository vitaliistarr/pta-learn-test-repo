# Faster weighted average rate per interval

Branch `speedup-weighted-rate`: public pta-learn 1.1.0 plus a faster
`ti_workflow.calculate_weighted_averaged_rate`. The change is in `pta_learn/ti_workflow.py`. Tools to validate it
against public pta-learn are in `weighted_rate_validation/`.

## Improvements vs public pta-learn 1.1.0 (short note)

- **Faster, same results.** On a year of 1-minute rate samples with 400 intervals (the audit's slow case) the
  weighted rates take about 20 ms instead of 0.84 to 1.2 s (44 to 53× faster across runs). Over the validation
  run's 9 datasets as they are, 1.53 s → 0.05 s (30×); with intervals split to 1 h and rates densified to 1 min,
  42.0 s → 0.58 s (73×).
  The gain grows with samples × intervals. With a dozen intervals and millions of samples it is 3 to 7×,
  because the work done once per sample (the unchanged shut-in threshold and the weights) is then most of the
  time.
- **Identical output.** Every weighted rate is bit-identical to public 1.1.0, with the same table, dtypes,
  timestamps and cell types, also with the shut-in threshold off and with object-column breakpoints.
- **Whole `ti_workflow`: about 1.1× faster** on the repository and synthetic data, because the workflow puts
  only a few breakpoints on these series; the weighted rate gains most when there are many intervals.
- **Checked on both pandas versions.** numpy 2.1.3 / pandas 2.2.3 / scipy 1.15.0 (the versions pyproject pins:
  192/192 checks including the full `ti_workflow`, all 80 repository tests pass) and numpy 2.5 / pandas 3.0
  (129/129 checks).
- **Nothing degraded.** Inputs the app does not produce (unsorted or missing rate timestamps, time zones, text
  or object timestamps, nullable rates, duplicate columns, dates outside the nanosecond range) run the original
  code, so they give the same values and raise the same errors as before.

## What changed

- **Interval selection.** Public pta-learn built a boolean mask over the whole rate series for every interval
  (`start <= t < end`), so the time grew with samples × intervals. `_fast_interval_slices` now converts the
  sorted rate timestamps and the breakpoints to integer nanoseconds once and finds each interval's first and
  last sample with `np.searchsorted` (left side for both ends, the same half-open interval). A NaT breakpoint
  selects nothing, as the mask did.
- **Same arithmetic.** Each interval's samples go through `_interval_weighted_average`, the original code
  unchanged (half-interval weights, then `np.average`). The audit's prototype used a cumulative integral,
  which changes the rounding; this version does not.
- **When the fast path is used.** Rate `Timestamp` is a single sorted (non-decreasing), time-zone-naive `datetime64` column
  without NaT, `Rate` is a numpy integer or float column, and every breakpoint `Timestamp` is a time-zone-naive
  `pd.Timestamp` or NaT (in a `datetime64` or object column). Any time unit from seconds to nanoseconds works
  (pandas 3 parses text to microseconds). Otherwise the original mask loop runs.
- **Unchanged.** The signature, the shut-in threshold, the output table, its columns and types, and the rest of
  `ti_workflow`.

## Tests: `tests/test_weighted_rate_speedup.py`

A copy of the published function is kept in the test file as the reference.

- Random step-rate histories (breakpoints on and between samples), with the default threshold, no threshold
  and another `zero_q_frac`: identical output, and the binary-search path is used.
- Object breakpoints and seconds, microseconds and nanoseconds timestamps: identical output.
- Gaps, zero-length and out-of-range intervals, NaN and inf rates, a NaT breakpoint: identical output.
- Unsorted rate rows, a NaT rate timestamp and time-zone-aware data take the original path and give identical
  output.
- The inputs are not modified.

## Validation: `weighted_rate_validation/`

`python weighted_rate_validation/run_validation.py [DATASETS ...]` compares this branch with public pta-learn
(PyPI) side by side on app datasets (`_aw/state.json`, same layout as the Bourdet and detect_features suites),
the repository's reference data, eight synthetic rate histories, densified and split stress scenarios, 66 named
edge cases and 3000 random inputs, and writes `weighted_rate_validation_report.html`. See its README.
