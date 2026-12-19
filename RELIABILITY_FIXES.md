# Reliability fixes: the audit's top three

The pta-learn audit (speed and reliability, on 1.1.0) ranked 18 reliability issues. This branch fixes the three it
ranked first, all High. Everything else is unchanged. `reliability_validation/` runs old (public 1.1.0) and new side
by side and writes an easy-to-read report; see its README.

## 1. One missed shut-in corrupts its neighbours (`tpmr.py`, `ti_workflow.py`)

**Problem.** TPMR finds shut-in ends as pressure valleys (`find_peaks` with a prominence from the pressure range).
A shut-in with a small pressure drop (after a low rate) falls under the prominence and is missed. The missing
breakpoint merges the real shut-in before it into one long interval, whose weighted rate is then non-zero, so rate
validation relabels it as flowing: one miss loses two shut-ins.

**Fix.** When `ti_workflow` has rate data (`check_shutins_with_rate=True`, the default):

- `find_missed_valleys`: every period with the rate below the shut-in threshold (the same threshold as
  `calculate_weighted_averaged_rate`) for at least an hour must contain a detected valley. If none does and the
  pressure fell by more than 10 × the noise level (MAD of pressure differences) and 10 % of the prominence, the
  lowest pressure in that period is added as the shut-in end.
- `correct_shutin_starts`: if the zero-rate period ending at a valley starts more than max(1 h, 10 % of its length)
  after the detected shut-in start, and the rate in between shows injection, the start moves to the pressure top at
  the moment the rate stopped.

`TPMR(df_bhp, p, interval)` without rate data is unchanged; `TPMR(..., df_rate=...)` uses the cross-check. A
`UserWarning` lists what was added or moved.

**What changes for a user.** Only wells where TPMR missed a shut-in: more shut-ins, fewer long flowing intervals,
and LMIR (unchanged) now splits the recovered injection periods like any other. A record that ends during a
shut-in has it end 3 samples before the last reading. `check_shutins_with_rate=False` gives the old result.

**Limits.** Needs rate data that is zero (below threshold) during shut-ins. Zero-rate periods under 1 h or with a
pressure drop under the noise floor are left alone. Pressure and rate clocks offset by more than the tolerance can
stop it. The default prominence is unchanged (the audit's noise-based prominence would also change results
without rate data); without rate data a small shut-in is still missed.

## 2. Regime labels depend on the time unit (`feature_extraction.py`, `pattern_recognition.py`)

**Problem.** `filter_value` (the wellbore-storage cut-off) and its search bounds are absolute log10 times that only
mean something in hours. The same transient gave 145 radial points in hours, 143 in seconds and 0 in days.

**Fix.** `PTAClassifier(time_unit='hours')`, also `'minutes'`, `'seconds'`, `'days'` (aliases `s`, `min`, `h`, `d`).
Time is converted to hours inside `fit`; output `Time` and `Log_time` (and the plot) stay in the unit passed;
`filter_value` is always log10(hours). `PatternRecognition.detect_features(time_unit=...)` passes it on. A warning
appears when time in 'hours' passes 100,000 (likely seconds).

**What changes for a user.** Nothing in hours (identical labels and outputs). **Limits.** The unit has to be stated.
The audit suggested working in decades from the transient's start, which needs no unit but would change labels for
hours data whose first point isn't near 1e-5 h.

## 3. Non-positive derivative points distort labels (`feature_extraction.py`)

**Problem.** log10 of a zero, negative or missing derivative became 0 (a derivative of 1). 6 bad points of 130
changed 189 of 500 labels.

**Fix.** `PTAClassifier.fit` leaves those points out before resampling (the derivative is interpolated across
them), warns with the count, and keeps it in `clf.n_dropped_points`. Fewer than 2 good points raise `ValueError`.

**What changes for a user.** Clean data: nothing. Data with bad points: the labels of the same transient without
them, plus a warning. **Limits.** A long run of bad points becomes one interpolated stretch. pta-learn's own Bourdet
derivative takes the absolute value (audit rank 14), so this mostly matters for derivatives from other tools.

## Tests

`tests/test_reliability_fixes.py` (17 tests) covers all three; the existing 59 tests pass unchanged.
