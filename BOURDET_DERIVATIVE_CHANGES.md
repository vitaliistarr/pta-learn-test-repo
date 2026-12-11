# Vectorized Bourdet derivative (`der`)

Branch `claude/youthful-johnson-v3j184`: public pta-learn 1.1.0 merged in, plus a faster `der()` in
`pta_learn/bourdet_derivative.py`. Tools to validate it against public pta-learn are in `bourdet_validation/`.

## Improvements vs public pta-learn 1.1.0 (short note)

- **Faster.** `der()` finds every point's neighbours with one vectorized binary search (`np.searchsorted`)
  instead of a per-point Python loop.
  - On transients of 1,000+ points, `der` is about 20–30× faster.
  - The full `cal_loglog_*` call is 8–13× faster on large transients; transient selection and superposition
    are unchanged.
  - On the 68–113 point transients in `e2_boundary_case` the gain is 1.5–2×; its 9–10 point transients run
    the loop at the old speed.
- **Nothing degraded.** Results are identical to public 1.1.0: values, NaN positions, dtypes and raised
  errors. Short inputs (< 24 points) keep the old speed, because the original loop is faster there and
  is used.
- **Same behaviour on unusual inputs.** Inputs outside the normal pipeline form fall back to the original
  loop, so they behave exactly as before:
  - unsorted or NaN `Delta_Time`;
  - int, float32 or nullable columns.

  An earlier version of this branch differed from public here, and also on empty-result dtypes and on
  numpy warnings; all of these now match.

## What changed in `der`

- **Vectorized path.** Taken when there are at least 24 rows, all three columns are float64, and
  `Delta_Time` is ascending; this is what `super_time_inj` / `super_time_shutin` produce.
  - Next neighbour for every point: `idx1 = max(i+1, searchsorted(Delta_Time, Delta_Time[i]·e^L, 'right'))`.
  - The one after: `idx2 = max(idx1+1, searchsorted(Delta_Time, Delta_Time[idx1]·e^L, 'right'))`.
  - Where `idx2` runs past the end, it falls back to `e^(L/2)`, as before.
  - The Bourdet formula is unchanged and runs on whole arrays. numpy warnings are silenced, as the Python
    loop had none.
  - An empty result is the same `object`-dtype frame the loop returns.
- **Loop path.** `_der_loop()` is the original implementation, verbatim, and is used for every other
  input.
- **Errors.** Repeated superposition times (zero `x1`, `x2` or `x1+x2`) raise `ZeroDivisionError`, as
  before.
- **Unchanged.** The signature, output columns and row selection. `superposition_calculation.py`,
  `cal_loglog_shut`, `cal_loglog_inj` and all callers are untouched.

## Tests: `tests/test_bourdet_derivative.py`

The original loop is kept in the test file as `der_loop_reference`, and every test requires exact equality
(`assert_frame_equal(check_exact=True)`) with it:

- injection and shut-in transients of 3–5000 points, at five L values;
- 15 edge-case inputs at five L values, which must also raise no warnings;
- 400 seeded random inputs;
- empty inputs, and `ZeroDivisionError` on both paths.

The full suite passes (122 tests in this file).

## Validation against public pta-learn: `bourdet_validation/`

`python bourdet_validation/run_validation.py <datasets>` compares public pta-learn (latest PyPI release) with
this repository on app datasets (`<dataset>/_aw/state.json` + `<well>_BHP.pkl` / `<well>_RATE.pkl`):

- **Real data:** every loglog transient, an L sweep, and stress copies resampled to 1 min and 10 s.
- **Synthetic datasets:** eight well-test models (radial, wellbore storage, fracture, dual porosity, sealing
  fault, channel, closed and constant-pressure boundary) built on top of each dataset.
- **Edge cases:** 41 named and pipeline cases, plus 3000 random inputs.

It writes app-loadable loglog outputs and an interactive `report.html`. See `bourdet_validation/README.md`.

On `e2_boundary_case` (transient 5 regenerated from the original data) every check passes:

- 399/399 result checks, all bit-identical;
- 41/41 edge cases;
- 3000/3000 random inputs.

| Scenario | Points | der public → repo | Speed-up | cal_loglog speed-up |
|---|---|---|---|---|
| Original data | 320 | 0.88 → 0.60 ms | ×1.5 | ×1.04 |
| Resampled to 1 min | 156,694 | 282 → 10.7 ms | ×26 | ×7.9 |
| Resampled to 10 s | 938,585 | 1,847 → 83 ms | ×22 | ×9.5 |

## Data flow

`ti_workflow` transients → `cal_loglog_shut` / `cal_loglog_inj` → `super_time_shutin` / `super_time_inj` →
**`der`** → `normal_calc` (`normalization.py`, reads `Delta_Pressure` and `Derivative`) → `plot_TI_family`.
`feature_extraction.PTAClassifier` and `pattern_recognition` take derivative data as input but don't call `der`.
