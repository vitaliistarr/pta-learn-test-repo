# Faster pattern search across transients (`get_interval` / `get_stable_pattern`)

Branch `speedup-pattern-search`: public pta-learn 1.1.0 plus a faster stable-pattern search. The change is in
`pta_learn/pattern_recognition.py`. Tools to validate it against public pta-learn are in
`pattern_search_validation/`.

## Improvements vs public pta-learn 1.1.0 (short note)

- **Same results, much faster when transients must be left out.** `get_interval` tries every subset of the
  group's transients until one shares a flow regime long enough, so public pta-learn's time doubles with each
  transient. When no pattern is shared (every subset is searched), the search now takes 0.08 s instead of 30.2 s
  at 14 transients (×387), and 0.16 s at 16 transients (public: 131 s, ×830, measured once outside the suite). Over all 59 groups of the default
  validation run: 44.0 s → 0.91 s (×48). Every recognized flag, stable-pattern table, confidence and printed
  search log is identical to public 1.1.0, with no tolerance.
- **No change where the search was already quick.** When the first subset already shares a pattern (most groups
  of 3 to 6 similar transients), both take about 10 ms.
- **Opt-in greedy search for very large groups.** `get_stable_pattern(search='greedy')` /
  `get_interval(search='greedy')` tries about N²/2 subsets (0.02 s at 20 transients, where the exact search takes
  2 s). It is off by default because it can give a different result: in the default validation run it matched
  public pta-learn in 49 of 59 groups.
- **Nothing degraded.** Inputs the vectorised path does not cover (non-numeric or nullable columns, non-standard
  regime tables, non-finite times) run the original loop, so they give the same values and raise the same errors.

## What changed

- **The subset search** (`get_interval`). Public pta-learn, for every subset, builds a 500-point log grid between
  the latest start and the earliest end of the kept transients, interpolates each kept transient's regime labels
  onto it with `interp1d`, and scans a pandas frame for the longest run of each regime. The new `_SubsetSearch`
  class does the same per level of transients left out, in bulk:
  - A subset's grid depends only on which transient starts last and which ends first, so there are at most N²
    distinct grids. Each transient is interpolated once per grid it appears in, with the same `interp1d` call on
    the same grid, so the labels are bit-identical.
  - Each regime's "label equals regime" row is packed into bits; a subset's common run is a bitwise AND over its
    kept transients, done with NumPy for thousands of subsets at once.
  - Run durations use the same `np.log10` grid values; ties keep the first longest run and the first best subset
    in public's order (`itertools.combinations`), and the same lines are printed.
  - A subset whose grid cannot hold a run of the minimum length (a safe upper bound from the number of shared
    points) is skipped.
  - Inputs outside that path use `_reference_subsets`, the original per-subset loop.
- **`search` argument.** `get_interval(..., search='exhaustive')` (default, as before) or `'greedy'`;
  `get_stable_pattern` passes it through. Unknown values raise `ValueError`.
- **Unchanged.** `detect_features`, `compute_confidence`, plots, outputs, attributes, and every other method;
  the other arguments of `get_interval` and `get_stable_pattern`.

## Tests: `tests/test_pattern_search_speedup.py`

- The vectorised search matches the original loop (forced with `_fast_path_ok`) on 6 groups of 4 to 8
  transients, at minimum lengths 0.1, 0.3 and 1.0: recognized flag, intervals, confidence, printed log.
- A minimum length exactly equal to a run's duration, and one float step either side, gives the same result.
- Nullable `Float64` labels and a NaN time use the original loop.
- 14 transients with no shared pattern finish in under 10 s (about 0.1 s here).
- `search='greedy'` works and an unknown `search` raises `ValueError`.

With `tests/test_PatternRecognition.py`, `tests/test_PTAClassifier.py` and the TI workflow tests that need no
fixtures, 39 tests pass (`pytest --noconftest`). The other 30 TI workflow and TPMR tests use fixtures from
`tests/conftest.py`, which needs `requests` and downloads external data, so they were not run here; they do not
touch the pattern search.

## Validation against public pta-learn: `pattern_search_validation/`

`python pattern_search_validation/run_validation.py` compares public pta-learn (latest PyPI release) with this
repository. See its README for options and outputs. Last full run (4 CPUs):

| Check | Result |
|---|---|
| Result checks (`get_stable_pattern` at 0.3, `get_interval` at 0.1 and 1.0; recognized flag, intervals, confidence, log) | 177/177 identical |
| Named edge cases (0 to 10 transients, drop limits, exact minimum lengths, malformed and unsorted data, dtypes, ties, state) | 68/68 identical |
| Random inputs | 400/400 identical |
| Opt-in greedy search vs public (informational) | same result in 49/59 groups |

| Scenario | Groups | Transients | Public | Repo |
|---|---|---|---|---|
| Repository data | 2 | 6 | 0.013 s | 0.011 s (×1.1) |
| Slope profiles | 16 | 96 | 0.41 s | 0.18 s (×2.3) |
| Well-test models | 16 | 96 | 0.34 s | 0.20 s (×1.8) |
| Stress: noisy, wide, mixed lengths | 9 | 36 | 0.08 s | 0.08 s (×1.1) |
| Stress: 12 transients per group | 2 | 24 | 1.31 s | 0.043 s (×30) |
| No shared pattern, 4 to 14 transients | 6 | 54 | 39.2 s | 0.17 s (×224) |
| Pattern after leaving out 1 to 3 | 4 | 32 | 0.35 s | 0.12 s (×2.8) |
| Ties (identical transients) | 4 | 32 | 2.33 s | 0.10 s (×23) |
| **All** | **59** | **376** | **44.0 s** | **0.91 s (×48)** |

No shared pattern, by group size (the worst case: every subset is searched):

| Transients | Public | Repo | Speed-up |
|---|---|---|---|
| 8 | 0.36 s | 0.017 s | ×21 |
| 10 | 1.60 s | 0.024 s | ×68 |
| 12 | 6.92 s | 0.040 s | ×175 |
| 14 | 30.2 s | 0.078 s | ×387 |
| 16 | 131 s (measured once, outside the suite) | 0.16 s | ×830 |
| 18 | not run | 0.52 s | |
| 20 | not run | 2.04 s | |

Times are the search itself (`get_interval` as `get_stable_pattern` calls it), medians of up to 3 runs.
`detect_features` runs once per group with public pta-learn and both searches get its output.
