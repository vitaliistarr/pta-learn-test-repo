"""The quality-score speed-up must give exactly what the original code gives.

The original behaviour is obtained from the same module with the speed-ups switched off: ``_time_window``
replaced by the boolean mask the public code used, and the Wilcoxon shortcuts disabled so that
``scipy.stats.wilcoxon`` runs. quality_scores_validation/ compares against the PyPI release itself.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import wilcoxon

from pta_learn import transient_quality_scores as tqs

T0 = pd.Timestamp("2024-01-01")


def _mask_window(series, start_ts, end_ts):
    return series[(series.index >= start_ts) & (series.index < end_ts)]


@pytest.fixture
def original(monkeypatch):
    def run(fn, *args, **kwargs):
        with monkeypatch.context() as m:
            m.setattr(tqs, "_time_window", _mask_window)
            m.setattr(tqs, "_WILCOXON_CORE", None)
            return fn(*args, **kwargs)
    return run


def _history(days=40, seed=0, quantize=None):
    rng = np.random.default_rng(seed)
    idx_p = pd.date_range(T0, periods=days * 288, freq="5min")
    idx_r = pd.date_range(T0, periods=days * 24, freq="1h")
    level = np.repeat(rng.choice([0.0, 500.0, 900.0], days), 24)
    rate = level + rng.normal(0, 5, len(idx_r))
    if quantize:
        rate = np.round(rate / quantize) * quantize
    p = 3000 - np.repeat(level, 12) * 0.5 + rng.normal(0, 0.3, len(idx_p))
    starts = [T0 + pd.Timedelta(hours=24 * k + 1) for k in range(1, days - 1, 2)]
    durs = [float(rng.uniform(4, 20)) for _ in starts]
    ti = pd.DataFrame({"start/timestamp": starts,
                       "end/timestamp": [s + pd.Timedelta(hours=d) for s, d in zip(starts, durs)],
                       "duration/hr": durs})
    return pd.Series(p, index=idx_p, name="BHP"), pd.Series(rate, index=idx_r, name="RATE"), ti


@pytest.mark.parametrize("quantize", [None, 25.0])
def test_compute_scores_identical(original, quantize):
    p, r, ti = _history(quantize=quantize)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = original(tqs.compute_scores, ti.copy(), r.copy(), p.copy())
        got = tqs.compute_scores(ti.copy(), r.copy(), p.copy())
        want_f = original(tqs.compute_features, ti.copy(), r.copy(), p.copy())
        got_f = tqs.compute_features(ti.copy(), r.copy(), p.copy())
    pd.testing.assert_frame_equal(got[0], want[0], check_exact=True)
    assert got[1] == want[1]
    pd.testing.assert_frame_equal(got_f, want_f, check_exact=True)


@pytest.mark.parametrize("make_index", [
    lambda: pd.date_range(T0, periods=200, freq="1h"),
    lambda: pd.date_range(T0, periods=200, freq="1h", tz="UTC"),
    lambda: pd.DatetimeIndex(np.repeat(pd.date_range(T0, periods=100, freq="1h").to_numpy(), 2)),
    lambda: pd.date_range(T0, periods=200, freq="1h")[::-1],
    lambda: pd.date_range(T0, periods=200, freq="1h").as_unit("s"),
    lambda: pd.DatetimeIndex([]),
])
def test_time_window_matches_mask(make_index):
    idx = make_index()
    s = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    tz = idx.tz
    bounds = [T0 + pd.Timedelta(minutes=m) for m in (-90, 0, 30, 60, 3000, 12000, 20000)]
    if tz is not None:
        bounds = [b.tz_localize(tz) for b in bounds]
    for a in bounds:
        for b in bounds:
            pd.testing.assert_series_equal(tqs._time_window(s, a, b), _mask_window(s, a, b))


def test_wilcoxon_pvalue_matches_scipy():
    rng = np.random.default_rng(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(300):
            n = int(rng.integers(3, 60))
            x = rng.normal(size=n)
            if k % 2:                                  # ties and zero differences
                x = np.round(x * 2) / 2
                y = np.where(rng.random(n) < 0.4, x, np.round(rng.normal(size=n) * 2) / 2)
            else:
                y = rng.normal(size=n)
            try:
                want = wilcoxon(x, y, alternative="two-sided").pvalue
            except ValueError:
                with pytest.raises(ValueError):
                    tqs._wilcoxon_pvalue(x, y)
                continue
            got = tqs._wilcoxon_pvalue(x, y)
            assert type(got) is type(want)
            assert got == want or (np.isnan(got) and np.isnan(want))


def test_permutation_count_used_for_small_tied_samples():
    tqs._load_scipy_core()
    if tqs._WILCOXON_STATISTIC is None:
        pytest.skip("shortcut only on scipy 1.15")
    x = np.array([5.0, 5.0, 6.0, 6.0, 7.0, 7.0, 8.0, 9.0])
    y = np.array([5.0, 4.0, 6.0, 7.0, 6.0, 8.0, 7.0, 9.0])
    p = tqs._signed_rank_permutation_pvalue(x, y)
    assert p is not None
    assert p == wilcoxon(x, y, alternative="two-sided").pvalue
    # no ties, no zeros: scipy's exact distribution, left to scipy
    assert tqs._signed_rank_permutation_pvalue(np.arange(5.0), np.array([0.5, 2.25, 1.0, 3.7, 6.0])) is None
