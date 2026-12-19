"""Tests for the three reliability fixes from the pta-learn audit.

1. A shut-in missed by the pressure peaks no longer merges with its neighbour when rate data is given.
2. PTAClassifier labels do not depend on the time unit (time_unit argument).
3. Non-positive or missing derivative points are left out instead of becoming log-derivative 0.
"""
import os
import warnings

import numpy as np
import pandas as pd
import pytest

from pta_learn import PTAClassifier
from pta_learn.ti_misc import to_dataframe, to_dataframe_rate
from pta_learn.ti_workflow import ti_workflow
from pta_learn.tpmr import TPMR, estimate_pressure_noise, find_zero_rate_periods

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def make_history(n_days=60, seed=0, noise=0.02, m=5.0):
    """Synthetic injector: injection with 1-3 rate steps, then a shut-in, repeated (1-minute data)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, n_days * 24, 1 / 60.0)
    events, shutins, cur = [], [], 0.0
    while cur < t[-1]:
        for _ in range(rng.integers(1, 4)):
            events.append((cur, float(rng.uniform(500, 1500))))
            cur += float(rng.uniform(15, 60))
        if cur >= t[-1]:
            break
        si = float(rng.uniform(12, 48))
        events.append((cur, 0.0))
        shutins.append((cur, min(cur + si, t[-1])))
        cur += si
    ev_t = np.array([e[0] for e in events])
    ev_q = np.array([e[1] for e in events])
    dq = np.diff(np.concatenate([[0.0], ev_q]))
    p = np.full_like(t, 300.0)
    for ti, d in zip(ev_t, dq):
        mask = t > ti
        p[mask] += m * d / 1000.0 * np.log10(1 + (t[mask] - ti) / 0.05)
    p += rng.normal(0, noise, size=len(t))
    rate = ev_q[np.searchsorted(ev_t, t, side="right") - 1] * (1 + rng.normal(0, 0.01, size=len(t)))
    ts = pd.Timestamp("2030-01-01") + pd.to_timedelta(t, unit="h")
    return pd.Series(p, index=ts), pd.Series(rate, index=ts), [s for s in shutins if s[0] < t[-1]]


@pytest.fixture(scope="module")
def missed_case():
    # The audit's case: the shut-in at ~924 h drops 7.9 bar, below the default prominence (8.5).
    sp, sr, true_si = make_history(seed=3, noise=0.02)
    return to_dataframe(sp), to_dataframe_rate(sr), true_si


def _found(true_si, detected, tol=3.0):
    starts = detected["start/hr"].to_numpy() if len(detected) else np.array([])
    return sum(bool(np.any(np.abs(starts - s) < tol)) for s, _ in true_si)


class TestShutinRateCrossCheck:
    def test_noise_estimate_ignores_trend(self):
        rng = np.random.default_rng(0)
        p = np.linspace(0, 100, 5000) + rng.normal(0, 0.5, 5000)
        assert estimate_pressure_noise(p) == pytest.approx(0.5, rel=0.1)

    def test_zero_rate_periods(self):
        ts = pd.date_range("2030-01-01", periods=10, freq="h")
        rate = pd.DataFrame({"Timestamp": ts, "Rate": [100, 100, 0, 0, 0, 100, 100, 0, 0, 0], "Time": np.arange(10.0)})
        periods = find_zero_rate_periods(rate)
        assert len(periods) == 2
        assert periods["start/timestamp"].iloc[0] == ts[2] and periods["end/timestamp"].iloc[0] == ts[5]
        assert periods["end/timestamp"].iloc[1] == ts[9]  # record ends shut in

    def test_tpmr_without_rate_is_unchanged(self, missed_case):
        df_bhp, _, true_si = missed_case
        _, _, all_si, _ = TPMR(df_bhp, None, 5)
        assert _found(true_si, all_si) < len(true_si)  # still misses, as before

    def test_tpmr_with_rate_finds_every_shutin(self, missed_case):
        df_bhp, df_rate, true_si = missed_case
        with pytest.warns(UserWarning, match="rate data shows"):
            _, _, all_si, _ = TPMR(df_bhp, None, 5, df_rate=df_rate)
        assert _found(true_si, all_si) == len(true_si)

    def test_workflow_keeps_each_shutin_separate(self, missed_case):
        df_bhp, df_rate, true_si = missed_case
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new = ti_workflow(df_bhp, df_rate, p=None, interval_shutin=5, interval_injection=5)
            old = ti_workflow(df_bhp, df_rate, p=None, interval_shutin=5, interval_injection=5,
                              check_shutins_with_rate=False)
        assert _found(true_si, new[0]) == len(true_si)
        assert _found(true_si, old[0]) < len(true_si)
        # the real 39-hour shut-in at ~831.7 h is a shut-in again, not part of a flowing interval
        assert np.any(np.abs(new[0]["start/hr"].to_numpy() - 831.7) < 1.0)

    def test_real_data_unchanged(self, df_bhp, df_rate):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new = ti_workflow(df_bhp, df_rate, p=None, interval_shutin=5, interval_injection=5)
            old = ti_workflow(df_bhp, df_rate, p=None, interval_shutin=5, interval_injection=5,
                              check_shutins_with_rate=False)
        for a, b in zip(new[:6], old[:6]):
            pd.testing.assert_frame_equal(a, b)


def _labels(df, **kwargs):
    clf = PTAClassifier(**kwargs)
    clf.fit(df.values)
    out, _, _ = clf.predict_optimize()
    return out, clf


@pytest.fixture(scope="module")
def transient():
    return pd.read_csv(os.path.join(DATA_DIR, "Stable_Pattern_loglog_transient1.csv"))


@pytest.fixture(scope="module")
def hours(transient):
    return _labels(transient)


@pytest.fixture(scope="module")
def transient2():
    return pd.read_csv(os.path.join(DATA_DIR, "Stable_Pattern_loglog_transient2.csv"))


class TestTimeUnit:
    @pytest.mark.parametrize("unit, factor", [("seconds", 3600.0), ("minutes", 60.0), ("days", 1 / 24)])
    def test_same_labels_in_any_unit(self, transient, hours, unit, factor):
        scaled = transient.copy()
        scaled["Time"] = scaled["Time"] * factor
        out, clf = _labels(scaled, time_unit=unit)
        np.testing.assert_array_equal(out.Regime.values, hours[0].Regime.values)
        assert clf.filter_value == pytest.approx(hours[1].filter_value)
        # output time stays in the unit passed
        np.testing.assert_allclose(out.Time.values, hours[0].Time.values * factor, rtol=1e-9)

    def test_unknown_unit(self):
        with pytest.raises(ValueError):
            PTAClassifier(time_unit="weeks")

    def test_aliases(self):
        assert PTAClassifier(time_unit="s").time_unit == "seconds"
        assert PTAClassifier(time_unit="Days").time_unit == "days"

    def test_warns_when_hours_look_like_seconds(self, transient):
        scaled = transient.copy()
        scaled["Time"] = scaled["Time"] * 3600.0
        with pytest.warns(UserWarning, match="time_unit"):
            PTAClassifier().fit(scaled.values)


class TestNonPositiveDerivative:
    @pytest.mark.parametrize("bad", ["negative", "zero", "nan"])
    def test_bad_points_are_left_out(self, transient2, bad):
        transient = transient2
        idx = np.array([60, 67, 75, 82, 90, 101])
        broken = transient.copy()
        value = {"negative": -0.1 * broken.loc[idx, "Derivative"], "zero": 0.0, "nan": np.nan}[bad]
        broken.loc[idx, "Derivative"] = value
        with pytest.warns(UserWarning, match="6 of"):
            out_b, clf_b = _labels(broken)
        out_d, _ = _labels(transient.drop(index=idx).reset_index(drop=True))
        assert clf_b.n_dropped_points == 6
        np.testing.assert_array_equal(out_b.Regime.values, out_d.Regime.values)
        assert np.isfinite(out_b.Log_pressure_derivative.values).all()

    def test_clean_data_drops_nothing(self, transient2):
        transient = transient2
        clf = PTAClassifier()
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            clf.fit(transient.values)
        assert clf.n_dropped_points == 0

    def test_too_few_positive_points(self):
        data = np.array([[1.0, 1.0, -1.0], [2.0, 2.0, 1.0], [3.0, 3.0, 0.0]])
        with pytest.warns(UserWarning), pytest.raises(ValueError):
            PTAClassifier().fit(data)
