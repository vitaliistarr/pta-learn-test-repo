import numpy as np
import pandas as pd
from sklearn.linear_model import TheilSenRegressor

from pta_learn import PatternRecognition
from pta_learn.utils import theil_sen_rolling_slopes


def _load(case):
    return [pd.read_csv(f"data/{case}_loglog_transient{i}.csv") for i in (1, 2, 3)]


def test_theil_sen_kernel_matches_sklearn():
    df = _load("Stable_Pattern")[0]
    t = np.log10(df["Time"].values)
    p = np.log10(df["Derivative"].values)
    window = 10
    expected = np.array([abs(TheilSenRegressor().fit(t[i - window:i].reshape(-1, 1), p[i - window:i]).coef_[0])
                         for i in range(window, len(t))])
    np.testing.assert_allclose(theil_sen_rolling_slopes(t, p, window), expected, rtol=0, atol=1e-9)


def test_parallel_detect_features_matches_sequential():
    data = _load("Changing_Pattern")
    seq = PatternRecognition()
    seq.fit(data)
    seq.detect_features()
    par = PatternRecognition()
    par.fit(data)
    par.detect_features(n_jobs=2)
    assert seq.params == par.params
    for a, b in zip(seq.output, par.output):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    for a, b in zip(seq.distance, par.distance):
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def _sklearn_rolling_slopes(t, p, window):
    """The loop detect_boundary used before the compiled kernel."""
    return np.array([abs(TheilSenRegressor().fit(t[i - window:i].reshape(-1, 1), p[i - window:i]).coef_[0])
                     for i in range(window, len(t))])


def _boundary_decisions(slope, window, threshold):
    return np.array([slope[i:i + window].mean() > threshold for i in range(len(slope) - window)])


def test_boundary_decisions_match_sklearn_at_the_threshold():
    # Window means that sit on the threshold are recomputed with scikit-learn, so ties decide the same way
    from pta_learn import PTAClassifier
    t = np.linspace(-4, 3, 300)
    rng = np.random.default_rng(8)
    for p, thr in ((0.7 * t + 1, 0.7), (0.5 * t, 0.5), (0.7 * t + rng.normal(0, 1e-5, 300), 0.7)):
        clf = PTAClassifier(slope_threshold=thr)
        fast = clf.rolling_theil_sen_slopes(t, p, 10)
        slow = _sklearn_rolling_slopes(t, p, 10)
        np.testing.assert_array_equal(_boundary_decisions(fast, 10, thr), _boundary_decisions(slow, 10, thr))


def test_unusual_input_uses_the_original_loop():
    from pta_learn import PTAClassifier
    import pytest
    t = np.linspace(-4, 3, 200)
    p = np.sin(t)
    clf = PTAClassifier()
    for bad in (np.nan, np.inf):
        q = p.copy()
        q[100] = bad
        with pytest.raises(ValueError):
            clf.rolling_theil_sen_slopes(t, q, 10)
    big_t, big_p = t * 1e150, p * 1e150
    np.testing.assert_array_equal(clf.rolling_theil_sen_slopes(big_t, big_p, 10),
                                  _sklearn_rolling_slopes(big_t, big_p, 10))
    t32, p32 = t.astype(np.float32), p.astype(np.float32)
    np.testing.assert_array_equal(clf.rolling_theil_sen_slopes(t32, p32, 10), _sklearn_rolling_slopes(t32, p32, 10))


def test_float32_distances_use_the_original_arithmetic():
    from pta_learn import PTAClassifier
    t = np.linspace(-4, 3, 500).astype(np.float32)
    p = (np.sin(t) + 0.1 * t).astype(np.float32)
    args = (300, ["a"] * 5, [0, 0.176, 0.364, -0.176, -0.364], t, p, 0.02, 0.5)
    np.testing.assert_array_equal(PTAClassifier.distance_calculation_logic(*args),
                                  PTAClassifier.distance_calculation_python(*args))
