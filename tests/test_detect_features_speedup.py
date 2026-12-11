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
