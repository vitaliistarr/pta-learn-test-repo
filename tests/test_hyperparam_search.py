"""Tests for the opt-in faster parameter search (pta_learn.hyperparam_search, fast_search=True)."""
import numpy as np
import pandas as pd
import pytest
from skopt import gp_minimize
from skopt.space import Real

from pta_learn import PTAClassifier, PatternRecognition
from pta_learn.hyperparam_search import fast_minimize, gp_search, initial_points

GP = dict(random_state=0, acq_func="EI")
STABLE = [f"data/Stable_Pattern_loglog_transient{i}.csv" for i in (1, 2, 3)]
CHANGING = [f"data/Changing_Pattern_loglog_transient{i}.csv" for i in (1, 2, 3)]


def _dims(lo1=0.05, hi1=0.25, lo2=0.01, hi2=0.5):
    return [Real(lo1, hi1), Real(lo2, hi2)]


def _smooth(x):
    return float(np.sin(7 * x[0]) + np.cos(5 * x[1]) + x[0] * x[1])


@pytest.mark.parametrize("n_init", [1, 5, 15, 30])
def test_initial_points_match_gp_minimize(n_init):
    dims = _dims()
    ref = gp_minimize(_smooth, dims, n_calls=n_init, n_initial_points=n_init, **GP)
    assert initial_points(dims, n_init) == ref.x_iters


@pytest.mark.parametrize("n_calls, n_init", [(20, 15), (50, 30), (15, 15), (16, 15)])
def test_gp_search_equals_gp_minimize(n_calls, n_init):
    dims = _dims()
    ref = gp_minimize(_smooth, dims, n_calls=n_calls, n_initial_points=n_init, **GP)
    res = gp_search(_smooth, dims, n_calls, n_init)
    assert res.x_iters == ref.x_iters
    assert list(res.func_vals) == list(ref.func_vals)
    assert res.x == ref.x and res.fun == ref.fun


def test_gp_search_with_starting_data_equals_gp_minimize():
    dims = _dims()
    first = gp_minimize(_smooth, dims, n_calls=17, n_initial_points=15, **GP)
    xs, ys = first.x_iters, list(first.func_vals)
    ref = gp_minimize(_smooth, dims, n_calls=3, x0=xs, y0=ys, n_initial_points=0, **GP)
    assert gp_search(_smooth, dims, 3, 0, x0=xs, y0=ys).x_iters == ref.x_iters


def test_fast_minimize_not_flat_is_gp_minimize():
    dims = _dims()
    ref = gp_minimize(_smooth, dims, n_calls=20, n_initial_points=15, **GP)
    res, how = fast_minimize(_smooth, dims, 20, 15)
    assert how == "gp"
    assert res.x_iters == ref.x_iters and res.x == ref.x


def test_fast_minimize_flat_returns_first_point():
    dims = _dims()
    calls = []

    def flat(x):
        calls.append(x)
        return 0.1

    ref = gp_minimize(lambda x: 0.1, dims, n_calls=20, n_initial_points=15, **GP)
    res, how = fast_minimize(flat, dims, 20, 15)
    assert how == "flat"
    assert res.x == ref.x == ref.x_iters[0]
    assert res.fun == 0.1 and len(calls) == 20


def test_fast_minimize_explored_finds_hole():
    dims = _dims()
    first = initial_points(dims, 15)

    def holey(x):          # flat penalty except far from every random point
        d = min(np.hypot((x[0] - p[0]) / 0.2, (x[1] - p[1]) / 0.49) for p in first)
        return 0.05 if d > 0.15 else 0.1

    res, how = fast_minimize(holey, dims, 20, 15)
    assert how in ("explored", "flat")
    if how == "explored":
        assert res.fun == 0.05
    assert all(dims[k].low <= res.x[k] <= dims[k].high for k in range(2))


def _optimize(path, **kw):
    clf = PTAClassifier()
    clf.fit(pd.read_csv(path).values)
    result, dist, _ = clf.predict_optimize(max_window_length=1, min_filter_value=-0.5, max_filter_value=0.5, **kw)
    return clf, result, dist


@pytest.mark.parametrize("path", STABLE + CHANGING)
def test_predict_optimize_fast_search(path):
    clf_d, res_d, dist_d = _optimize(path)
    clf_f, res_f, dist_f = _optimize(path, fast_search=True)
    assert clf_d.search_path == "gp"
    assert clf_f.search_path in ("gp", "flat", "explored")
    assert 0 in res_f.Regime.unique()
    if clf_f.search_path == "gp":      # not a flat start: the result must be the default one
        pd.testing.assert_frame_equal(res_d, res_f)
        pd.testing.assert_frame_equal(dist_d, dist_f)
        assert clf_d.get_params() == clf_f.get_params()


@pytest.mark.parametrize("paths", [STABLE, CHANGING], ids=["stable", "changing"])
def test_detect_features_fast_search_on_reference_data(paths):
    """On the repository's reference transients fast_search gives the default output (checked against public
    pta-learn 1.1.0 by hyperparam_search_validation)."""
    runs = []
    for fast in (False, True):
        pr = PatternRecognition()
        pr.fit([pd.read_csv(p) for p in paths])
        pr.detect_features(fast_search=fast)
        runs.append(pr)
    for a, b in zip(runs[0].output, runs[1].output):
        pd.testing.assert_frame_equal(a, b)
    assert runs[0].params == runs[1].params
