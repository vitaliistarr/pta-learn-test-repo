"""The vectorised subset search in PatternRecognition.get_interval against the original per-subset loop."""
import contextlib
import io
import re
import time

import numpy as np
import pandas as pd
import pytest

from pta_learn import PatternRecognition
from pta_learn import pattern_recognition as pr_module

DISTANCE_COLUMNS = ["Zero slope", "Linear-up 1", "Linear-up 2", "Linear-down 1", "Linear-down 2"]


def _transient(rng, segments, t0=-3.0, t1=3.0, n=500):
    """detect_features-style output: segments are (log t start, log t end, regime); the rest is WBS (4)."""
    lt = np.linspace(t0, t1, n)
    reg = np.full(n, 4.0)
    for a, b, r in segments:
        reg[(lt >= a) & (lt < b)] = r
    logd = np.cumsum(rng.normal(0, 0.02, n))
    out = pd.DataFrame({"Time": 10 ** lt, "Pressure": np.cumsum(10 ** logd), "Pressure_derivative": 10 ** logd,
                        "Log_time": lt, "Log_pressure": np.log10(np.cumsum(10 ** logd)),
                        "Log_pressure_derivative": logd, "Regime": reg})
    return out, pd.DataFrame(rng.random((n // 2, 5)), columns=DISTANCE_COLUMNS)


def _fragmented(rng, t0, t1):
    """Short segments, a new regime each time: no run reaches 0.3 log cycles."""
    segs, a, prev = [(t0, t0 + 0.5, 4)], t0 + 0.5, 4
    while a < t1:
        b = a + rng.uniform(0.08, 0.25)
        r = int(rng.choice([x for x in range(4) if x != prev]))
        segs.append((a, b, r))
        a, prev = b, r
    return segs


def _group(seed, n_tr, n_off):
    """n_tr transients; the first n_off have no long run, the others share a radial run."""
    rng = np.random.default_rng(seed)
    pairs = []
    for k in range(n_tr):
        t0, t1 = rng.uniform(-3.3, -2.7), rng.uniform(2.6, 3.4)
        if k < n_off:
            segs = _fragmented(rng, t0, t1)
        else:
            a = rng.uniform(-0.6, -0.3)
            segs = [(t0, -1.5, 4), (-1.5, a, 1), (a, a + rng.uniform(0.9, 1.4), 0), (1.2, t1, 2)]
        pairs.append(_transient(rng, segs, t0, t1, int(rng.integers(300, 600))))
    return pairs


def _run(pairs, minimum_interval_length=0.3, fast=True, search="exhaustive", monkeypatch=None):
    if not fast:
        monkeypatch.setattr(pr_module._SubsetSearch, "_fast_path_ok", lambda self, n_kept, cols: False)
    pr = PatternRecognition()
    pr.output = [o.copy() for o, _ in pairs]
    pr.distance = [d.copy() for _, d in pairs]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pr.get_interval(minimum_interval_length, len(pairs) - 2, search=search)
    if not fast:
        monkeypatch.undo()
    log = re.sub(r"^time to recognize interval .*$", "", buf.getvalue(), flags=re.M)
    return pr, log


def _assert_same(a, b):
    (pa, la), (pb, lb) = a, b
    assert pa.pattern_recognized == pb.pattern_recognized
    pd.testing.assert_frame_equal(pa.stable_pattern_intervals, pb.stable_pattern_intervals, check_exact=True)
    assert pa.confidence.keys() == pb.confidence.keys()
    for k in pa.confidence:
        np.testing.assert_array_equal(pa.confidence[k], pb.confidence[k])
    assert la == lb


@pytest.mark.parametrize("seed,n_tr,n_off", [(0, 4, 0), (1, 5, 1), (2, 6, 2), (3, 7, 3), (4, 8, 8), (5, 6, 6)])
def test_vectorised_search_matches_original_loop(seed, n_tr, n_off, monkeypatch):
    pairs = _group(seed, n_tr, n_off)
    for minimum in (0.1, 0.3, 1.0):
        _assert_same(_run(pairs, minimum), _run(pairs, minimum, fast=False, monkeypatch=monkeypatch))


def test_minimum_length_equal_to_a_run_length(monkeypatch):
    # The pruning bound must never skip a subset whose run is exactly the minimum length
    pairs = _group(11, 5, 1)
    fast, _ = _run(pairs, 0.3)
    found = fast.stable_pattern_intervals["Radial"].to_numpy()
    exact = float(np.log10(found[1]) - np.log10(found[0]))
    for minimum in (exact, np.nextafter(exact, np.inf), np.nextafter(exact, -np.inf)):
        _assert_same(_run(pairs, minimum), _run(pairs, minimum, fast=False, monkeypatch=monkeypatch))


def test_unusual_input_uses_the_original_loop(monkeypatch):
    pairs = _group(21, 4, 0)
    odd = [(o.assign(Regime=o["Regime"].astype("Float64")), d) for o, d in pairs]
    _assert_same(_run(odd), _run(odd, fast=False, monkeypatch=monkeypatch))
    nan_time = [(o.assign(Time=o["Time"].where(o.index != 0)), d) for o, d in pairs]
    _assert_same(_run(nan_time), _run(nan_time, fast=False, monkeypatch=monkeypatch))


def test_large_group_with_no_pattern_is_fast():
    # 14 transients and no shared pattern: every one of the 16,000+ subsets is searched
    pairs = _group(31, 14, 14)
    t0 = time.perf_counter()
    pr, log = _run(pairs, 0.3)
    assert not pr.pattern_recognized
    assert "Drop number = 12" in log
    assert time.perf_counter() - t0 < 10


def test_greedy_search_is_opt_in():
    pairs = _group(41, 7, 2)
    default, _ = _run(pairs)
    greedy, _ = _run(pairs, search="greedy")
    assert default.pattern_recognized and greedy.pattern_recognized
    with pytest.raises(ValueError):
        _run(pairs, search="fastest")
