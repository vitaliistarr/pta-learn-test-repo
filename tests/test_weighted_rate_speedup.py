"""calculate_weighted_averaged_rate: binary-search selection must give exactly the original results.

``original_weighted_rate`` below is the function as published in pta-learn 1.1.0 (boolean mask per interval).
weighted_rate_validation/ runs the full comparison against the PyPI release; these tests keep the guarantee
in the regular test suite.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

from pta_learn.ti_workflow import calculate_weighted_averaged_rate

# the module (pta_learn.ti_workflow as an attribute is the ti_workflow function)
tw = importlib.import_module("pta_learn.ti_workflow")


def original_weighted_rate(rate_data, breakpoints, shutin_threshold=None, zero_q_frac=0.1):
    """
    Calculate the weighted averaged rate between breakpoints.

    Parameters:
    - rate_data: DataFrame with rate and timestamps.
    - breakpoints: DataFrame with breakpoints timestamps.
    - zero_q_frac: fraction of a characteristic rate (90% percentile) below which 
    the rate is set to zero  

    Returns:
    - A DataFrame with weighted averaged rates between breakpoints.
    """
    # Initialize the list to store the weighted averaged rates
    weighted_averaged_rates = []

    # Calculate the shut-in threshold
    if not shutin_threshold:
        shutin_threshold = zero_q_frac * rate_data['Rate'].abs().quantile(0.9)

    # Iterate over the breakpoints to calculate the weighted averaged rate
    for i in range(len(breakpoints) - 1):

        # Get the start and end timestamps
        start_time = breakpoints.iloc[i]['Timestamp']
        end_time = breakpoints.iloc[i + 1]['Timestamp']

        # Get the start and end times
        start = breakpoints.iloc[i]['Time']
        end = breakpoints.iloc[i + 1]['Time']

        # Selectthe  rate data based on the timestamps
        mask = (rate_data['Timestamp'] >= start_time) & (rate_data['Timestamp'] < end_time)
        interval_data = rate_data[mask]

        # Check if the interval_data is not empty
        if not interval_data.empty:

            timestamps = interval_data['Timestamp'].to_numpy()
            rates = interval_data['Rate'].to_numpy()

            # Calculate the time differences between consecutive timestamps
            time_diffs = np.diff(timestamps.astype('datetime64[s]').astype(float))
            first_time_diff = (timestamps[0] - start_time).total_seconds()
            last_time_diff = (end_time - timestamps[-1]).total_seconds()

            #  implementing weighted-averaging with in-between fill (vhv)
            #     ^  t1
            #  q1 |--o--|
            #     |     | t2
            #  q2 |     ---o---|
            #     |            |  t3
            #  q3 |            |---o-----|
            #     |            :         |
            #     |-----:------:---------|----->
            #     : dt1 :  dt2 :   dt3   :   time 
            #     :<--->:<---->:<------->:            
            # start_time               end_time   
            #  dt1 = (t1 - start_time) + (t2 - t1)/2
            #  dt2 = (t2 - t1)/2 + (t3 - t2)/2
            #  dt3 = (end_time - t3) + (t3 - t2)/2   
            #  weighted_average = (dt1*q1 + dt2*q2 + dt3*q3)/(dt1 + dt2 + dt3)

            # functions based on the above formula
            half_time_diffs = 0.5*time_diffs
            dt = np.concatenate(([first_time_diff], half_time_diffs)) + \
                 np.concatenate((half_time_diffs, [last_time_diff]))
            weighted_avg_rate = np.average(rates, weights=dt)
        else:
            weighted_avg_rate = 0

        # Check if the weighted average rate is below the shut-in threshold
        if abs(weighted_avg_rate) < shutin_threshold:
            weighted_avg_rate = 0

        # Append the results to the list
        weighted_averaged_rates.append({
            'Start Timestamp': start_time,
            'End Timestamp': end_time,
            'Start Time': start,
            'End Time': end,
            'Weighted Averaged Rate': weighted_avg_rate
        })

    # Convert the list to a DataFrame
    weighted_averaged_rates_df = pd.DataFrame(weighted_averaged_rates)
    
    return weighted_averaged_rates_df


def assert_identical(a, b):
    """Same columns, dtypes, index and bit-identical values, timestamps and cell types."""
    assert list(a.columns) == list(b.columns)
    assert list(a.dtypes) == list(b.dtypes)
    assert a.index.equals(b.index)
    for col in a.columns:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        assert [type(v) for v in x] == [type(v) for v in y], col
        if x.dtype.kind == "f":
            assert np.array_equal(x.view(np.int64), y.view(np.int64)), col
        else:
            assert all((pd.isna(u) and pd.isna(v)) or u == v for u, v in zip(x, y)), col


def rate_frame(hours, rates, t0="2031-07-07 14:41:50.3664", unit="ns"):
    ts = pd.Timestamp(t0) + pd.to_timedelta(np.asarray(hours, float) * 3600e9, unit="ns")
    return pd.DataFrame({"Timestamp": pd.Series(ts).astype(f"datetime64[{unit}]"), "Rate": rates,
                         "Time": np.asarray(hours, float)})


def breakpoints_frame(hours, t0="2031-07-07 14:41:50.3664"):
    ts = pd.Timestamp(t0) + pd.to_timedelta(np.asarray(hours, float) * 3600e9, unit="ns")
    return pd.DataFrame({"Time": np.asarray(hours, float), "Timestamp": pd.Series(ts).astype("datetime64[ns]"),
                         "label": ["multibp"] * len(hours)})


def step_history(seed=0, n=3000, n_bp=40):
    rng = np.random.default_rng(seed)
    hours = np.sort(rng.uniform(0, 500, n))
    rates = np.where(rng.random(n) < 0.3, 0.0, rng.choice([130.0, 250.0, 350.0], n)) + rng.normal(0, 1, n)
    bp = np.sort(np.r_[0.0, 500.0, rng.uniform(0, 500, n_bp - 2)])
    bp[1:5] = hours[[10, 20, 30, 40]]                      # some breakpoints exactly on samples
    return rate_frame(hours, rates), breakpoints_frame(np.sort(bp))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("kwargs", [{}, {"shutin_threshold": 1e-300}, {"zero_q_frac": 0.5}])
def test_matches_original(seed, kwargs):
    rate, bp = step_history(seed)
    assert tw._fast_interval_slices(rate, bp) is not None      # the binary-search path is used
    assert_identical(calculate_weighted_averaged_rate(rate, bp, **kwargs), original_weighted_rate(rate, bp, **kwargs))


def test_object_breakpoints_and_time_units():
    rate, bp = step_history(1)
    for r in (rate, rate.astype({"Timestamp": "datetime64[us]"}), rate.astype({"Timestamp": "datetime64[s]"})):
        for b in (bp, bp.astype(object)):
            assert_identical(calculate_weighted_averaged_rate(r, b), original_weighted_rate(r, b))


def test_edges_gaps_and_nat():
    rate = rate_frame([0, 1, 2, 2, 5, 6], [10.0, np.nan, 30.0, 40.0, np.inf, 60.0])
    bp = breakpoints_frame([-1, 0, 2, 2, 3, 4, 7, 9])
    bp.loc[5, "Timestamp"] = pd.NaT
    assert_identical(calculate_weighted_averaged_rate(rate, bp), original_weighted_rate(rate, bp))


@pytest.mark.parametrize("change", ["unsorted", "nat", "tz"])
def test_fallback_for_unusual_rate_data(change):
    rate, bp = step_history(2, n=300, n_bp=8)
    if change == "unsorted":
        rate = rate.iloc[::-1]
    elif change == "nat":
        rate.loc[5, "Timestamp"] = pd.NaT
    else:
        rate["Timestamp"] = rate["Timestamp"].dt.tz_localize("UTC")
        bp["Timestamp"] = bp["Timestamp"].dt.tz_localize("UTC")
    assert tw._fast_interval_slices(rate, bp) is None
    assert_identical(calculate_weighted_averaged_rate(rate, bp), original_weighted_rate(rate, bp))


def test_inputs_not_modified():
    rate, bp = step_history(3)
    r0, b0 = rate.copy(deep=True), bp.copy(deep=True)
    calculate_weighted_averaged_rate(rate, bp)
    pd.testing.assert_frame_equal(rate, r0)
    pd.testing.assert_frame_equal(bp, b0)
