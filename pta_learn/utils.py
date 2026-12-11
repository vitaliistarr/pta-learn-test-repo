import os
import numpy as np
import pandas as pd
from numba import jit

# Static methods
@jit(nopython=True, cache=True)
def get_window_frame_logic(window_number, time, window_step, window_length):
    len_time = len(time)
    last_time = time[-1]

    window_start = time[0] + window_step * (window_number - 1)
    window_end = window_start + window_length

    # Vectorized boundary detection
    i = np.searchsorted(time, window_start, side='right') - 1
    j = np.searchsorted(time[i:], window_end, side='right') + i

    # Handle edge case by checking against check_size
    check_size = last_time - window_step
    if j < len_time:
        last_in_window = time[j - 1]
    else:
        last_in_window = last_time

    if last_in_window > check_size:
        j = len_time

    return i, j, window_start, window_end

@jit(nopython=True, cache=True)
def slope_line(x, y, slope):

    # Calculate the means of x and y values
    x_mean = np.mean(x)
    y_mean = np.mean(y)

    b = y_mean - slope * x_mean
    y_synth = slope * x + b

    return y_synth


def round_timeindex(s):
    s = s.copy()
    s.index = s.index.round('s')
    return s


def series_to_aw_csv(s, paw='', filename=None, **kwargs):
    '''Saves series in the csv format that supports import into AW dataset:
    1. creates a header with a dictionary with metadata, like:
    "# {'well': 'W1', 'label': 'BHP', ...}"
    2. writes the data
    Parameters
    -----------
    s : pd.Series
        series with timeindex

    paw : str
        path to _aw folder

    filename : str
        should start with "_".
        default: "_well_label.csv"

    kwargs - str descriptors from _info.csv:
    * well (default: "DUMMY")
    * label (default: s.name)
    * long_label
    etc.
    '''
    kwargs['well'] = kwargs.get('well', 'DUMMY')
    kwargs['label'] = kwargs.get('label', s.name)
    if 'long_label' in kwargs:
        kwargs['long label'] = kwargs.pop('long_label')

    well, label = kwargs.get('well'), kwargs.get('label')
    if filename is None: filename = f'_{well}_{label}.csv'
    p = filename if paw == '' else f'{paw}/{filename}'

    with open(p, 'w') as f:
        f.write(f"# {kwargs}\n")

    if p[-4:] != '.csv': p += '.csv'
    s.to_csv(p, mode='a', header=False)
    print(f'"{p}" saved')


def fetch_vector_light(p, t1, t2):

    if not os.path.exists(p):
        print(f'File not found: {p}')
        return None

    if p[-3:] == 'pkl':
        s = pd.read_pickle(p)
    elif p[-3:] == 'csv':
        s = pd.read_csv(p) # tailor to the specific csv-format
    else:
        raise ValueError('Unknown format')

    if (t1 is not None) & (t2 is not None):
        s = s[t1:t2]
    elif (t1 is not None) & (t2 is None):
        s = s[t1:]
    elif (t1 is None) & (t2 is not None):
        s = s[:t2]
    else:
        pass

    return s

# ---------------------------------------------------------------------------
# Compiled kernels used by PTAClassifier (feature_extraction.py).
# They reproduce the former Python/NumPy loops operation by operation, so the
# results are bit-for-bit identical, but run in one compiled call.
# ---------------------------------------------------------------------------

@jit(nopython=True, cache=True)
def _pairwise_sum_block(a, start, n):
    """NumPy's pairwise-summation base case (n <= 128): 8 partial sums."""
    if n < 8:
        res = 0.0
        for k in range(n):
            res += a[start + k]
        return res
    r0 = a[start]
    r1 = a[start + 1]
    r2 = a[start + 2]
    r3 = a[start + 3]
    r4 = a[start + 4]
    r5 = a[start + 5]
    r6 = a[start + 6]
    r7 = a[start + 7]
    k = 8
    lim = n - (n % 8)
    while k < lim:
        r0 += a[start + k]
        r1 += a[start + k + 1]
        r2 += a[start + k + 2]
        r3 += a[start + k + 3]
        r4 += a[start + k + 4]
        r5 += a[start + k + 5]
        r6 += a[start + k + 6]
        r7 += a[start + k + 7]
        k += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while k < n:
        res += a[start + k]
        k += 1
    return res


@jit(nopython=True, cache=True)
def _pairwise_sum(a, start, n):
    """Sum of a[start:start + n] in the same order as NumPy's pairwise summation,
    so the result is bit-for-bit equal to np.sum on a contiguous row.

    NumPy splits n > 128 into halves (n2 = n // 2 rounded down to a multiple of 8)
    and adds the two partial sums. This is done here with an explicit stack instead
    of recursion, because numba's on-disk cache does not support recursive functions.
    """
    if n <= 128:
        return _pairwise_sum_block(a, start, n)
    # Each frame: start, length, state (0 = new, 1 = left pending, 2 = right pending), left value
    f_start = np.empty(64, dtype=np.int64)
    f_len = np.empty(64, dtype=np.int64)
    f_state = np.zeros(64, dtype=np.int64)
    f_left = np.zeros(64)
    top = 0
    f_start[0] = start
    f_len[0] = n
    f_state[0] = 0
    while True:
        m = f_len[top]
        if m <= 128:
            val = _pairwise_sum_block(a, f_start[top], m)
            top -= 1
            # Hand the value up until a parent still needs its right half
            while top >= 0:
                if f_state[top] == 1:
                    f_left[top] = val
                    f_state[top] = 2
                    n2 = f_len[top] // 2
                    n2 -= n2 % 8
                    top += 1
                    f_start[top] = f_start[top - 1] + n2
                    f_len[top] = f_len[top - 1] - n2
                    f_state[top] = 0
                    break
                else:
                    val = f_left[top] + val
                    top -= 1
            if top < 0:
                return val
        else:
            n2 = m // 2
            n2 -= n2 % 8
            f_state[top] = 1
            top += 1
            f_start[top] = f_start[top - 1]
            f_len[top] = n2
            f_state[top] = 0


@jit(nopython=True, cache=True)
def distance_calculation_kernel(number, slopes, time, pressure, window_step, window_length):
    """Normalised euclidean distance between each log-time window and each reference slope.

    Equivalent to the former per-window Python loop in PTAClassifier.distance_calculation_logic.
    Window n of the output uses window frame n + 1 (as before).
    """
    n_slopes = slopes.shape[0]
    dist = np.zeros((number, n_slopes))
    sq = np.empty(time.shape[0])
    for n in range(number):
        i, j, _, _ = get_window_frame_logic(n + 1, time, window_step, window_length)
        time_window = time[i:j]
        pressure_window = pressure[i:j]
        window_len = time_window.shape[0]
        for f in range(n_slopes):
            s_pressure = slope_line(time_window, pressure_window, slopes[f])
            for k in range(window_len):
                d = s_pressure[k] - pressure_window[k]
                sq[k] = d * d
            dist[n, f] = np.sqrt(_pairwise_sum(sq, 0, window_len)) / window_len
    return dist


@jit(nopython=True, cache=True)
def accumulate_windows_kernel(number, time, window_step, window_length, dist):
    """Count windows covering each point and sum their distances.

    Equivalent to the former loop over get_window_frame(n) + _process_window in
    PTAClassifier.regime_detection (window n uses window frame n, index range i <= index < j).
    """
    n_points = time.shape[0]
    n_slopes = dist.shape[1]
    regime_number = np.zeros((n_points, n_slopes))
    cum_distances = np.zeros((n_points, n_slopes))
    for n in range(number):
        i, j, _, _ = get_window_frame_logic(n, time, window_step, window_length)
        start = i if i > 0 else 0
        stop = j if j < n_points else n_points
        for index in range(start, stop):
            for f in range(n_slopes):
                regime_number[index, f] += 1
                cum_distances[index, f] += dist[n, f]
    return regime_number, cum_distances


_EPSILON = np.finfo(np.double).eps


@jit(nopython=True, cache=True)
def _spatial_median_2d(w0, w1, max_iter, tol):
    """Spatial (L1) median of 2D points (w0[k], w1[k]) by the modified Weiszfeld
    algorithm, following sklearn.linear_model._theil_sen._spatial_median."""
    n = w0.shape[0]
    tol2 = tol * tol
    m0 = np.mean(w0)
    m1 = np.mean(w1)
    for _ in range(max_iter):
        q0 = 0.0
        q1 = 0.0
        num0 = 0.0
        num1 = 0.0
        den = 0.0
        n_masked = 0
        for k in range(n):
            d0 = w0[k] - m0
            d1 = w1[k] - m1
            norm = np.sqrt(d0 * d0 + d1 * d1)
            if norm >= _EPSILON:
                n_masked += 1
                q0 += d0 / norm
                q1 += d1 / norm
                num0 += w0[k] / norm
                num1 += w1[k] / norm
                den += 1.0 / norm
        is_in = 1.0 if n_masked < n else 0.0
        quotient_norm = np.sqrt(q0 * q0 + q1 * q1)
        if quotient_norm > _EPSILON:
            nd0 = num0 / den
            nd1 = num1 / den
        else:
            nd0 = 1.0
            nd1 = 1.0
            quotient_norm = 1.0
        a = max(0.0, 1.0 - is_in / quotient_norm)
        b = min(1.0, is_in / quotient_norm)
        new0 = a * nd0 + b * m0
        new1 = a * nd1 + b * m1
        if (m0 - new0) ** 2 + (m1 - new1) ** 2 < tol2:
            return new0, new1
        m0 = new0
        m1 = new1
    return m0, m1


@jit(nopython=True, cache=True)
def theil_sen_rolling_slopes(t, p, window):
    """Absolute Theil-Sen slope of each rolling window t[i-window:i], i = window..len(t)-1.

    Same estimator as sklearn's TheilSenRegressor() with default settings for a
    single feature: line through every pair of points, then the spatial median
    of the (intercept, slope) pairs.
    """
    n_out = t.shape[0] - window
    out = np.empty(max(n_out, 0))
    n_pairs = window * (window - 1) // 2
    w0 = np.empty(n_pairs)
    w1 = np.empty(n_pairs)
    for o in range(n_out):
        s = o
        k = 0
        for a in range(window):
            for b in range(a + 1, window):
                x1 = t[s + a]
                x2 = t[s + b]
                y1 = p[s + a]
                y2 = p[s + b]
                if x2 != x1:
                    slope = (y2 - y1) / (x2 - x1)
                    w1[k] = slope
                    w0[k] = y1 - slope * x1
                else:
                    # Same x: minimum-norm least-squares solution of [1 x][c0 c1]' = y (2 equal rows)
                    ym = 0.5 * (y1 + y2)
                    denom = 1.0 + x1 * x1
                    w0[k] = ym / denom
                    w1[k] = ym * x1 / denom
                k += 1
        _, coef = _spatial_median_2d(w0, w1, 300, 1.0e-3)
        out[o] = abs(coef)
    return out
