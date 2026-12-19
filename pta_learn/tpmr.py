import warnings

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from kneebow.rotor import Rotor


# Rate cross-check (reliability fix 1).
# A shut-in whose pressure drop is smaller than the find_peaks prominence is missed, and the
# missing breakpoint merges it with its neighbour into one long interval. When rate data is
# available, every period where the rate is (near) zero should end in a pressure valley.
# The functions below find zero-rate periods that have no valley and add one, so each
# shut-in is detected and later validated on its own.

def estimate_pressure_noise(pressure):
    """
    Robust estimate of the pressure noise level (standard deviation of one reading).

    Uses the median absolute deviation (MAD) of the first differences, which ignores the
    slow pressure trend and the few large jumps at rate changes.

    Parameters:
    pressure (array-like): Pressure readings in time order.

    Returns:
    float: Estimated noise standard deviation (0.0 if it cannot be estimated).
    """
    d = np.diff(np.asarray(pressure, dtype=float))
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return 0.0
    mad = np.median(np.abs(d - np.median(d)))
    # 1.4826 turns a MAD into a standard deviation; /sqrt(2) because a difference
    # carries the noise of two readings.
    return float(1.4826 * mad / np.sqrt(2.0))


def find_zero_rate_periods(df_rate, shutin_threshold=None, zero_q_frac=0.1):
    """
    Find the periods where the rate is below the shut-in threshold.

    The threshold is the same one calculate_weighted_averaged_rate uses: `shutin_threshold`
    if given, otherwise `zero_q_frac` times the 90th percentile of the absolute rate.

    Parameters:
    df_rate (pd.DataFrame): Rate data from to_dataframe_rate ('Timestamp', 'Rate', 'Time').
    shutin_threshold (float, optional): Absolute rate below which the well counts as shut in.
    zero_q_frac (float): Fraction of the characteristic rate used when no threshold is given.

    Returns:
    pd.DataFrame: One row per period with 'start/timestamp' (first zero-rate sample) and
    'end/timestamp' (first non-zero sample after it, or the last sample if the record ends
    shut in).
    """
    columns = ['start/timestamp', 'end/timestamp']
    if df_rate is None or len(df_rate) == 0:
        return pd.DataFrame(columns=columns)
    rate = df_rate.sort_values('Timestamp')
    q = rate['Rate'].abs().to_numpy(dtype=float)
    ts = rate['Timestamp'].to_numpy()
    if not shutin_threshold:
        shutin_threshold = zero_q_frac * np.nanquantile(q, 0.9)
    zero = q < shutin_threshold
    if not zero.any():
        return pd.DataFrame(columns=columns)
    edges = np.diff(np.concatenate(([0], zero.astype(int), [0])))
    starts = np.where(edges == 1)[0]
    stops = np.where(edges == -1)[0]  # first index after each run
    end_idx = np.minimum(stops, len(ts) - 1)
    return pd.DataFrame({'start/timestamp': ts[starts], 'end/timestamp': ts[end_idx]})


def find_missed_valleys(df_bhp, df_rate, valley_points, prominence_value, shutin_threshold=None,
                        min_duration=1.0, tolerance=None, min_samples_apart=3):
    """
    Find shut-in ends (pressure valleys) that find_peaks missed but the rate data shows.

    A zero-rate period counts as missed when no detected valley lies between its start and
    its end (plus a tolerance), and the pressure really fell during it: by at least
    10 x the noise level and 10 % of the prominence. The added valley is the lowest pressure
    in that window. When the record ends shut in, the valley is placed `min_samples_apart`
    samples before the last reading, so that shut-in ends a few samples early.

    Parameters:
    df_bhp (pd.DataFrame): Pressure data from to_dataframe ('Timestamp', 'Pressure', 'Time').
    df_rate (pd.DataFrame): Rate data from to_dataframe_rate.
    valley_points (array-like): Row positions in df_bhp of the valleys already detected.
    prominence_value (float): Prominence used by find_peaks.
    shutin_threshold (float, optional): Rate threshold, see find_zero_rate_periods.
    min_duration (float): Shortest zero-rate period to check, in hours.
    tolerance (float, optional): Hours allowed between the end of the zero rate and the
        pressure valley (clock offsets). Default: max(1 h, 10 % of the period).
    min_samples_apart (int): An added valley must be at least this many samples from any
        other valley and from the ends of the record.

    Returns:
    np.ndarray: Sorted row positions in df_bhp of the valleys to add (may be empty).
    """
    periods = find_zero_rate_periods(df_rate, shutin_threshold)
    n = len(df_bhp)
    if periods.empty or n < 2 * min_samples_apart + 1:
        return np.array([], dtype=int)

    bhp_ts = df_bhp['Timestamp'].to_numpy()
    time = df_bhp['Time'].to_numpy(dtype=float)
    pressure = df_bhp['Pressure'].to_numpy(dtype=float)
    noise = estimate_pressure_noise(pressure)
    min_drop = max(10.0 * noise, 0.1 * float(prominence_value))

    valleys = sorted(int(v) for v in valley_points)
    added = []
    for start_ts, end_ts in zip(periods['start/timestamp'], periods['end/timestamp']):
        duration = (pd.Timestamp(end_ts) - pd.Timestamp(start_ts)).total_seconds() / 3600.0
        if duration < min_duration:
            continue
        tol = max(1.0, 0.1 * duration) if tolerance is None else float(tolerance)
        i0 = int(np.searchsorted(bhp_ts, np.datetime64(start_ts), side='left'))
        if i0 >= n:
            continue
        t_start = time[i0]
        t_end = t_start + duration
        window = np.where((time >= t_start) & (time <= t_end + tol))[0]
        if len(window) < 3:
            continue
        # Already explained by a detected valley?
        if any(window[0] <= v <= window[-1] for v in valleys):
            continue
        before = np.where((time >= t_start - tol) & (time <= t_start + tol))[0]
        drop = pressure[before].max() - pressure[window].min()
        if not np.isfinite(drop) or drop < min_drop:
            continue
        cand = int(window[np.argmin(pressure[window])])
        cand = min(max(cand, min_samples_apart), n - 1 - min_samples_apart)
        if any(abs(cand - v) < min_samples_apart for v in valleys):
            continue
        valleys.append(cand)
        valleys.sort()
        added.append(cand)

    return np.array(sorted(added), dtype=int)


# Functions inside TPMR
def correct_shutin_starts(df_bhp, df_rate, PTA_f, PTA_s, shutin_threshold=None, tolerance=None):
    """
    Move a shut-in start to where the rate actually went to zero.

    The top breakpoint is the pressure maximum (or elbow) between two valleys. After a rate
    step-down during injection that maximum can sit long before the shut-in, so the
    'shut-in' interval contains hours of injection, gets a non-zero weighted rate and is
    relabelled as flowing. When the zero-rate period that ends at the valley starts more than
    `tolerance` hours after the detected start, and the rate in between is not zero, the start
    is moved to the highest pressure between the last non-zero rate sample and `tolerance`
    after the zero-rate start.

    Parameters:
    df_bhp (pd.DataFrame): Pressure data from to_dataframe.
    df_rate (pd.DataFrame): Rate data from to_dataframe_rate.
    PTA_f (pd.DataFrame): Valleys (shut-in ends), label 'flowing'.
    PTA_s (pd.DataFrame): Tops (shut-in starts), label 'shutin', paired with PTA_f by row.
    shutin_threshold (float, optional): Rate threshold, see find_zero_rate_periods.
    tolerance (float, optional): Hours. Default: max(1 h, 10 % of the zero-rate period).

    Returns:
    tuple: (corrected PTA_s, number of starts moved)
    """
    periods = find_zero_rate_periods(df_rate, shutin_threshold)
    if periods.empty or PTA_s.empty or len(PTA_s) != len(PTA_f):
        return PTA_s, 0
    rate = df_rate.sort_values('Timestamp')
    q = rate['Rate'].abs().to_numpy(dtype=float)
    q_ts = rate['Timestamp'].to_numpy()
    thr = shutin_threshold if shutin_threshold else 0.1 * np.nanquantile(q, 0.9)

    bhp_ts = df_bhp['Timestamp'].to_numpy()
    time = df_bhp['Time'].to_numpy(dtype=float)
    pressure = df_bhp['Pressure'].to_numpy(dtype=float)
    z_start = periods['start/timestamp'].to_numpy().astype('datetime64[ns]')
    z_end = periods['end/timestamp'].to_numpy().astype('datetime64[ns]')

    PTA_s = PTA_s.copy()
    moved = 0
    for i in range(len(PTA_s)):
        s_ts = np.datetime64(pd.Timestamp(PTA_s['Timestamp'].iloc[i]), 'ns')
        v_ts = np.datetime64(pd.Timestamp(PTA_f['Timestamp'].iloc[i]), 'ns')
        # the zero-rate period that ends at this valley
        dur_h = (z_end - z_start) / np.timedelta64(1, 'h')
        tol_h = np.maximum(1.0, 0.1 * dur_h) if tolerance is None else np.full(len(dur_h), float(tolerance))
        tol = (tol_h * 3600e9).astype('timedelta64[ns]')
        k = np.where((z_start <= v_ts) & (v_ts <= z_end + tol) & (z_start > s_ts + tol))[0]
        if len(k) == 0:
            continue
        k = k[-1]
        # rate between the detected start and the zero-rate start must show injection
        between = (q_ts >= s_ts) & (q_ts < z_start[k])
        if not between.any() or np.mean(q[between] >= thr) < 0.5:
            continue
        # Search from the last non-zero rate sample before the zero-rate start (the true
        # stop lies between the two samples) to `tolerance` after it.
        prev = np.where(q_ts < z_start[k])[0]
        lo_ts = q_ts[prev[-1]] if len(prev) else z_start[k]
        lo = np.searchsorted(bhp_ts, lo_ts, side='left')
        hi = np.searchsorted(bhp_ts, min(z_start[k] + tol[k], v_ts), side='left')
        if hi - lo < 1:
            continue
        j = lo + int(np.argmax(pressure[lo:hi]))
        v_idx = np.searchsorted(bhp_ts, v_ts, side='left')
        if v_idx - j < 3:
            continue
        row = df_bhp.iloc[j].copy()
        for col in PTA_s.columns:
            if col in row.index:
                PTA_s.iat[i, PTA_s.columns.get_loc(col)] = row[col]
        moved += 1
    return PTA_s, moved


def detect_bottombp(df_bhp, prominence_value, extra_valley_points=None):
    """
    This function detects the bottom Breakpoints in a pressure data.
    
    Parameters:
    df_bhp (pd.DataFrame): The input data containing the necessary columns from to_dataframe.
    prominence_value (float): The prominence value to be used in the find_peaks function to identify valley points.
    extra_valley_points (array-like, optional): Row positions of further valleys to include
        (for example from find_missed_valleys).
    
    Returns:
    pd.DataFrame: A data frame containing the detected bottom BHPs with labels 'flowing'.
    """

    # Find the valley points using the find_peaks function with the inverted pressure values
    valley_points = find_peaks(-df_bhp['Pressure'].values, prominence=prominence_value)[0]
    if extra_valley_points is not None and len(extra_valley_points):
        valley_points = np.unique(np.concatenate([valley_points, np.asarray(extra_valley_points, dtype=int)]))
    
    # Create a new data frame 'PTA_f' with the valley points
    PTA_f = pd.DataFrame(df_bhp.iloc[valley_points, :])
    
    # Add a new column 'label' with the value 'flowing'
    PTA_f['label'] = 'flowing'
    
    # Reset the index of the 'PTA_f' data frame
    PTA_f.index = range(len(PTA_f))
    
    return PTA_f

def split_dataframe(df_bhp, PTA_f):
    """
    This function splits the df_bhp DataFrame based on every timestamp from PTA_f.Timestamp to the next timestamp.
    
    Parameters:
    df_bhp (pd.DataFrame): The input data frame containing the necessary columns from to_dataframe.
    PTA_f (pd.DataFrame): The data frame containing the bottom BHPs with labels 'flowing'.
    
    Returns:
    list: A list of DataFrames, each containing a segment of df_bhp between two consecutive points in PTA_f.Timestamp.
    """
    
    # Get the list of timestamp values from PTA_f
    timestamp_values = PTA_f['Timestamp'].values

    # add the start time of df_bhp to the beginning of the timestamp_values list
    timestamp_values = np.insert(timestamp_values, 0, df_bhp['Timestamp'].values[0])
    
    # Create a list to store the split DataFrames
    split_dataframes = []
    
    # Iterate over the timestamp values to get the start and end points for each segment
    for i in range(len(timestamp_values)-1):
        # Get the start and end timestamp values for the current segment
        start_timestamp = timestamp_values[i]
        end_timestamp = timestamp_values[i+1]
        
        # Create a mask to select the rows between the start and end timestamp values
        mask = (df_bhp['Timestamp'] >= start_timestamp) & (df_bhp['Timestamp'] < end_timestamp)
        
        # Select the rows between the start and end timestamp values and append the resulting DataFrame to the list
        segment_df = df_bhp[mask].copy()
        segment_df.reset_index(drop=True, inplace=True)
        split_dataframes.append(segment_df)
    
    return split_dataframes


def detect_topbp(split_dataframes):
    """
    Detect the top breakpoint in each segment in split_dataframes.
    
    Parameters:
    - split_dataframes (list[pd.DataFrame]): List of DataFrames each containing a segment of data.
    
    Returns:
    - pd.DataFrame: DataFrame containing detected top breakpoints with an additional 'label' column set to 'shutin'.
    """

    # Create an empty dataframe to store the top breakpoints
    PTA_s = pd.DataFrame()

    # Create an instance of the Rotor class
    rotor = Rotor()

    # Iterate over the split dataframes
    for df in split_dataframes:
        if not df.empty:

            # sort the data by Time in descending order
            df = df.sort_values(by=['Time'], ascending=False, ignore_index=True)
            # Find the index of the maximum pressure point
            max_pressure_idx = df['Pressure'].idxmax()
            
            # Get the data from time with maximum pressure to the end of the segment
            # Due to the Rotor, the data should be in descending order in Time
            # This is also due to your shape of data
            data = df.loc[:max_pressure_idx, ['Time', 'Pressure']].values

            # Apply the rotation using the Rotor class
            rotor.fit_rotate(data)

            # Get the elbow index
            elbow_index = rotor.get_elbow_index()

            # Judge if elbow_index is 0, means this is a typical segment and the max pressure is the top breakpoint
            if elbow_index == 0:
                # get the row with max_pressure_idx
                row = df.loc[max_pressure_idx]
                # use concat to add the row to top_bp
                PTA_s = pd.concat([PTA_s, row.to_frame().T])
            else:
                # get the row with elbow_index
                row = df.loc[elbow_index]
                # make another judge that the pressure value of elbow_index is 
                # larger than the average of maximum pressure and the last pressure in df
                # eventhough this is not used in good quality data,but it is useful for some extreme cases
                if row['Pressure'] > (df.loc[max_pressure_idx, 'Pressure'] + df.iloc[0, 1]) / 2:
                    # use concat to add the row to top_bp
                    PTA_s = pd.concat([PTA_s, row.to_frame().T])
                else:
                    # get the row with max_pressure_idx
                    row = df.loc[max_pressure_idx]
                    # use concat to add the row to top_bp
                    PTA_s = pd.concat([PTA_s, row.to_frame().T])
        else:
            continue
        # add a new column 'label' with the value 'shutin'
        PTA_s['label'] = 'shutin'
        # reset the index of the 'PTA_s' data frame
        PTA_s.index = range(len(PTA_s))

    return PTA_s     


def detect_PTA(df_bhp, PTA_f, PTA_s):
    """
    Combine the bottom and top breakpoints into a single DataFrame.

    Parameters:
    - df_bhp (pd.DataFrame): The input data frame containing the necessary columns from to_dataframe.
    - PTA_f (pd.DataFrame): The data frame containing the bottom BHPs with labels 'flowing'.
    - PTA_s (pd.DataFrame): The data frame containing the top BHPs with labels 'shutin'.

    Returns:
    - pd.DataFrame: DataFrame containing the detected points of start flowing and shut-in, sorted by time.
    """

    PTA = pd.concat([PTA_f, PTA_s])

    # Get the first row from df_bhp and add a new column 'label' with the value 'start'
    PTs = df_bhp.iloc[:1].copy()
    PTs['label'] = 'start'

    # Get the last row from df_bhp and add a new column 'label' with the value 'end'
    PTe = df_bhp.iloc[-1:].copy()
    PTe['label'] = 'end'

    # Concatenate PTs and PTe to PTA
    PTA = pd.concat([PTA, PTs, PTe])

    # Sort PTA by the "Time" column in ascending order
    PTA = PTA.sort_values("Time", ascending=True)

    # delete the rows with the same time
    PTA = PTA.drop_duplicates(subset='Timestamp', keep='first')
    # Reset the index of PTA
    PTA.reset_index(drop=True, inplace=True)

    return PTA


def detect_TI(PTA_f, PTA_s, interval):
    """
    Detect the shut-in periods based on the time interval.

    Parameters:
    - PTA_f (pd.DataFrame): The data frame containing the bottom BHPs with labels 'flowing'.
    - PTA_s (pd.DataFrame): The data frame containing the top BHPs with labels 'shutin'.
    - interval (float): The time interval in hours between start of shutin and end of shutin.

    Returns:
    - pd.DataFrame: DataFrame containing the detected shut-in periods with start and end times, sorted by time.
    """
    # Create an empty list to store the rows that satisfy the condition
    valid_rows = []

    # Calculate the duration between corresponding 'Time' values in PTA_f and PTA_s
    duration = PTA_f['Time'].values - PTA_s['Time'].values

    # Find the maximum duration
    max_duration = max(duration)

    # Check if the maximum duration is less than the interval
    if max_duration < interval:
        print("The interval is too big, the dataframe is empty")
        return pd.DataFrame()

    # Find the indices of the rows that satisfy the condition
    valid_indices = np.where(duration > interval)[0]

    # Add the valid rows from PTA_s and PTA_f to the valid_rows list
    for i in valid_indices:
        valid_rows.append(PTA_s.iloc[i])
        valid_rows.append(PTA_f.iloc[i])

    # Create a DataFrame from the valid_rows list
    TI = pd.DataFrame(valid_rows)

    # Sort the DataFrame by the 'Time' column in ascending order
    TI = TI.sort_values(by='Time', ascending=True)

    # Reset the index of the DataFrame
    TI.reset_index(drop=True, inplace=True)

    return TI

def detect_breakps(df_bhp, p = None, interval = None, df_rate = None, shutin_threshold = None,
                   rate_check_min_hours = 1.0):
    """
    Detects both the start and end points of shut-in transients in a given BHP DataFrame.

    Parameters
    ----------
    df_bhp : DataFrame
        The input Bottom Hole Pressure (BHP) DataFrame.
    p : float
        The pressure threshold (in units) for detecting shut-in breakpoints.
    interval : float
        The time interval in hours between start of shutin and end of shutin.
    df_rate : DataFrame, optional
        Rate data (from to_dataframe_rate). When given, zero-rate periods that the pressure
        peaks missed are added as shut-ins (see find_missed_valleys).
    shutin_threshold : float, optional
        Rate below which the well counts as shut in for that cross-check.
    rate_check_min_hours : float
        Shortest zero-rate period (hours) the cross-check looks at.

    Returns
    -------
    PTA : DataFrame
        The DataFrame containing the detected points of start flowing and shut-in, sorted by time.
    PTA_f : DataFrame
        The DataFrame containing the detected points of start flowing, sorted by time.
    PTA_s : DataFrame
        The DataFrame containing the detected points of start shut-in, sorted by time.
    TI : DataFrame
        The DataFrame containing the detected shut-in periods with start and end times, sorted by time.

    Notes
    -----
    - Ensure `df_bhp` contains a 'Time' column with time data.
    - The pressure threshold `p` is used in the `detect_bottombp` function to identify shut-in points based on a certain pressure criterion.
    """
# Set the default value for p if it is not provided, this is the rule of thumb from real data
    if p is None:
        p = (np.percentile(df_bhp['Pressure'], 90) - np.percentile(df_bhp['Pressure'], 5)) / 2

    if interval is None:
        interval = 50 if interval is None else interval
        
    # Cross-check against the rate: add shut-in ends that the prominence missed
    extra_valleys = None
    if df_rate is not None:
        found = find_peaks(-df_bhp['Pressure'].values, prominence=p)[0]
        extra_valleys = find_missed_valleys(df_bhp, df_rate, found, p,
                                            shutin_threshold=shutin_threshold,
                                            min_duration=rate_check_min_hours)
        if len(extra_valleys):
            warnings.warn(f'TPMR: the rate data shows {len(extra_valleys)} shut-in(s) that the pressure '
                          f'peaks (prominence {p:.3g}) missed; they were added at hours '
                          f'{", ".join(f"{t:.1f}" for t in df_bhp["Time"].values[extra_valleys])}.',
                          UserWarning, stacklevel=3)

    # Detect the bottom breakpoints
    PTA_f = detect_bottombp(df_bhp, p, extra_valley_points=extra_valleys)

    # if PTAs is empty, then make empty PTA, PTA_s, TI with the same column names as PTA_f
    if PTA_f.empty:
        PTA = pd.DataFrame(columns=PTA_f.columns)
        PTA_s = pd.DataFrame(columns=PTA_f.columns)
        TI = pd.DataFrame(columns=PTA_f.columns)

    else:
        # Split the df_bhp DataFrame into segments based on the bottom breakpoints
        split_dataframes = split_dataframe(df_bhp, PTA_f)
        # Detect the top breakpoints in each segment
        PTA_s = detect_topbp(split_dataframes)
        # Cross-check the shut-in starts against the rate
        if df_rate is not None:
            PTA_s, n_moved = correct_shutin_starts(df_bhp, df_rate, PTA_f, PTA_s,
                                                   shutin_threshold=shutin_threshold)
            if n_moved:
                warnings.warn(f'TPMR: moved {n_moved} shut-in start(s) to where the rate data shows the '
                              f'rate went to zero.', UserWarning, stacklevel=3)
        # Combine the bottom and top breakpoints into a single DataFrame
        PTA = detect_PTA(df_bhp, PTA_f, PTA_s)
        # Detect the shut-in periods based on the time interval
        TI = detect_TI(PTA_f, PTA_s, interval)

    return PTA,PTA_f, PTA_s, TI

def get_shutin_bps(PTA):
    """
    Returns: all detected shut-in transients without interval limitation
    """

    if PTA.empty:
        shutin_breakpoints = pd.DataFrame()
    
    else:
        # select row with shutin label
        PTA_shutin = PTA.loc[PTA['label'] == 'shutin']
        # select the column Time
        PTA_shutin_start = PTA_shutin[['Timestamp','Time']].reset_index(drop=True)

        # select row with flow label
        PTA_flow = PTA.loc[PTA['label'] == 'flowing']
        # select the column Time 
        PTA_flow_end = PTA_flow[['Timestamp','Time']].reset_index(drop=True)

        # make a new dataframe with the start and end times
        shutin_breakpoints = pd.DataFrame({'start/hr': PTA_shutin_start.Time, 'end/hr': PTA_flow_end.Time, 
                            'duration/hr': PTA_flow_end.Time - PTA_shutin_start.Time,
        'start/timestamp': PTA_shutin_start.Timestamp, 'end/timestamp': PTA_flow_end.Timestamp})

        # add each row a new column with the status of "shutin"
        shutin_breakpoints['status'] = 'shutin'

    return shutin_breakpoints

def get_shutin_intervals(TI):
    """
    Get the shut-in intervals from the shut-in periods longer than interval.
    """
    if TI.empty:
        shutin = pd.DataFrame()
    else:
        # Select rows with 'shutin' label and reset index
        TI_shutin = TI.loc[TI['label'] == 'shutin'].reset_index(drop=True)

        # Select rows with 'flowing' label and reset index
        TI_flow = TI.loc[TI['label'] == 'flowing'].reset_index(drop=True)

        # Create a new DataFrame with the start and end times of each shut-in period
        shutin = pd.DataFrame({
            'start/hr': TI_shutin.Time, 
            'end/hr': TI_flow.Time, 
            'duration/hr': TI_flow.Time - TI_shutin.Time,
            'start/timestamp': TI_shutin.Timestamp, 
            'end/timestamp': TI_flow.Timestamp
        })

        # Add a new column with the status 'shutin'
        shutin['status'] = 'shutin'

    return shutin

def TPMR(df_bhp, p: float, interval_shutin: float, df_rate=None, shutin_threshold=None):
    """
    Detect shut-in breakpoints and transients.

    This function performs three main tasks:
    1. Detects all shut-in breakpoints within the provided data.
    2. Identifies shut-in transients without interval limitations.
    3. Identifies shut-in transients that meet a specified interval limitation.

    Parameters:
    -----------
    df_bhp : DataFrame
        A pandas DataFrame containing bottom hole pressure (BHP) data, which is required for analysis.
    p : float
        A pressure threshold or parameter used in detecting shutin breakpoints. 
    interval_shutin : float
        A time or interval threshold used to filter shut-in breakpoints and transients.
    df_rate : DataFrame, optional
        Rate data. When given, shut-ins that the pressure peaks missed but the rate shows
        (rate below the shut-in threshold) are added. Without it TPMR works as before.
    shutin_threshold : float, optional
        Rate below which the well counts as shut in for that cross-check.

    Returns:
    --------
    shutin_bp_all : 
        All detected shut-in breakpoints.
    shutin_bp_interval : 
        Shut-in breakpoints that meet the specified interval limitation.
    shutin_transient_all : 
        All detected shut-in transients, regardless of the interval limitation.
    shutin_transient_interval : 
        Shut-in transients that meet the specified interval limitation.

    Notes:
    """
    
    # Detect the shut-in breakpoints
    shutin_bp_all, PTA_f, PTA_s, shutin_bp_interval = detect_breakps(df_bhp, p, interval_shutin,
                                                                      df_rate=df_rate,
                                                                      shutin_threshold=shutin_threshold)
    
    # Detect shut-in transients without interval limitation
    shutin_transient_all = get_shutin_bps(shutin_bp_all)

    # Get shut-in transients with interval limitation, which are often shown in plots
    shutin_transient_interval = get_shutin_intervals(shutin_bp_interval)
    
    return shutin_bp_all, shutin_bp_interval, shutin_transient_all, shutin_transient_interval
