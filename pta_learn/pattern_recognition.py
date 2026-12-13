import numpy as np
import pandas as pd
from itertools import combinations
from math import comb
import time as time_lib

# Heavy libraries load on first use (see _lazy.py); the names behave like the imports they replace.
from ._lazy import lazy_import as _lazy_import, track_figure as _track_figure
_lazy_import(globals(), "plt", "matplotlib.pyplot")
_lazy_import(globals(), "go", "plotly.graph_objs")
_lazy_import(globals(), "px", "plotly.express")
_lazy_import(globals(), "interp1d", "scipy.interpolate", "interp1d")
_lazy_import(globals(), "LinearRegression", "sklearn.linear_model", "LinearRegression")
_lazy_import(globals(), "Parallel", "joblib", "Parallel")
_lazy_import(globals(), "delayed", "joblib", "delayed")
_lazy_import(globals(), "effective_n_jobs", "joblib", "effective_n_jobs")

from .feature_extraction import Logtime_window, PTAClassifier


class PatternRecognition():
    """
        Create PatternRecognition class for multi-transient analysis.

        This class allows to perform multi-transient analysis and provides several methods for pattern recognition:
        1. Deterministic PTAClassifier model
        The current model is build on PTA_classifie feature extraction model and effectively uses predict_optimize()
        function to recognize stable patterns.

        Attributes
        --------
        regime_names: list
            List of regime names. Not defined by user.
        regime_color: list
            List of regime color for plotting. Not defined by user.
        pattern_color: list
            List of colors for detected stable patterns.
        stable_pattern_intervals: pd.DataFrame
            Table of recognized stable patterns.

        Methods
        --------
        fit():
            Fit the PatternRecognition object.
        detect_features():
            Use PTAClassifier.predict_optimize() function to process each pressure transient.
        combine_distances():
            Process the output distance array (from .predict_optimize() function).
        get_interval():
            Detect interval of a stable pattern
        compute_confidence():
            Convert the output distance array to a confidence in the recognized stable pattern interval.
        get_stable_pattern():
            Get and plot stable pattern.
        to_excel():
            Export results to excel.
    """
    def __init__(
            self
    ):
        self.regime_names = ['Radial', 'Linear-up', 'Linear-down', 'Boundary', 'WBS']
        self.regime_color = ['green', 'maroon', 'orange', 'navy', 'blue']
        self.pattern_color = {'Radial': 'olive', 'Linear-up': 'black', 'Linear-down': 'indigo'}
        self.stable_pattern_intervals = pd.DataFrame(index=['start', 'end', 'confidence'],
                                                     columns=['Radial', 'Linear-up', 'Linear-down'])

    def fit(self, dataframes):
        """
        Fit the classifier.

        This function fits the PatternRecognition object with data to analyze.

        Parameters
        --------
        dataframes: list
            A list of dataFrame objects with following columns: time, pressure, pressure derivative.
        """
        if isinstance(dataframes, list):
            self.data = dataframes
        else:
            raise TypeError(f'Expected format: list(pd.DataFrame, pd.DataFrame ...). '
                            f'Given format: {type(dataframes)}')

    def detect_features(self, adjust_filter=True, max_window_length=1, min_filter_value=-0.5, max_filter_value=0.5,
                        industry_chart=False, figsize = (10,5), deep_search=False, fast_search=False,
                        n_jobs=1):
        """
        Process each transient with PTAClassifier and predict flow regimes.

        This function effectively uses inbuilt PTAClassifier optimizated method to predict flow regimes in each
        pressure transient. The function creates 4 output PatternRecognition class attributes:
            1. output (results for each pressure transient)
            2. distance (underlying detected distances)
            3. figures (plots of each processed pressure transient)
            4. params (optimized hyperparameters for each pressure transient)

        Parameters
        --------
        adjust_filter: boolean
            If True, calls adjust_filter function, which performs additional search for filter value with a shorter window length.
        max_window_length: float
            Higher boundary for window length. Sets a reasonable optimization range.
        min_filter_value: float
            Lower boundary for filter value parameter. Sets a reasonable optimization range.
        max_filter_value: float
            Higher boundary for filter value parameter. Sets a reasonable optimization range.
        deep_search: boolean
            If True performs a deeper search for optimal filter value and window length parameters of PTAClassifier.
        fast_search: boolean
            If True, PTAClassifier uses the faster parameter search (see PTAClassifier.bayesian_optimization).
            Results can differ from the default only for transients whose random starting points are all
            fragmented (flat objective). Default False.
        n_jobs: int
            Number of processes used to optimize transients in parallel (joblib convention, -1 = all CPU cores).
            Default 1 processes transients one after another. Results are identical for any n_jobs.
        """
        self.output = []
        self.distance = []
        self.params = []
        self.figures = []

        optimize_kwargs = dict(adjust_filter=adjust_filter,
                               max_window_length=max_window_length,
                               min_filter_value=min_filter_value,
                               max_filter_value=max_filter_value,
                               deep_search=deep_search,
                               fast_search=fast_search)

        if n_jobs is None or n_jobs == 1 or len(self.data) < 2 or effective_n_jobs(n_jobs) == 1:
            clf = PTAClassifier()
            for d in self.data:
                clf.fit(d.values)
                result, dist, res = clf.predict_optimize(**optimize_kwargs)
                fig = clf.plot(industry_chart=industry_chart, figsize=figsize)
                self.figures.append(fig)
                self.output.append(result)
                self.distance.append(dist)
                self.params.append(clf.get_params())
            return

        # Parallel path. The sequential loop above reuses one PTAClassifier, and the only state that carries
        # over from one transient to the next is the data smoothing window (dsw), which data_smoothing()
        # permanently lowers to 5 on short series. Each transient is therefore run in parallel assuming the
        # dsw it would start with, and transients whose assumed starting dsw turns out wrong are re-run,
        # so the results are identical to the sequential loop.
        values = [d.values for d in self.data]
        n = len(values)
        start_dsw = [PTAClassifier().dsw] * n
        runs = Parallel(n_jobs=n_jobs)(delayed(_optimize_transient)(v, dsw, optimize_kwargs)
                                       for v, dsw in zip(values, start_dsw))
        while True:
            # Walk the chain: transient k starts with the dsw transient k-1 ended with
            expected = PTAClassifier().dsw
            mismatch = None
            for k in range(n):
                if start_dsw[k] != expected:
                    mismatch = k
                    break
                expected = runs[k].dsw
            if mismatch is None:
                break
            # Re-run from the first mismatch on with the dsw those transients really start with
            if n - mismatch == 1:       # one transient left: no need for worker processes
                redo = [_optimize_transient(values[mismatch], expected, optimize_kwargs)]
            else:
                redo = Parallel(n_jobs=n_jobs)(delayed(_optimize_transient)(values[k], expected, optimize_kwargs)
                                               for k in range(mismatch, n))
            for k, clf in zip(range(mismatch, n), redo):
                start_dsw[k] = expected
                runs[k] = clf

        for clf in runs:
            fig = clf.plot(industry_chart=industry_chart, figsize=figsize)
            self.figures.append(fig)
            self.output.append(clf.output_data)
            self.distance.append(clf.distance_data)
            self.params.append(clf.get_params())

    def combine_distances(self):
        """
        Process distance output from PTAClassifier.

        This function combines reference slopes distances calculated by PTAClassifier for each flow regime.
        As a result this function creates combined_dist attribute in PatternRecognition object.
        """
        def find_two_lowest_values(arr):
            min1 = np.inf
            min2 = np.inf
            index1 = None
            index2 = None
            for i, num in enumerate(arr):
                if num < min1:
                    min2 = min1
                    index2 = index1
                    min1 = num
                    index1 = i
                elif num < min2:
                    min2 = num
                    index2 = i

            return min1, min2, index1, index2

        self.combined_dist = []

        for dist in self.distance:
            combined_dist = np.full((dist.shape[0], 3), np.inf)
            for i, d in enumerate(dist.values):
                min1, min2, index1, index2 = find_two_lowest_values(d)

                if index1 in [0]:
                    combined_dist[i, 0] = min1
                elif index1 in [1, 2]:
                    combined_dist[i, 1] = min1
                elif index1 in [3, 4]:
                    combined_dist[i, 2] = min1

                if index2 in [0]:
                    combined_dist[i, 0] = min2
                elif index2 in [1, 2]:
                    combined_dist[i, 1] = min2
                elif index2 in [3, 4]:
                    combined_dist[i, 2] = min2

            self.combined_dist.append(combined_dist)

    def get_interval(self, minimum_interval_length = 0.3, max_number_of_transients_to_drop = 2, search='exhaustive'):
        """
        Detect and get stable pattern intervals for each flow regime.

        This function analyzes results of PTAClassifier by resampling and cross-checking detected regimes.
        Stable pattern is detected if all the input transients contain the same regime at the resampled time.
        Stable patterns shorter than minimum_interval_length are filtered out.
        The function takes the longest stable pattern for each type of flow regime (Radial, Linear-up, Linear-down).
        Confidence in a detected stable pattern interval is calculated by Bayesian inference of all interval likelihoods
        from each pressure transient.
        As a result, the function compiles stable_pattern_intervals and confidence attributes of PatternRecognition
        object.

        Parameters
        --------
        minimum_interval_length: float
            Minimum logarithmic time duration of stable pattern to detect.
        max_number_of_transients_to_drop: int
            Largest number of transients left out of the comparison before giving up.
        search: str
            'exhaustive' (default) tries every subset of transients at each number of transients left out, as
            pta-learn always has; the subsets are scored together with NumPy, with the same results.
            'greedy' (opt-in) leaves out one more transient at a time: at each level it tries removing each
            transient of the subset kept at the previous level and keeps the one with the longest common
            regime run. It tries about N^2 / 2 subsets instead of 2^N, but can find a different pattern, find
            it after leaving out more transients, or miss it.

        See also:
        --------
        combine_distances: process output distance object from PTAClassifier.
        compute_confidence: convert underlying feature similarities into a certain confidence/likelihood.
        """
        if search not in ('exhaustive', 'greedy'):
            raise ValueError(f"search must be 'exhaustive' or 'greedy', got {search!r}")
        self.combine_distances()
        self.confidence = dict()
        self.pattern_recognized = False
        self.exit_cycle = False
        num_of_transients_to_drop = 0
        t = time_lib.time()
        subsets = _SubsetSearch(self.output)
        regime_columns = list(self.stable_pattern_intervals.columns)
        # Find max pattern duration for each regime. Stores data in NxR matrix: N-iteration, R-regime
        while not self.exit_cycle:

            print(f'Drop number = {num_of_transients_to_drop}')
            max_durations, start_end, detected = subsets.search_level(num_of_transients_to_drop, regime_columns,
                                                                      minimum_interval_length, search)
            for i, r, duration in detected:
                print(f'Stable pattern {(i, r)} detected, duration: {duration}')
            if detected:
                self.pattern_recognized = True
                self.exit_cycle = True

            if self.pattern_recognized:
                print(f'Pattern recognized, max_durations array {max_durations}')
                for i, r in enumerate(self.stable_pattern_intervals.columns):
                    if max(max_durations[:,i]) > 0: # Proceed with detected regimes
                        iter_num = np.argmax(max_durations[:,i]) # Take interation with longest pattern duration
                        start_detected = start_end[iter_num, i, 0]
                        end_detected = start_end[iter_num, i, 1]
                        conf = self.compute_confidence(regime_number=i, start_time=start_detected, end_time=end_detected)
                        self.stable_pattern_intervals[r] = np.array([start_detected, end_detected, np.prod(conf)])
                        self.confidence[r] = conf

            elif not self.pattern_recognized:
                if num_of_transients_to_drop < max_number_of_transients_to_drop:
                    num_of_transients_to_drop += 1
                else:
                    print(f'Stable pattern was not detected: min_pattern {minimum_interval_length} logtime; max_transients_to_drop {max_number_of_transients_to_drop}.')
                    self.exit_cycle = True

        print(f'time to recognize interval {time_lib.time() - t}')

    def correlation_analysis(self, corr_coef, filenames):

        self.correlation_thresholds = np.round(np.linspace(corr_coef, 1, 5), 2)
        self.correlation_thresholds[-1] = 0.99
        starts = np.zeros(shape=len(self.correlation_thresholds)).astype('int') #Start window indices
        ends = np.zeros(shape=len(self.correlation_thresholds)).astype('int')   #End window indices
        self.lines = np.zeros(shape=(len(self.correlation_thresholds), 2)).astype('int')
        self.corr_window_found = np.array([False]*len(self.correlation_thresholds))

        # Function returns window indices with the highest average correlation. End window index is included
        def get_correlated_interval(data, threshold):
            current_region_start = None
            current_region_end = None
            highest_avg_corr = 0
            for window_number, correlation_coefficient in enumerate(data):
                if correlation_coefficient > threshold:
                    if current_region_start is None:
                        current_region_start = window_number
                    current_region_end = window_number
                else:
                    if current_region_start is not None:
                        if np.average(data[current_region_start:current_region_end+1]) > highest_avg_corr:
                            highest_corr_region_start = current_region_start
                            highest_corr_region_end = current_region_end
                            highest_avg_corr = np.average(data[highest_corr_region_start:highest_corr_region_end+1])
                        current_region_start = None
                        current_region_end = None
            # Check one last time after the loop
            if current_region_start is not None:
                if np.average(data[current_region_start:current_region_end+1]) > highest_avg_corr:
                    highest_corr_region_start = current_region_start
                    highest_corr_region_end = current_region_end
                    highest_avg_corr = np.average(data[highest_corr_region_start:highest_corr_region_end+1])

            if highest_avg_corr > 0:
                return highest_corr_region_start, highest_corr_region_end, True
            else:
                return 0, 0, False

        # Get max min time values for resampling
        t_min = max([d.iloc[:,0].values[0] for d in self.data])
        t_max = min([d.iloc[:,0].values[-1] for d in self.data])
        self.resampled_corr_data = pd.DataFrame()

        # Resampled data before computing correlation
        self.resampled_corr_data['Time'] = np.log10(np.logspace(np.log10(t_min), np.log10(t_max), num=500))
        for i,data in enumerate(self.data):
            log_time = np.log10(data.iloc[:,0].values)
            log_time = np.nan_to_num(log_time, nan=0)
            log_pressure_deriv = np.log10(data.iloc[:,2].values)
            log_pressure_deriv = np.nan_to_num(log_pressure_deriv, nan=0)
            f = interp1d(log_time, log_pressure_deriv, kind='linear', fill_value="extrapolate")
            self.resampled_corr_data[filenames[i]] = f(self.resampled_corr_data['Time'].values)

        # Run logtime window
        ltw = Logtime_window(time=self.resampled_corr_data['Time'].values,
                             pressure=self.resampled_corr_data.iloc[:, 1].values,
                             window_length=0.5,
                             window_step=0.02)
        number = ltw.number_of_windows()
        corr = np.zeros(number)
        data_point_start_indices = np.zeros(number) # Data point indices of each window
        data_point_end_indices = np.zeros(number)
        for n in range(number):
            i, j, _, _, x, y = ltw.get_window_frame(n)
            corr[n] = abs(self.resampled_corr_data.iloc[i:j, 1:].corr()).min().min()
            data_point_start_indices[n] = i
            data_point_end_indices[n] = j
        data_point_start_indices = data_point_start_indices.astype('int')
        data_point_end_indices = data_point_end_indices.astype('int')

        # Get start and end indices of correlation thresholds
        for i, ct in enumerate(self.correlation_thresholds):
            if i == 0:
                # find start end window in the initial correlation array data
                starts[i], ends[i], self.corr_window_found[i] = get_correlated_interval(corr, threshold=ct)
            else:
                # find higher correlation inside previously identified window (if identified before)
                if self.corr_window_found[i-1]:
                    s, e, self.corr_window_found[i] = get_correlated_interval(corr[starts[i - 1]:ends[i - 1] + 1], threshold=ct)
                    starts[i], ends[i] = starts[i - 1] + s, starts[i - 1] + e

        # Take periods where correlation window is detected
        starts = starts[self.corr_window_found]
        ends = ends[self.corr_window_found]
        self.lines = self.lines[self.corr_window_found]
        self.correlation_thresholds = self.correlation_thresholds[self.corr_window_found]
        for i in range(len(self.lines)):
            self.lines[i] = [data_point_start_indices[starts[i]], data_point_end_indices[ends[i]]]
        self.lines[:,1] -= 1 # Subtract last indices by 1

        # Define the regime
        if self.corr_window_found.any():
            beta = []
            x = self.resampled_corr_data.Time.values[self.lines[0][0]:self.lines[0][1]]
            for i in range(1,len(self.data)+1):
                y = self.resampled_corr_data.iloc[:,i].values[self.lines[0][0]:self.lines[0][1]]
                lr_reg = LinearRegression().fit(x.reshape(-1, 1), y.reshape(-1, 1))
                beta.append(lr_reg.coef_[0][0])
            if -0.1 <= np.average(beta) <= 0.1:
                self.corr_defined_regime = 'Radial'
            elif 0.1 < np.average(beta) < 0.8:
                self.corr_defined_regime = 'Linear-up'
            elif -0.8 < np.average(beta) < -0.1:
                self.corr_defined_regime = 'Linear-down'
            else:
                self.corr_defined_regime = 'Not defined'

    def compute_confidence(self, regime_number, start_time, end_time, confidence_type = 'feature_based'):
        """
        Calculate confidence in a detected stable pattern.

        This function converts underlying similarity between data and reference slopes into a likelihood of a flow
        regime being in the selected interval.

        Parameters
        --------
        regime_number: float
            Numeric value of regime (0 - Radial, 1 - Linear-up, 2 - Linear-down, 3 - Boundary, 4 - WBS).
        start_time: float
            Logarithmic start time value.
        end_time: float
            Logarithmic end time value.

        Returns
        --------
        confidence: np.array
            1dim array of regime likelihoods in each pressure transient.
        """
        confidence = np.ones(shape=len(self.output))

        if confidence_type == 'feature_based':
            for i, result in enumerate(self.output):
                total_time = np.log10(end_time) - np.log10(start_time)
                regime_time_array = result.query(f'Regime == {regime_number} & Time >= {start_time} & Time <= {end_time}')['Time'].values.ravel()
                if len(regime_time_array) > 1:
                    regime_time = np.log10(regime_time_array[-1]) - np.log10(regime_time_array[0])
                else:
                    regime_time = 0
                confidence[i] = regime_time/total_time

        elif confidence_type == 'distance_based':
            for i,combined_dist in enumerate(self.combined_dist):
                cd = 1 / combined_dist
                row_sums = cd.sum(axis=1)
                probability = cd / row_sums[:, np.newaxis]
                time = self.output[i].loc[(self.output[i]['Regime'] != 3) & (self.output[i]['Regime'] != 4), ['Time']].values.ravel()
                confidence[i] = probability[:,regime_number][(time >= start_time) & (time <= end_time)].mean()

        return confidence

    def get_stable_pattern(self, minimum_interval_length = 0.3, figsize=(10,5), search='exhaustive'):
        """
        Get deterministic pattern recognition results.

        This function calls get_interval() method, plot and output results of the analysis.

        Parameters
        --------
        minimum_interval_length: float
            Minimum logarithmic time duration of stable pattern to detect.
        search: str
            'exhaustive' (default) or 'greedy' (opt-in, faster for many transients, can change results);
            see get_interval.

        Returns
        --------
        pattern_recognition_plot: matplotlib.pyplot.figure
            Pattern recognition plot.
        """
        # If not found, recursively eliminate till 2 trnasients are left
        self.get_interval(minimum_interval_length = minimum_interval_length,
                          max_number_of_transients_to_drop = len(self.output)-2, search=search)

        regime = np.array([])
        time = np.array([])
        pressure_derivative = np.array([])

        for result in self.output:
            regime = np.concatenate((regime, result.Regime.values))
            time = np.concatenate((time, result.Log_time.values))
            pressure_derivative = np.concatenate((pressure_derivative, result.Log_pressure_derivative.values))

        self.pattern_recognition_plot = plt.figure(figsize=figsize)
        regime = regime.astype('int')
        for r in np.unique(regime):
            plt.scatter(time[regime == r], pressure_derivative[regime == r], c=self.regime_color[r], label=self.regime_names[r])

        # All patterns in one plot
        if self.pattern_recognized:
            for i,regime in enumerate(self.stable_pattern_intervals.columns):
                if not np.any(self.stable_pattern_intervals[regime].isna().values):
                    start = np.log10(self.stable_pattern_intervals[regime].values[0])
                    end = np.log10(self.stable_pattern_intervals[regime].values[1])
                    conf = self.stable_pattern_intervals[regime].values[2]
                    plt.plot([start, start], [min(pressure_derivative), max(pressure_derivative)],
                             label=f'{self.regime_names[i]} stable pattern',
                             color=self.pattern_color[regime], linewidth=3)
                    plt.plot([end, end], [min(pressure_derivative), max(pressure_derivative)],
                             color=self.pattern_color[regime], linewidth=3)
                    print(f'{regime} stable pattern was found at [{np.round(start,2)}, {np.round(end,2)}] '
                          f'log time range with a confidence of {np.round(conf,2)}.')
        else:
            print('Stable pattern was not recognized.')

        plt.title(f'Pattern recognition plot')
        plt.xlabel('Log Time'), plt.ylabel('Log Derivative')
        plt.grid(); plt.legend()

        return _track_figure(self.pattern_recognition_plot)

    def get_correlation_plot(self):

        self.data_for_plotting = 10**self.resampled_corr_data
        def create_colormap(N):
            colors = px.colors.sequential.Viridis
            # Interpolate the color scale to get N colors
            if N == 1:
                interpolated_colors = [colors[-1]]
            else:
                interpolated_colors = [colors[i * (len(colors) - 1) // (N - 1)] for i in range(N)]
            return interpolated_colors

        # Plot the data curve
        fig = go.Figure()
        min_y = self.data_for_plotting.iloc[:,1:].min().min()
        max_y = self.data_for_plotting.iloc[:,1:].max().max()
        for column in self.data_for_plotting.columns[1:]:
            fig.add_trace(go.Scatter(x=self.data_for_plotting.Time, y=self.data_for_plotting[column],
                                     mode='markers', name=column, legendgroup='Data'))
        # custom color map
        custom_colors = create_colormap(len(self.correlation_thresholds))

        # Fill the regions between the vertical lines with colors
        fig.add_shape(
            go.layout.Shape(type="rect", x0=self.data_for_plotting.Time[self.lines[-1][0]],
                            x1=self.data_for_plotting.Time[self.lines[-1][1]], y0=min_y, y1=max_y,
                            fillcolor=custom_colors[-1], opacity=0.5,
                            name=f'Corr. coef = {self.correlation_thresholds[-1]}'))
        left_x = self.lines[:, 0]
        right_x = self.lines[:, 1]
        for i in range(len(left_x) - 1):
            fig.add_shape(
                go.layout.Shape(type="rect", x0=self.data_for_plotting.Time[left_x[i]],
                                x1=self.data_for_plotting.Time[left_x[i + 1]], y0=min_y, y1=max_y,
                                fillcolor=custom_colors[i], opacity=0.5,
                                name=f'Corr. coef = {self.correlation_thresholds[i]}'))
            fig.add_shape(
                go.layout.Shape(type="rect", x0=self.data_for_plotting.Time[right_x[i + 1]],
                                x1=self.data_for_plotting.Time[right_x[i]], y0=min_y, y1=max_y,
                                fillcolor=custom_colors[i], opacity=0.5))
        for i, correlation_threshold in enumerate(self.correlation_thresholds):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(color=custom_colors[i]),
                                     name=f'Corr. coef = {correlation_threshold}', legendgroup=f'Stable pattern'))
        fig.update_xaxes(title_text='Time, hr', type='log')
        fig.update_yaxes(title_text='Pressure derivative, psi', type='log')

        return fig

    def to_excel(self, name, grouped_by_regime=False):
        """
        Export results to Excel format.

        This function exports self.output_data attribute to the excel format

        Parameters
        --------
        name: str
            Name of the file, without the format extension.
        """
        with pd.ExcelWriter(f'{name}.xlsx', engine='openpyxl') as writer:
            if grouped_by_regime:
                for i, r in enumerate(self.regime_names):
                    regime = pd.DataFrame()
                    for result in self.output:
                        detected_regime = result[result['Regime'] == i]
                        regime = pd.concat([regime, detected_regime], axis=0)
                    regime.to_excel(writer, sheet_name=f'{r}')
            else:
                for i,result in enumerate(self.output):
                    result.to_excel(writer, sheet_name=f'Transient_{i+1}')
                if self.pattern_recognized:
                    self.stable_pattern_intervals.to_excel(writer, sheet_name='Stable pattern interval')


def _optimize_transient(values, dsw, optimize_kwargs):
    """Fit and optimize one transient in a worker process (used by detect_features with n_jobs != 1)."""
    clf = PTAClassifier()
    clf.dsw = dsw
    clf.fit(values)
    clf.predict_optimize(**optimize_kwargs)
    return clf


_GRID_POINTS = 500           # resampling points per subset of transients (as in get_interval)
_CHUNK_ELEMENTS = 1 << 24    # bound on the temporary (subsets x transients x packed bits) array
_POPCOUNT = np.array([bin(b).count('1') for b in range(256)], dtype=np.int64)


class _SubsetSearch:
    """Exhaustive stable-pattern search of PatternRecognition.get_interval, scored with NumPy.

    get_interval tries every subset of the transients that leaves out `k` of them, resamples each kept
    transient's regime labels on a log-time grid that spans the kept transients' common time range, and looks
    for the longest run of grid points where every kept transient has the same regime. This class gives the
    same per-subset results in one pass per level:

    * every subset whose common range starts and ends at the same times shares one grid, and there are at most
      N^2 distinct grids, so each transient is interpolated once per grid (the same interp1d call get_interval
      makes, so the labels are bit-for-bit the same);
    * "all kept transients have regime r at this grid point" is a bitwise AND of packed boolean rows;
    * runs, durations and the first longest run are taken with array operations, from log10 values computed
      with the same scalar np.log10 calls get_interval makes.

    Inputs the fast path does not cover (non-float64 time, non-numeric regimes, non-finite or non-positive time
    limits, a level that keeps no transient, another number of regime columns) go through `_reference_level`,
    which is get_interval's original loop.
    """

    def __init__(self, outputs):
        self.outputs = outputs
        self.n = len(outputs)
        self._limits = None
        self._interp = {}
        self._grids = {}
        self._greedy_parent = None

    # -- original loop -------------------------------------------------------------------------------
    def _reference_subsets(self, kept, regime_columns, minimum_interval_length):
        """get_interval's original loop over the given subsets (lists of kept transient indices)."""
        def extract_true_intervals(arr):
            intervals = []
            start = None
            for i, value in enumerate(arr):
                if value and start is None:
                    start = i
                elif not value and start is not None:
                    intervals.append((start, i - 1))
                    start = None
            if start is not None:
                intervals.append((start, len(arr) - 1))
            return intervals

        def detect_patterns(data, regime):
            detected_patterns = np.array([False] * len(data), dtype=bool)
            for i, row in enumerate(data.values):
                if all(x == regime for x in row):
                    detected_patterns[i] = True
            return detected_patterns

        variation_of_selected_transients = [[self.outputs[i] for i in subset] for subset in kept]
        max_durations = np.zeros(shape=(len(variation_of_selected_transients), 3))
        start_end = np.zeros(shape=(len(variation_of_selected_transients), 3, 2))
        detected = []
        for iteration, selected_transients in enumerate(variation_of_selected_transients):
            t_min = max([result['Time'].values[0] for result in selected_transients])
            t_max = min([result['Time'].values[-1] for result in selected_transients])
            time = np.logspace(np.log10(t_min), np.log10(t_max), num=_GRID_POINTS)
            resampled_results = pd.DataFrame()
            for t_num, result in enumerate(selected_transients):
                synth_regime_func = interp1d(result['Time'].values, result['Regime'].values, kind='linear',
                                             fill_value='extrapolate')
                resampled_results[f'Transient_{t_num + 1}'] = synth_regime_func(time)
            for i, r in enumerate(regime_columns):
                detected_patterns = detect_patterns(resampled_results, i)
                if np.any(detected_patterns):
                    true_intervals = extract_true_intervals(detected_patterns)
                    durations = []
                    for true_interval in true_intervals:
                        duration = np.log10(time[true_interval[1]]) - np.log10(time[true_interval[0]])
                        durations.append(duration)
                    start = time[true_intervals[np.argmax(durations)][0]]
                    end = time[true_intervals[np.argmax(durations)][1]]
                    if abs(np.log10(end) - np.log10(start)) >= minimum_interval_length:
                        detected.append((iteration, i, r, max(durations)))
                        max_durations[iteration, i] = max(durations)
                        start_end[iteration, i] = np.array([start, end])
        return max_durations, start_end, detected

    # -- fast path -----------------------------------------------------------------------------------
    def _time_limits(self):
        """First and last time of every transient, read as get_interval reads them (raises the same errors)."""
        if self._limits is None:
            first = [result['Time'].values[0] for result in self.outputs]
            last = [result['Time'].values[-1] for result in self.outputs]
            self._limits = (first, last)
        return self._limits

    def _fast_path_ok(self, n_kept, regime_columns):
        """True when the fast path reproduces get_interval exactly; any doubt sends the level to the original loop,
        which then raises whatever the original raises."""
        if len(regime_columns) != 3 or n_kept < 1:
            return False
        try:
            for result in self.outputs:
                t, r = result['Time'], result['Regime']
                if not isinstance(t, pd.Series) or not isinstance(r, pd.Series):
                    return False
                if not isinstance(t.dtype, np.dtype) or t.dtype != np.float64:
                    return False
                if not isinstance(r.dtype, np.dtype) or r.dtype.kind not in 'iuf':
                    return False
            first, last = self._time_limits()
            lim = np.array(first + last, dtype=np.float64)
        except Exception:
            return False
        return bool(np.all(np.isfinite(lim)) and np.all(lim > 0))

    def _interpolator(self, i):
        f = self._interp.get(i)
        if f is None:
            result = self.outputs[i]
            f = interp1d(result['Time'].values, result['Regime'].values, kind='linear', fill_value='extrapolate')
            self._interp[i] = f
        return f

    def _grid(self, lo, hi):
        """Grid for the subsets whose common range is [first[lo], last[hi]]: times, log10 times, packed matches."""
        key = (lo, hi)
        g = self._grids.get(key)
        if g is None:
            first, last = self._time_limits()
            time = np.logspace(np.log10(first[lo]), np.log10(last[hi]), num=_GRID_POINTS)
            values = np.empty((self.n, _GRID_POINTS))
            for i in range(self.n):
                values[i] = self._interpolator(i)(time)
            packed = np.stack([np.packbits(values == r, axis=1) for r in range(3)])
            g = {'time': time, 'log10': None, 'packed': packed}
            self._grids[key] = g
        return g

    @staticmethod
    def _log10(g):
        if g['log10'] is None:
            # same scalar np.log10 calls as get_interval, so the durations are bit-for-bit the same
            g['log10'] = np.array([np.log10(x) for x in g['time']])
            if not np.all(np.isfinite(g['log10'])):
                raise _FallBack
        return g['log10']

    def search_level(self, num_to_drop, regime_columns, minimum_interval_length, search='exhaustive'):
        """Results of one get_interval level (num_to_drop transients left out of every subset).

        Returns max_durations (subsets x 3), start_end (subsets x 3 x 2) and the detections as
        (regime index, regime name, duration) in the order get_interval prints them.
        search='greedy' scores only the subsets that leave one more transient out of the previous level's
        chosen subset (see PatternRecognition.get_interval).
        """
        if search == 'greedy' and 0 < num_to_drop < self.n - 1:
            return self._greedy_level(num_to_drop, regime_columns, minimum_interval_length)
        if num_to_drop > self.n:
            kept = []
        else:
            n_sub, k = comb(self.n, num_to_drop), num_to_drop
            dropped = np.array(list(combinations(range(self.n), k)), dtype=np.intp).reshape(n_sub, k)
            mask = np.ones((n_sub, self.n), dtype=bool)
            mask[np.repeat(np.arange(n_sub), k), dropped.ravel()] = False
            kept = np.nonzero(mask)[1].reshape(n_sub, self.n - k)      # ascending kept indices per subset
        max_durations, start_end, detected = self._score(kept, regime_columns, minimum_interval_length)
        return max_durations, start_end, [d[1:] for d in detected]

    def _score(self, kept, regime_columns, minimum_interval_length):
        """Score subsets (rows of kept transient indices, ascending): get_interval's per-subset results."""
        if len(kept) and self._fast_path_ok(len(kept[0]), regime_columns):
            try:
                return self._fast_subsets(np.asarray(kept, dtype=np.intp), regime_columns, minimum_interval_length)
            except _FallBack:
                pass
        return self._reference_subsets([list(map(int, k)) for k in kept], regime_columns, minimum_interval_length)

    def _greedy_level(self, num_to_drop, regime_columns, minimum_interval_length):
        """Opt-in N^2 search: try leaving out each transient of the previous level's chosen subset.

        When nothing is detected, the subset with the longest common run (any regime, any length; first one on
        a tie) is carried to the next level.
        """
        parent = self._greedy_parent if self._greedy_parent is not None else list(range(self.n))
        kept = np.array([[i for i in parent if i != d] for d in parent], dtype=np.intp)
        max_durations, start_end, hits = self._score(kept, regime_columns, -np.inf)
        keep = np.zeros(max_durations.shape, dtype=bool)
        detected = []
        for sub, i, r, duration in hits:
            if abs(np.log10(start_end[sub, i, 1]) - np.log10(start_end[sub, i, 0])) >= minimum_interval_length:
                keep[sub, i] = True
                detected.append((i, r, duration))
        if not detected:
            self._greedy_parent = list(kept[int(np.argmax(max_durations.max(axis=1)))])
        return np.where(keep, max_durations, 0.0), np.where(keep[..., None], start_end, 0.0), detected

    def _fast_subsets(self, kept, regime_columns, minimum_interval_length):
        n_sub, m = kept.shape
        n = self.n
        first, last = self._time_limits()
        t0 = np.array(first, dtype=np.float64)
        t1 = np.array(last, dtype=np.float64)
        # transient that sets the common start (latest first time) and end (earliest last time); ties share a value
        lo = kept[np.arange(n_sub), np.argmax(t0[kept], axis=1)]
        hi = kept[np.arange(n_sub), np.argmin(t1[kept], axis=1)]
        # one key per distinct (start value, end value): transients with equal limits share a grid
        lo_key = np.unique(t0, return_inverse=True)[1][lo]
        hi_key = np.unique(t1, return_inverse=True)[1][hi]
        grid_id = lo_key * n + hi_key
        max_durations = np.zeros(shape=(n_sub, 3))
        start_end = np.zeros(shape=(n_sub, 3, 2))
        hits = []                                             # (subset, regime) detections
        order = np.argsort(grid_id, kind='stable')
        bounds = np.flatnonzero(np.diff(grid_id[order])) + 1
        for members in np.split(order, bounds):
            g = self._grid(int(lo[members[0]]), int(hi[members[0]]))
            step = max(1, _CHUNK_ELEMENTS // max(1, m * g['packed'].shape[2]))
            for c in range(0, len(members), step):
                rows = members[c:c + step]
                sel = kept[rows]
                for r in range(3):
                    both = np.bitwise_and.reduce(g['packed'][r][sel], axis=1)
                    any_hit = both.any(axis=1)
                    if not any_hit.any():
                        continue
                    self._score_runs(g, rows[any_hit], both[any_hit], r, minimum_interval_length,
                                     max_durations, start_end, hits)
        hits.sort()
        detected = [(s, r, regime_columns[r], max_durations[s, r]) for s, r in hits]
        return max_durations, start_end, detected

    @staticmethod
    def _longest_possible(g):
        """For an increasing grid: an upper bound on the log-time span of any run of L grid points, L = 0..500.

        A subset with c matching points cannot have a run longer than the bound at c, so subsets whose bound is
        below minimum_interval_length cannot be detected and need no run search. The bound is (L - 1) times the
        largest grid step, widened well beyond rounding. None when the grid is not increasing.
        """
        if 'span' not in g:
            lg = _SubsetSearch._log10(g)
            steps = np.diff(lg)
            span = None
            if np.all(steps > 0):
                span = np.arange(-1, _GRID_POINTS, dtype=np.float64).clip(0) * steps.max() * (1 + 1e-9) + 1e-12
            g['span'] = span
        return g['span']

    @staticmethod
    def _score_runs(g, subsets, packed, r, minimum_interval_length, max_durations, start_end, hits):
        span = _SubsetSearch._longest_possible(g)
        if span is not None:
            possible = span[_POPCOUNT[packed].sum(axis=1)] >= minimum_interval_length
            if not possible.all():
                subsets, packed = subsets[possible], packed[possible]
                if not len(subsets):
                    return
        ok = np.unpackbits(packed, axis=1, count=_GRID_POINTS).view(bool)
        padded = np.zeros((len(ok), _GRID_POINTS + 2), dtype=bool)
        padded[:, 1:-1] = ok
        row_s, s = np.nonzero(ok & ~padded[:, :-2])
        _, e = np.nonzero(ok & ~padded[:, 2:])
        lg = _SubsetSearch._log10(g)
        durations = lg[e] - lg[s]
        first_run = np.flatnonzero(np.r_[True, row_s[1:] != row_s[:-1]])
        row_max = np.maximum.reduceat(durations, first_run)
        is_max = durations == np.repeat(row_max, np.diff(np.r_[first_run, len(durations)]))
        best = np.flatnonzero(is_max)
        best = best[np.r_[True, row_s[best][1:] != row_s[best][:-1]]]   # first longest run per subset
        bs, be = s[best], e[best]
        dur = durations[best]
        passed = np.abs(lg[be] - lg[bs]) >= minimum_interval_length
        time = g['time']
        for j in np.flatnonzero(passed):
            sub = subsets[row_s[best[j]]]
            max_durations[sub, r] = dur[j]
            start_end[sub, r] = np.array([time[bs[j]], time[be[j]]])
            hits.append((int(sub), r))


class _FallBack(Exception):
    """Input the fast path does not reproduce exactly; the level is redone with the original loop."""
