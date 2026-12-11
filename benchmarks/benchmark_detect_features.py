"""Time PatternRecognition.detect_features and check results against another version.

Run with the version to test importable (e.g. from the repo root, or with PYTHONPATH):

    python benchmarks/generate_synthetic.py /tmp/synth
    python benchmarks/benchmark_detect_features.py /tmp/synth --save new.pkl [--n-jobs -1]

To compare with another version (for example the main branch checked out elsewhere):

    PYTHONPATH=/path/to/main python benchmarks/benchmark_detect_features.py /tmp/synth --save old.pkl
    python benchmarks/benchmark_detect_features.py --compare old.pkl new.pkl

DATA_DIR holds group folders with transient CSVs (Time, Pressure, Derivative); the repo's
data/*_loglog_transient*.csv reference files are always included as two extra groups.
"""
import argparse
import contextlib
import glob
import io
import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd

REPO_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


def load_groups(data_dir):
    groups = {}
    for case in ('Stable_Pattern', 'Changing_Pattern'):
        files = sorted(glob.glob(os.path.join(REPO_DATA, f'{case}_loglog_transient*.csv')))
        if files:
            groups[f'ref_{case}'] = files
    if data_dir:
        for g in sorted(glob.glob(os.path.join(data_dir, '*'))):
            files = sorted(glob.glob(os.path.join(g, '*.csv')))
            if os.path.isdir(g) and files:
                groups[os.path.basename(g)] = files
    return groups


def run(data_dir, n_jobs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pta_learn import PatternRecognition

    groups = load_groups(data_dir)
    kwargs = {} if n_jobs == 1 else {'n_jobs': n_jobs}
    # Warm-up: numba compilation / cache load, measured separately
    t0 = time.perf_counter()
    pr = PatternRecognition()
    pr.fit([pd.read_csv(next(iter(groups.values()))[0])])
    pr.detect_features(**kwargs)
    plt.close('all')
    out = {'warmup': time.perf_counter() - t0, 'groups': {}}
    print(f"warm-up (first call) {out['warmup']:.2f}s")
    for name, files in groups.items():
        pr = PatternRecognition()
        pr.fit([pd.read_csv(f) for f in files])
        t = time.perf_counter()
        pr.detect_features(**kwargs)
        dt = time.perf_counter() - t
        with contextlib.redirect_stdout(io.StringIO()):
            pr.get_stable_pattern()
        plt.close('all')
        out['groups'][name] = dict(time=dt, n=len(files), output=pr.output, distance=pr.distance,
                                   params=pr.params, intervals=pr.stable_pattern_intervals,
                                   recognized=pr.pattern_recognized, confidence=pr.confidence)
        print(f'{name}: {len(files)} transients, {dt:.2f}s')
    total = sum(g['time'] for g in out['groups'].values())
    print(f'total detect_features time {total:.1f}s')
    return out


def same(a, b):
    return (len(a['output']) == len(b['output'])
            and all(x.equals(y) for x, y in zip(a['output'], b['output']))
            and all(x.equals(y) for x, y in zip(a['distance'], b['distance']))
            and a['params'] == b['params'] and a['recognized'] == b['recognized']
            and a['intervals'].equals(b['intervals'])
            and a['confidence'].keys() == b['confidence'].keys()
            and all(np.array_equal(a['confidence'][k], b['confidence'][k]) for k in a['confidence']))


def compare(path_a, path_b):
    a = pickle.load(open(path_a, 'rb'))
    b = pickle.load(open(path_b, 'rb'))
    common = [g for g in a['groups'] if g in b['groups']]
    diff = [g for g in common if not same(a['groups'][g], b['groups'][g])]
    ta = sum(a['groups'][g]['time'] for g in common)
    tb = sum(b['groups'][g]['time'] for g in common)
    print(f'{len(common)} groups compared, {len(diff)} with different results {diff if diff else ""}')
    print(f'detect_features time {ta:.1f}s -> {tb:.1f}s ({ta / tb:.2f}x faster); '
          f'first call {a["warmup"]:.2f}s -> {b["warmup"]:.2f}s')


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir', nargs='?')
    ap.add_argument('--save')
    ap.add_argument('--n-jobs', type=int, default=1)
    ap.add_argument('--compare', nargs=2, metavar=('OLD.pkl', 'NEW.pkl'))
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    out = run(args.data_dir, args.n_jobs)
    if args.save:
        with open(args.save, 'wb') as f:
            pickle.dump(out, f)


if __name__ == '__main__':
    main()
