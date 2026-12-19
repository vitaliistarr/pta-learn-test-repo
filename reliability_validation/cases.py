"""Inputs for the reliability validation: synthetic data with a known answer and the real datasets.

- make_history: an injector's pressure and rate, 1-minute samples, injection with rate steps and shut-ins whose
  start and end times are known (the audit's generator for the missed shut-in issue).
- make_transient: a log-log pressure transient (time, pressure, derivative) like data/*_loglog_transient*.csv,
  with wellbore storage, a hump, radial flow and chosen middle/late slopes.
- load_repo_ti / load_c5 / find_app_datasets: real pressure and rate histories.
"""
from __future__ import annotations

import pickle
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
C5_CACHE = DATA_DIR / ".cache_external"
C5_URL = "https://raw.githubusercontent.com/alex11818/pta-datasets/19ff153426c61452b82b912b925d00ee7cc0ef01/C5R/{}"


# ----------------------------------------------------------------------------------------
# Synthetic injector histories (fix 1)
# ----------------------------------------------------------------------------------------

def make_history(n_days=60, dt_min=1.0, seed=0, noise=0.02, end_in_shutin=False, m=5.0):
    """Synthetic injector: alternating injection (1-3 rate steps) and shut-ins.

    Pressure by log-approximation superposition: p = 300 + m * sum(dq_i / 1000 * log10(1 + (t - t_i) / 0.05)),
    plus Gaussian noise. Rate carries 1 % multiplicative noise and is exactly zero during shut-ins.

    Returns (pressure Series, rate Series, [(shut-in start h, shut-in end h), ...]).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, n_days * 24, dt_min / 60.0)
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
    if end_in_shutin:
        last = shutins[-1]
        t = t[t <= last[0] + 0.7 * (last[1] - last[0])]
        shutins[-1] = (last[0], t[-1])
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


def rate_change_times(rate):
    """Hours (from the first sample) where a synthetic rate steps: a jump bigger than 20 % of the typical rate."""
    q = rate.to_numpy(dtype=float)
    t = (rate.index - rate.index[0]).total_seconds().to_numpy() / 3600.0
    jumps = np.where(np.abs(np.diff(q)) > 0.2 * np.quantile(np.abs(q), 0.9))[0]
    return t[jumps + 1]


# ----------------------------------------------------------------------------------------
# Synthetic log-log transients (fixes 2 and 3)
# ----------------------------------------------------------------------------------------

def make_transient(rng, mid_slope, late_slope, t_mid, t_late, n_points=130, noise=0.01, level=None,
                   t_start=None, t_end=3.0):
    """One transient, times in hours: WBS (slope 1) -> hump -> radial -> middle slope -> late slope."""
    t_start = rng.uniform(-5.0, -4.6) if t_start is None else t_start
    logt = np.linspace(t_start, t_end, n_points)
    level = rng.uniform(0.8, 1.4) if level is None else level
    t_wbs_end = rng.uniform(-2.6, -2.0)
    t_hump_end = t_wbs_end + rng.uniform(0.6, 1.0)
    breaks = [t_wbs_end, t_hump_end, t_mid, t_late]
    slopes = [1.0, rng.uniform(-0.7, -0.4), 0.0, mid_slope, late_slope]
    slope_profile = np.full_like(logt, slopes[0])
    for b, s_prev, s_next in zip(breaks, slopes[:-1], slopes[1:]):
        slope_profile = slope_profile + (s_next - s_prev) / (1.0 + np.exp(-(logt - b) / 0.08))
    logd = np.concatenate(([0.0], np.cumsum(0.5 * (slope_profile[1:] + slope_profile[:-1]) * np.diff(logt))))
    anchor = np.argmin(np.abs(logt - 0.5 * (t_hump_end + t_mid)))
    logd = logd - logd[anchor] + level + rng.normal(0, noise, size=logt.shape)
    t, deriv = 10 ** logt, 10 ** logd
    p = deriv[0] + np.concatenate(([0.0], np.cumsum(0.5 * (deriv[1:] + deriv[:-1]) * np.diff(np.log(t)))))
    return pd.DataFrame({"Time": np.round(t, 8), "Pressure": np.round(p, 6), "Derivative": np.round(deriv, 6)})


def synthetic_transients(n, seed=7):
    """n transients with radial flow and varied middle/late slopes, named syn01, syn02, ..."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in range(n):
        mid = float(rng.choice([0.0, 0.25, -0.25, 0.5, -0.5]))
        late = float(rng.choice([0.0, 0.5, 1.0, -0.5]))
        t_mid = float(rng.uniform(0.3, 1.0))
        out[f"syn{k + 1:02d}"] = make_transient(rng, mid, late, t_mid, t_mid + float(rng.uniform(0.9, 1.5)),
                                                noise=float(rng.uniform(0.0, 0.02)))
    return out


def reference_transients():
    """The repository's six log-log transients (data/*_Pattern_loglog_transient*.csv), times in hours."""
    out = {}
    for f in sorted(DATA_DIR.glob("*_Pattern_loglog_transient*.csv")):
        out[f.stem.replace("_loglog_transient", " ")] = pd.read_csv(f)
    return out


def pattern_sets():
    """The two pattern-recognition sets in data/: Stable and Changing, three transients each."""
    sets = {}
    for kind in ("Stable", "Changing"):
        files = sorted(DATA_DIR.glob(f"{kind}_Pattern_loglog_transient*.csv"))
        if files:
            sets[kind] = [pd.read_csv(f) for f in files]
    return sets


# ----------------------------------------------------------------------------------------
# Real pressure/rate histories (fix 1, "nothing else changed")
# ----------------------------------------------------------------------------------------

def _csv_series(path):
    df = pd.read_csv(path, index_col=0)
    if df.shape[1] >= 2:  # data/ti_*.csv: index, timestamp, value
        s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0]))
    else:  # pta-datasets: timestamp index, value
        s = pd.Series(pd.to_numeric(df.iloc[:, 0], errors="coerce").values,
                      index=pd.to_datetime(df.index, errors="coerce"))
    s = s[s.index.notna()]
    return s.dropna().sort_index()


def load_repo_ti():
    """data/ti_p.csv and data/ti_r.csv (the repository's injector example)."""
    p, r = DATA_DIR / "ti_p.csv", DATA_DIR / "ti_r.csv"
    return (_csv_series(p), _csv_series(r)) if p.is_file() and r.is_file() else None


def load_c5(download=True):
    """C5R injector from the public pta-datasets repository (cached in data/.cache_external, as the tests do)."""
    files = {"BHP_C5R.csv": C5_CACHE / "C5R__BHP_C5R.csv", "q_C5R.csv": C5_CACHE / "C5R__q_C5R.csv"}
    for name, path in files.items():
        if not path.is_file():
            if not download:
                return None
            try:
                C5_CACHE.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(C5_URL.format(name), timeout=20) as resp:
                    path.write_bytes(resp.read())
            except Exception:  # offline: the dataset is skipped and the report says so
                return None
    return _csv_series(files["BHP_C5R.csv"]), _csv_series(files["q_C5R.csv"])


class _SafeUnpickler(pickle.Unpickler):
    """Only the numpy/pandas classes a pickled Series needs."""

    def find_class(self, module, name):
        if module.split(".")[0] in ("numpy", "pandas") or (module, name) == ("builtins", "slice"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a dataset pickle")


def find_app_datasets(paths):
    """App datasets: folders named _aw holding one *BHP*.pkl and one *RATE*.pkl (pressure and rate Series)."""
    found = []
    for root in paths:
        root = Path(root)
        candidates = [root] if root.name == "_aw" else list(root.rglob("_aw"))
        if (root / "_aw").is_dir():
            candidates.append(root / "_aw")
        for aw in sorted(set(candidates)):
            bhp, rate = sorted(aw.glob("*BHP*.pkl")), sorted(aw.glob("*RATE*.pkl"))
            if len(bhp) == 1 and len(rate) == 1:
                try:
                    with open(bhp[0], "rb") as f1, open(rate[0], "rb") as f2:
                        p, r = _SafeUnpickler(f1).load(), _SafeUnpickler(f2).load()
                    if isinstance(p, pd.DataFrame):
                        p = p.iloc[:, 0]
                    if isinstance(r, pd.DataFrame):
                        r = r.iloc[:, 0]
                    found.append((aw.parent.name, p.dropna().sort_index(), r.dropna().sort_index()))
                except Exception as exc:  # noqa: BLE001
                    print(f"  ! skipped {aw}: {exc}")
    return found
