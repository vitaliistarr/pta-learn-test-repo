"""
Faster hyper-parameter search for PTAClassifier.bayesian_optimization (opt-in: ``fast_search=True``).

The public search calls ``skopt.gp_minimize`` with ``n_initial_points`` random points (15, or 30 with
``deep_search``) followed by Gaussian-process steps (5, or 20). Each objective call takes a few milliseconds;
each Gaussian-process step costs tens of milliseconds (model fit plus acquisition optimisation), so the GP
steps are most of the search time.

Two changes, both only with ``fast_search=True``:

1. Flat start. When every random point returns the same value (in practice the flat 0.1 fragmentation
   penalty, about half of real transients), the Gaussian process has nothing to learn. The remaining calls go to
   cheap space-filling points instead (each the point farthest from those tried so far). If one of them finds a
   different value, the calls left go back to the Gaussian process with every point so far as its data. If
   none does, the result is the first random point, which is what gp_minimize returns on a flat run.
2. Not flat. The search is gp_minimize's own, step for step, except that the model fit gp_minimize makes
   after its last evaluation (for a point it never evaluates) is skipped. Every evaluated point and the result
   are identical.

The random points are exactly those gp_minimize draws for ``random_state=0`` (same skopt Optimizer set-up,
same random-number stream); this and point 2 are checked in tests/test_hyperparam_search.py.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import OptimizeResult
from skopt import Optimizer
from skopt.space import Space
from skopt.utils import cook_estimator, normalize_dimensions
from sklearn.utils import check_random_state

def _optimizer(dimensions, n_initial_points, random_state=0, acq_func="EI"):
    """The skopt Optimizer that ``gp_minimize`` builds with these settings (skopt 0.10: gp_minimize -> base_minimize).
    The GP estimator draws one integer from the random stream first, then the Optimizer uses the same stream."""
    rng = check_random_state(random_state)
    space = normalize_dimensions(dimensions)
    estimator = cook_estimator("GP", space=space, random_state=rng.randint(0, np.iinfo(np.int32).max),
                               noise="gaussian")
    return Optimizer(space, estimator, n_initial_points=n_initial_points, initial_point_generator="random",
                     n_jobs=1, acq_func=acq_func, acq_optimizer="auto", random_state=rng,
                     model_queue_size=None, space_constraint=None,
                     acq_optimizer_kwargs={"n_points": 10000, "n_restarts_optimizer": 5, "n_jobs": 1},
                     acq_func_kwargs={"xi": 0.01, "kappa": 1.96})


def initial_points(dimensions, n_initial_points, random_state=0, acq_func="EI"):
    """The first ``n_initial_points`` points that ``gp_minimize`` evaluates with these settings."""
    opt = _optimizer(dimensions, n_initial_points, random_state, acq_func)
    points = []
    for _ in range(n_initial_points):
        x = opt.ask()
        points.append(x)
        opt.tell(x, 0.0, fit=False)   # random phase only: no model is fitted
    return points


def gp_search(func, dimensions, n_calls, n_initial_points, x0=None, y0=None, known=None):
    """``gp_minimize(func, dimensions, n_calls, n_initial_points, x0=x0, y0=y0, random_state=0, acq_func='EI')``
    without its last model fit.

    After the last evaluation gp_minimize still fits a Gaussian process and optimises the acquisition function
    for a next point that is never evaluated; skipping that step leaves every evaluated point, and so ``x`` and
    ``fun``, unchanged (only ``models`` is one shorter). ``known`` maps already evaluated points (as tuples) to
    their values, which are used instead of calling ``func`` again.
    """
    known = dict(known or {})
    x0 = [list(p) for p in x0] if x0 else []
    opt = _optimizer(dimensions, n_initial_points + len(x0))
    res = opt.tell(x0, list(y0), fit=n_calls > 0) if x0 else None
    for i in range(n_calls):
        x = opt.ask()
        key = tuple(x)
        y = known.pop(key) if key in known else func(x)
        res = opt.tell(x, y, fit=i < n_calls - 1)
    return res


def _explore_points(dimensions, done, n, seed=0, n_candidates=2000):
    """Up to ``n`` space-filling points: each is the candidate farthest from every point evaluated so far
    (scaled to the unit square), which is roughly where a Gaussian process on a flat surface looks next."""
    lo = np.array([d.low for d in dimensions], dtype=float)
    span = np.array([d.high - d.low for d in dimensions], dtype=float)
    span[span == 0] = 1.0
    cand = np.random.default_rng(seed).random((n_candidates, len(dimensions)))
    seen = (np.asarray(done, dtype=float) - lo) / span
    d2 = ((cand[:, None, :] - seen[None, :, :]) ** 2).sum(-1).min(1)
    for _ in range(n):
        k = int(np.argmax(d2))
        yield [float(v) for v in lo + cand[k] * span]
        d2 = np.minimum(d2, ((cand - cand[k]) ** 2).sum(-1))


def _result(xs, ys, dimensions, how, n_calls, n_initial_points):
    best = int(np.argmin(ys))
    return OptimizeResult(x=list(xs[best]), fun=ys[best], x_iters=[list(x) for x in xs],
                          func_vals=np.asarray(ys, dtype=float), space=Space(dimensions), models=[],
                          random_state=None,
                          specs={"function": "fast_minimize", "how": how,
                                 "args": {"n_calls": n_calls, "n_initial_points": n_initial_points}})


def fast_minimize(func, dimensions, n_calls, n_initial_points):
    """Same as gp_minimize(func, dimensions, n_calls, n_initial_points, random_state=0, acq_func='EI'), except
    when the random points give a flat objective.

    * Random points not flat: gp_minimize itself takes over (random points served from a cache), so the
      result is the public one.
    * Flat: the remaining calls go to space-filling points instead of Gaussian-process steps. If one of them
      gives a different value, the calls left after it go back to gp_minimize with every point so far as its
      starting data. If none does, the result is the first random point, as gp_minimize returns on a flat run.

    Returns ``(result, how)`` with how = "gp", "flat" or "explored".
    """
    dimensions = normalize_dimensions(dimensions).dimensions
    xs = initial_points(dimensions, n_initial_points)
    ys = [func(x) for x in xs]
    if any(y != ys[0] for y in ys):
        known = {tuple(x): y for x, y in zip(xs, ys)}
        return gp_search(func, dimensions, n_calls, n_initial_points, known=known), "gp"

    left = n_calls - n_initial_points
    for x in _explore_points(dimensions, xs, left):
        y = func(x)
        xs.append(x)
        ys.append(y)
        left -= 1
        if y != ys[0]:
            if left > 0:
                res = gp_search(func, dimensions, left, 0, x0=xs, y0=ys)
                res.specs["how"] = "explored"
                return res, "explored"
            return _result(xs, ys, dimensions, "explored", n_calls, n_initial_points), "explored"
    return _result(xs, ys, dimensions, "flat", n_calls, n_initial_points), "flat"
