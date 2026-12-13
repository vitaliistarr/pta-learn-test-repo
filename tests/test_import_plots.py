"""Deferred heavy imports and figure bookkeeping (pta_learn/_lazy.py)."""
import ast
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pta_learn import _lazy  # noqa: E402
from pta_learn import PTAClassifier, PatternRecognition  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
HEAVY = ("sklearn", "skopt", "matplotlib", "plotly", "kneebow", "scipy.signal", "scipy.stats", "scipy.interpolate")


def _fresh(code):
    env = dict(os.environ, PYTHONPATH=str(REPO), MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(REPO))
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_import_does_not_load_heavy_libraries():
    loaded = _fresh("import json, sys, pta_learn; "
                    f"print(json.dumps([m for m in {HEAVY!r} if m in sys.modules]))")
    assert loaded == []


def test_public_names_unchanged():
    names = _fresh("import json, pta_learn; print(json.dumps(sorted(n for n in dir(pta_learn) if not n.startswith('_'))))")
    for n in ("PTAClassifier", "Logtime_window", "PatternRecognition", "ti_workflow", "TPMR", "LMIR",
              "calculate_rare", "calculate_rare_inputs", "compute_scores", "compute_features"):
        assert n in names


def test_lazy_names_become_the_real_objects_after_first_use():
    from pta_learn import feature_extraction as fe
    import sklearn.linear_model
    import skopt
    assert _lazy.resolve(fe.LinearRegression) is sklearn.linear_model.LinearRegression
    fe.gp_minimize.__name__                     # attribute access resolves the placeholder
    assert fe.gp_minimize is skopt.gp_minimize  # and the module now holds the real function
    assert _lazy.resolve(fe.plt) is plt


def test_placeholder_forwards_calls_and_attributes():
    ns = {}
    p = _lazy.lazy_import(ns, "sqrt", "math", "sqrt")
    assert "not yet imported: math.sqrt" in repr(p)
    assert p(9.0) == 3.0
    assert ns["sqrt"] is __import__("math").sqrt
    ns2 = {}
    m = _lazy.lazy_import(ns2, "json_mod", "json")
    assert m.dumps([1]) == "[1]" and ns2["json_mod"] is json


def test_placeholder_keeps_a_patched_name():
    ns = {}
    p = _lazy.lazy_import(ns, "sqrt", "math", "sqrt")
    ns["sqrt"] = "patched"
    assert p(4.0) == 2.0 and ns["sqrt"] == "patched"


def test_heavy_names_are_only_called_or_dereferenced():
    """A placeholder works for calls and attribute access; isinstance() or passing the class around
    would see the placeholder before its first use. Guard against such uses creeping in."""
    lazy = {}
    for f in (REPO / "pta_learn").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_lazy_import":
                lazy.setdefault(f.name, set()).add(node.args[1].value)
    names_by_file = dict(lazy)
    names_by_file["ti_workflow.py"] = lazy["tpmr.py"] | lazy["lmir.py"]      # from .tpmr / .lmir import *
    bad = []
    for fname, names in names_by_file.items():
        tree = ast.parse((REPO / "pta_learn" / fname).read_text())
        parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in names:
                p = parents[node]
                ok = (isinstance(p, ast.Call) and p.func is node) or isinstance(p, ast.Attribute)
                if not ok:
                    bad.append(f"{fname}:{node.lineno} {node.id}")
    assert not bad, bad


def _classifier():
    df = pd.read_csv(DATA / "Stable_Pattern_loglog_transient1.csv")
    clf = PTAClassifier()
    clf.fit(df.values)
    clf.predict()
    return clf


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=60)
    return buf.getvalue()


def test_noninteractive_backend_keeps_one_figure_in_pyplot():
    plt.close("all")
    clf = _classifier()
    figs = [clf.plot(industry_chart=bool(k % 2)) for k in range(25)]
    assert len(plt.get_fignums()) == 1
    assert plt.gcf() is figs[-1]                # current figure is the newest, as before
    # released figures still draw: same picture as a freshly drawn one
    plt.close("all")
    again = clf.plot(industry_chart=False)
    assert _png(figs[0]) == _png(again)
    plt.close("all")


def test_interactive_backend_left_alone(monkeypatch):
    plt.close("all")
    clf = _classifier()
    monkeypatch.setattr(matplotlib, "get_backend", lambda: "module://matplotlib_inline.backend_inline")
    for _ in range(3):
        clf.plot()
    assert len(plt.get_fignums()) == 3
    plt.close("all")


def test_pattern_recognition_figures_kept_and_released(capsys):
    plt.close("all")
    frames = [pd.read_csv(DATA / f"Stable_Pattern_loglog_transient{k}.csv") for k in (1, 2)]
    pr = PatternRecognition()
    pr.fit(frames)
    pr.detect_features()
    assert len(pr.figures) == 2 and len(plt.get_fignums()) == 1
    fig = pr.get_stable_pattern()
    assert plt.get_fignums() == [fig.number] and plt.gcf() is fig
    for f in pr.figures + [fig]:
        assert len(_png(f)) > 1000
        assert f.axes and f.axes[0].collections
    plt.close("all")
