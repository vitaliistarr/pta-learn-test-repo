"""A stand-in for an interactive matplotlib backend (like Jupyter's inline or a GUI window).

It renders like Agg but is not one of matplotlib's built-in non-interactive backends, so pta-learn must
treat it like a notebook or a window: keep every figure in pyplot, exactly as public pta-learn does.
Used by edge_cases.py through ``plt.switch_backend("module://_interactive_backend")``.
"""
from matplotlib.backend_bases import FigureManagerBase
from matplotlib.backends.backend_agg import FigureCanvasAgg


class FigureCanvas(FigureCanvasAgg):
    manager_class = FigureManagerBase


FigureManager = FigureManagerBase


def show(*args, **kwargs):
    pass
