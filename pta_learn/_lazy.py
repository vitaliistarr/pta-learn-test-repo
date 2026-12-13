"""Deferred imports and figure bookkeeping for pta-learn.

``import pta_learn`` used to load scikit-learn, scikit-optimize, matplotlib, plotly, kneebow and most of
SciPy before any function was called (about 1 s). The modules now bind those names to :class:`LazyImport`
placeholders. A placeholder imports its target on first use (attribute access or call) and then replaces
itself in the module that defined it, so after the first call the module holds the real object and runs
exactly as before.

``track_figure`` keeps pyplot from holding on to every figure pta-learn draws under a non-interactive
backend (Agg, PDF, SVG, ...), which made memory grow in long batch runs.
"""
import importlib
import weakref

_UNSET = object()


class LazyImport:
    """Placeholder for ``import module`` / ``from module import attr`` that runs on first use."""

    __slots__ = ("_lz_module", "_lz_attr", "_lz_namespace", "_lz_name", "_lz_target", "__weakref__")

    def __init__(self, namespace, name, module, attr=None):
        object.__setattr__(self, "_lz_module", module)
        object.__setattr__(self, "_lz_attr", attr)
        object.__setattr__(self, "_lz_namespace", namespace)
        object.__setattr__(self, "_lz_name", name)
        object.__setattr__(self, "_lz_target", _UNSET)

    def _lz_resolve(self):
        target = object.__getattribute__(self, "_lz_target")
        if target is _UNSET:
            module = importlib.import_module(object.__getattribute__(self, "_lz_module"))
            attr = object.__getattribute__(self, "_lz_attr")
            target = getattr(module, attr) if attr else module
            object.__setattr__(self, "_lz_target", target)
            namespace = object.__getattribute__(self, "_lz_namespace")
            name = object.__getattribute__(self, "_lz_name")
            if namespace.get(name) is self:   # not rebound or patched by someone else meanwhile
                namespace[name] = target
        return target

    def __getattr__(self, item):
        return getattr(self._lz_resolve(), item)

    def __setattr__(self, item, value):
        setattr(self._lz_resolve(), item, value)

    def __call__(self, *args, **kwargs):
        return self._lz_resolve()(*args, **kwargs)

    def __dir__(self):
        return dir(self._lz_resolve())

    def __repr__(self):
        target = object.__getattribute__(self, "_lz_target")
        if target is not _UNSET:
            return repr(target)
        attr = object.__getattribute__(self, "_lz_attr")
        module = object.__getattribute__(self, "_lz_module")
        return f"<not yet imported: {module}{'.' + attr if attr else ''}>"


def lazy_import(namespace, name, module, attr=None):
    """Bind ``namespace[name]`` to a placeholder for ``module`` (or ``module.attr``) and return it."""
    placeholder = LazyImport(namespace, name, module, attr)
    namespace[name] = placeholder
    return placeholder


def resolve(obj):
    """The real object behind a placeholder (anything else is returned unchanged)."""
    return obj._lz_resolve() if type(obj) is LazyImport else obj


# ---------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------

_NON_INTERACTIVE = None
_last_figure = None          # weak reference to the figure pta-learn drew last


def _non_interactive_backends():
    global _NON_INTERACTIVE
    if _NON_INTERACTIVE is None:
        try:                                   # matplotlib >= 3.9
            from matplotlib.backends import BackendFilter, backend_registry
            names = backend_registry.list_builtin(BackendFilter.NON_INTERACTIVE)
        except ImportError:                    # older matplotlib
            from matplotlib import rcsetup
            names = rcsetup.non_interactive_bk
        _NON_INTERACTIVE = frozenset(n.lower() for n in names)
    return _NON_INTERACTIVE


def track_figure(fig):
    """Release the previous pta-learn figure from pyplot when a new one is drawn without a display.

    Under a non-interactive backend (Agg, PDF, SVG, PS, PGF, Cairo) nothing ever shows or closes the
    figures pta-learn creates, so pyplot kept every one of them alive. Here, drawing a new figure closes
    the previous one in pyplot (``plt.close``). The figure object itself is untouched: the one returned
    earlier, or kept in ``PatternRecognition.figures``, still draws and saves the same way. The newest
    figure stays current, so ``plt.gcf()`` and ``plt.savefig()`` right after a call work as before.

    Interactive backends and notebooks (inline / widget backends) are left alone: there the figures
    are meant to be shown, and Jupyter closes them itself after each cell.
    """
    global _last_figure
    import matplotlib
    import matplotlib.pyplot as plt
    if matplotlib.get_backend().lower() not in _non_interactive_backends():
        return fig
    previous = _last_figure() if _last_figure is not None else None
    if previous is not None and previous is not fig:
        plt.close(previous)            # no-op if the user already closed it
    _last_figure = weakref.ref(fig)
    return fig
