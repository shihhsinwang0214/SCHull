"""3D molecular GNNs with and without SCHull edges.

Every backbone comes in two flavours:

=============  ==================  ==============================================
Backbone       Baseline            With SCHull ("CHA" = convex-hull augmented)
=============  ==================  ==============================================
SchNet         :class:`SchNet`     :class:`SchNetCHA`
DimeNet++      :class:`DimeNetPP`  :class:`DimeNetPPCHA`
SphereNet      :class:`SphereNet`  :class:`SphereNetCHA`
ComENet        :class:`ComENet`    :class:`ComENetCHA`
LEFTNet        :class:`LEFTNet`    :class:`LEFTNetCHA`
=============  ==================  ==============================================

The ``*CHA`` models run message passing on the usual radius graph **and** on
the SCHull graph. A batch needs ``z``, ``pos`` and ``batch``. If it also has
``schull_index`` (from :class:`SCHull.SCHullTransform`), the cached graph is
used. Otherwise the graph is built on the fly. Datasets preprocessed with
version 0.1/0.2 (``edge_index_hull``, ``edge_attr_hull``, ``posr``) still work.

All models call ``model(batch)`` and return one prediction per graph, shape
``(num_graphs, out_channels)``.

Only ``torch`` and ``torch_geometric`` are required. ``torch_scatter`` and
``torch_cluster`` are used automatically when installed.
"""

import importlib

_MODELS = {
    "SchNet": "schnet",
    "SchNetCHA": "schnetCHA",
    "DimeNetPP": "dimenetpp",
    "DimeNetPPCHA": "dimenetppCHA",
    "SphereNet": "spherenet",
    "SphereNetCHA": "spherenetCHA",
    "ComENet": "comenet",
    "ComENetCHA": "comenetCHA",
    "LEFTNet": "leftnet",
    "LEFTNetCHA": "leftnetCHA",
}

__all__ = list(_MODELS) + ["get_model"]


def __getattr__(name):  # lazy import: building sympy bases is slow
    if name in _MODELS:
        module = importlib.import_module(f".{_MODELS[name]}", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)


def get_model(name: str, **kwargs):
    """Instantiate a model by (case-insensitive) name, e.g. ``get_model("schnetcha")``."""
    lookup = {k.lower(): k for k in _MODELS}
    key = name.lower()
    if key not in lookup:
        raise ValueError(f"Unknown model {name!r}. Available: {list(_MODELS)}")
    return __getattr__(lookup[key])(**kwargs)
