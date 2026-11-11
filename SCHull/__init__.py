"""SCHull: sparse, connected and rigid graphs for 3D molecules and point clouds.

Three ways in, from the paper's definitions to an off-the-shelf model:

>>> import numpy as np
>>> import SCHull
>>> pos = np.random.default_rng(0).normal(size=(12, 3))
>>> g = SCHull.build(pos)          # NumPy: edges + Eq. (5) features
>>> g.edge_index.shape[0], g.distance.shape == g.dihedral.shape, g.radial.shape
(2, True, (12,))

With PyTorch (``pip install "SCHull[pyg]"``)::

    edge_index = SCHull.schull_graph(pos, batch)                  # like radius_graph
    edge_index, is_schull = SCHull.schull_radius_graph(pos, 2.0, batch)
    dataset = QM9(root, pre_transform=SCHull.SCHullTransform())   # cache the hulls
    model = SchNet(cutoff=2.0, interaction_graph=SCHull.SCHullInteractionGraph(2.0))

Paper: Wang, Huang, Baker, Sun, Tang, Wang. "A Theoretically-Principled Sparse,
Connected, and Rigid Graph Representation of Molecules", ICLR 2025.
"""

from ._version import __version__
from .geometry import CENTER, HULL, SAME_RAY, SCHullGraph, build
from .legacy import SCHull

__all__ = [
    "__version__",
    "build",
    "SCHullGraph",
    "HULL",
    "SAME_RAY",
    "CENTER",
    "schull_graph",
    "schull_radius_graph",
    "schull_features",
    "SCHullTransform",
    "SCHullInteractionGraph",
    "SCHull",
]

_TORCH = {
    "schull_graph": "functional",
    "schull_radius_graph": "functional",
    "schull_features": "functional",
    "SCHullInteractionGraph": "nn",
    "SCHullTransform": "transforms",
}


def __getattr__(name):
    # Imported lazily, so that `import SCHull` only needs numpy + scipy.
    if name in _TORCH:
        import importlib

        try:
            module = importlib.import_module(f".{_TORCH[name]}", __name__)
        except ImportError as err:  # pragma: no cover
            raise ImportError(
                f"SCHull.{name} needs PyTorch (and PyTorch Geometric for the transform). "
                'Install them with:  pip install "SCHull[pyg]"'
            ) from err
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
