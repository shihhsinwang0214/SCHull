"""SCHull: sparse, connected and rigid graphs for 3D molecules and point clouds.

Quick start
-----------
>>> import numpy as np
>>> from SCHull import schull_graph
>>> pos = np.random.default_rng(0).normal(size=(10, 3))
>>> edge_index, edge_attr, radial = schull_graph(pos)

With PyTorch Geometric::

    from SCHull import SCHullTransform
    data = SCHullTransform()(data)   # adds edge_index_hull, edge_attr_hull, posr, posc

Paper: Wang, Huang, Baker, Sun, Tang, Wang. "A Theoretically-Principled Sparse,
Connected, and Rigid Graph Representation of Molecules", ICLR 2025.
"""

from ._version import __version__
from .core import SCHullGraph, schull_graph
from .schull import SCHull

__all__ = ["__version__", "schull_graph", "SCHullGraph", "SCHull", "SCHullTransform"]


def __getattr__(name):
    # Imported lazily so that the core package only needs numpy + scipy.
    if name == "SCHullTransform":
        try:
            from .transforms import SCHullTransform
        except ImportError as err:  # pragma: no cover
            raise ImportError(
                "SCHullTransform needs PyTorch and PyTorch Geometric. "
                'Install them with:  pip install "SCHull[pyg]"'
            ) from err
        return SCHullTransform
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
