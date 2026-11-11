"""PyTorch Geometric transform that caches the SCHull graph on each molecule.

Requires ``torch`` and ``torch_geometric`` (``pip install "SCHull[pyg]"``).
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform

from .functional import wing_index
from .geometry import build

__all__ = ["SCHullTransform"]


class SCHullTransform(BaseTransform):
    r"""Attach the SCHull graph and the paper's features to a ``Data`` object.

    Reads ``data.pos`` and adds

    =====================  ==========  ===================================================
    attribute              shape       meaning
    =====================  ==========  ===================================================
    ``schull_index``       ``(2, E)``  SCHull edges, both directions
    ``schull_wing_index``  ``(2, E)``  wing vertices, for :func:`SCHull.schull_features`
    ``schull_kind``        ``(E,)``    0 hull edge, 1 same-ray link, 2 center link
    ``schull_dist``        ``(E,)``    :math:`\|x_t - x_s\|`  (Eq. 5)
    ``schull_dihedral``    ``(E,)``    dihedral angle :math:`\tau_{st}` in [0, pi]  (Eq. 5)
    ``posr``               ``(N,)``    :math:`\|x_i - \bar{x}\|`  (Eq. 5)
    =====================  ==========  ===================================================

    Both ``*_index`` attributes are offset correctly when PyG batches
    molecules. The models in :mod:`SCHull.models` read ``schull_index``
    directly, so they skip building the hull at every step.

    Use it as a ``pre_transform`` so the hulls are computed once::

        from torch_geometric.datasets import QM9
        dataset = QM9("data/QM9", pre_transform=SCHullTransform())

    Args:
        features (bool): also store ``schull_dist``, ``schull_dihedral`` and
            ``posr`` (default ``True``). The graph alone is enough for the
            bundled models and for :func:`SCHull.schull_features`.
        **tol: tolerances passed to :func:`SCHull.build`.
    """

    def __init__(self, features: bool = True, **tol):
        self.features = features
        self.tol = tol

    def forward(self, data: Data) -> Data:
        pos = data.pos
        if pos is None:
            raise ValueError("SCHullTransform needs `data.pos` (shape [num_nodes, 3]).")
        g = build(pos.detach().cpu().double().numpy(), **self.tol)
        dev = pos.device
        dtype = pos.dtype if pos.is_floating_point() else torch.get_default_dtype()
        data.schull_index = torch.from_numpy(g.edge_index).to(dev)
        data.schull_wing_index = torch.from_numpy(wing_index(g)).to(dev)
        data.schull_kind = torch.from_numpy(g.kind).to(dev)
        if self.features:
            data.schull_dist = torch.from_numpy(g.distance).to(dev, dtype)
            data.schull_dihedral = torch.from_numpy(g.dihedral).to(dev, dtype)
            data.posr = torch.from_numpy(g.radial).to(dev, dtype)
        return data

    def __repr__(self) -> str:
        args = ", ".join([f"features={self.features}"] + [f"{k}={v}" for k, v in self.tol.items()])
        return f"{self.__class__.__name__}({args})"
