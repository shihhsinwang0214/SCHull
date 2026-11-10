"""PyTorch Geometric integration.

Requires ``torch`` and ``torch_geometric`` (``pip install "SCHull[pyg]"``).
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform

from .core import schull_graph

__all__ = ["SCHullTransform"]


class SCHullTransform(BaseTransform):
    r"""Attach the SCHull graph to a :class:`torch_geometric.data.Data` object.

    Reads ``data.pos`` (shape ``(N, 3)``) and adds

    ==================  ===============  ==============================================
    attribute           shape            meaning
    ==================  ===============  ==============================================
    ``edge_index_hull``  ``(2, E)`` long  SCHull edges (both directions)
    ``edge_attr_hull``   ``(E, 4)``       ``[|u_t-u_s|, u_t-u_s]`` on the unit sphere
    ``posr``             ``(N,)``         distance of each atom to the centroid
    ``posc``             ``(N, 3)``       positions centered at the centroid
    ==================  ===============  ==============================================

    These are exactly the attributes the ``*CHA`` models in
    :mod:`SCHull.models` expect. Because the edge attribute name contains
    ``"index"``, PyG offsets it correctly when molecules are batched.

    Use it as a ``pre_transform`` so the hull is computed once and cached::

        from torch_geometric.datasets import QM9
        from SCHull import SCHullTransform

        dataset = QM9("data/QM9", pre_transform=SCHullTransform())

    Args:
        tol (float): see :func:`SCHull.schull_graph`.
        merge_tol (float): see :func:`SCHull.schull_graph`.
    """

    def __init__(self, tol: float = 1e-2, merge_tol: float = 1e-6):
        self.tol = tol
        self.merge_tol = merge_tol

    def forward(self, data: Data) -> Data:
        pos = data.pos
        if pos is None:
            raise ValueError("SCHullTransform needs `data.pos` (shape [num_nodes, 3]).")
        dtype = pos.dtype if pos.is_floating_point() else torch.get_default_dtype()
        g = schull_graph(pos, tol=self.tol, merge_tol=self.merge_tol)
        data.edge_index_hull = torch.from_numpy(g.edge_index).to(device=pos.device)
        data.edge_attr_hull = torch.from_numpy(g.edge_attr).to(device=pos.device, dtype=dtype)
        data.posr = torch.from_numpy(g.radial).to(device=pos.device, dtype=dtype)
        data.posc = (pos - pos.mean(dim=0, keepdim=True)).to(dtype)
        return data

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(tol={self.tol}, merge_tol={self.merge_tol})"
