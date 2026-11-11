"""Plug SCHull into off-the-shelf PyTorch Geometric models."""

from __future__ import annotations

import torch

from .functional import _center, schull_radius_graph

__all__ = ["SCHullInteractionGraph"]


class SCHullInteractionGraph(torch.nn.Module):
    r"""Radius graph + SCHull for models that accept an ``interaction_graph``.

    Example (PyG's SchNet)::

        from torch_geometric.nn.models import SchNet
        from SCHull import SCHullInteractionGraph

        model = SchNet(cutoff=2.0, interaction_graph=SCHullInteractionGraph(cutoff=2.0))

    ``forward(pos, batch)`` returns ``(edge_index, edge_weight)``. Radius edges
    carry their length. A SCHull edge longer than ``cutoff`` carries the chord
    between the two atoms projected on the unit sphere (at most 2) instead,
    so the model's distance envelope does not erase it. The paper's protein
    experiments do the same: they compute the SCHull edge features on the
    projected coordinates.

    Args:
        cutoff (float): radius of the radius graph (use the model's cutoff).
        max_num_neighbors (int): as in ``radius_graph``.
    """

    def __init__(self, cutoff: float = 5.0, max_num_neighbors: int = 32):
        super().__init__()
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors

    def forward(self, pos, batch=None):
        if batch is None:
            batch = pos.new_zeros(pos.size(0), dtype=torch.long)
        edge_index, is_schull = schull_radius_graph(pos, self.cutoff, batch, self.max_num_neighbors)
        s, t = edge_index
        weight = (pos[s] - pos[t]).norm(dim=-1)
        v = _center(pos, batch)
        u = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        chord = (u[s] - u[t]).norm(dim=-1)
        far = is_schull & (weight > self.cutoff)
        return edge_index, torch.where(far, chord, weight)

    def __repr__(self):
        return f"{self.__class__.__name__}(cutoff={self.cutoff})"
