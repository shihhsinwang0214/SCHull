"""SCHull as a PyTorch graph function, used like ``torch_geometric.nn.radius_graph``.

Requires ``torch``. The convex hulls are computed on the CPU with SciPy, one
molecule at a time; cache them with :class:`SCHull.SCHullTransform` when the
same molecules are seen many times (training).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .geometry import build

__all__ = ["schull_graph", "schull_radius_graph", "schull_features"]


def _segments(n, batch):
    if batch is None:
        return [(0, n)]
    counts = torch.bincount(batch.detach().cpu()).tolist()
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(int).tolist()
    return list(zip(starts[:-1], starts[1:]))


def wing_index(graph):
    """``(2, E)`` wing vertices of a :class:`SCHull.SCHullGraph`.

    For a hull edge these are the third vertices of the two triangles that
    meet at the edge (used to compute the dihedral angle). An edge without
    hull faces (polygon, same-ray or center link) points at its own source.
    """
    w = graph.wings.T.copy()
    none = w[0] < 0
    w[:, none] = graph.edge_index[0, none]
    return w


def schull_graph(pos, batch=None, *, return_wing_index=False, **tol):
    """SCHull edges of every molecule in a batch.

    Args:
        pos (Tensor): ``(N, 3)`` positions.
        batch (LongTensor, optional): molecule of each node, sorted (as produced
            by PyG's ``DataLoader``).
        return_wing_index (bool): also return the ``(2, E)`` wing vertices
            needed by :func:`schull_features`.
        **tol: tolerances passed to :func:`SCHull.build`.

    Returns:
        ``edge_index`` (2, E) on ``pos.device`` (both directions), and
        ``wing_index`` (2, E) if requested.
    """
    xyz = pos.detach().cpu().double().numpy()
    eis, wings = [], []
    for a, b in _segments(len(xyz), batch):
        g = build(xyz[a:b], **tol)
        eis.append(g.edge_index + a)
        wings.append(wing_index(g) + a)
    ei = torch.from_numpy(np.concatenate(eis, 1)).to(pos.device)
    if return_wing_index:
        return ei, torch.from_numpy(np.concatenate(wings, 1)).to(pos.device)
    return ei


def _center(pos, batch):
    if batch is None:
        return pos - pos.mean(dim=0, keepdim=True)
    from ._compat import scatter

    return pos - scatter(pos, batch, dim=0, reduce="mean")[batch]


def schull_features(pos, edge_index, wing_index, batch=None):
    """The features of Eq. (5) in the paper, differentiable w.r.t. ``pos``.

    Returns ``(distance, dihedral, radial)``:

    * ``distance`` (E,): ``|x_t - x_s|``,
    * ``dihedral`` (E,): interior dihedral angle of the hull at the edge, in
      ``[0, pi]``; 0 for edges without hull faces (planar molecules, same-ray
      and center links),
    * ``radial`` (N,): ``|x_i - centroid|``.
    """
    s, t = edge_index
    v = _center(pos, batch)
    radial = v.norm(dim=-1)
    u = v / radial.clamp_min(1e-12).unsqueeze(-1)
    distance = (pos[t] - pos[s]).norm(dim=-1)
    has = wing_index[0] != s
    dihedral = torch.zeros_like(distance)
    if bool(has.any()):
        a, b = u[s[has]], u[t[has]]
        c, d = u[wing_index[0, has]], u[wing_index[1, has]]
        e = b - a
        n1 = torch.linalg.cross(e, c - a, dim=-1)
        n2 = torch.linalg.cross(d - a, e, dim=-1)
        # outward normals: the origin lies inside the hull
        n1 = n1 * torch.sign((n1 * a).sum(-1, keepdim=True))
        n2 = n2 * torch.sign((n2 * a).sum(-1, keepdim=True))
        # angle between the outward normals, via atan2 (stable near 0 and pi)
        between = torch.atan2(torch.linalg.vector_norm(torch.linalg.cross(n1, n2, dim=-1), dim=-1),
                              (n1 * n2).sum(-1))
        tau = math.pi - between
        dihedral = dihedral.index_put((has.nonzero().squeeze(-1),), tau)
    return distance, dihedral, radial


def schull_radius_graph(pos, r, batch=None, max_num_neighbors=32):
    """Union of a radius graph and the SCHull graph (Sec. 3.4 of the paper).

    Returns ``(edge_index, is_schull)``: the edges (both directions, no
    duplicates) and a mask marking those that are SCHull edges.
    """
    from ._compat import radius_graph

    rad = radius_graph(pos, r=r, batch=batch, max_num_neighbors=max_num_neighbors)
    hul = schull_graph(pos, batch)
    n = pos.size(0)
    key = torch.cat([rad[0] * n + rad[1], hul[0] * n + hul[1]])
    uniq, inv = torch.unique(key, return_inverse=True)
    is_schull = torch.zeros(len(uniq), dtype=torch.bool, device=pos.device)
    is_schull[inv[rad.size(1):]] = True
    return torch.stack([uniq // n, uniq % n]), is_schull
