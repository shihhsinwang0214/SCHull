"""Inputs of the *CHA models, derived from ``pos`` and the SCHull graph.

The models read three things for the SCHull branch:

* ``edge_index_hull``: the SCHull edges,
* ``edge_attr_hull``: ``[|u_t - u_s|, u_t - u_s]`` for each edge ``s -> t``,
  where ``u`` is the unit direction of an atom from its molecule's centroid
  (``u = 0`` for an atom on the centroid),
* ``posr``: the distance of each atom to the centroid.

Old preprocessed datasets that already store these attributes are used as
they are. Otherwise they are computed here: from ``data.schull_index`` if the
dataset was built with :class:`SCHull.SCHullTransform`, else the SCHull graph
is built on the fly.
"""

from __future__ import annotations

import torch

__all__ = ["centered_pos", "hull_inputs"]


def _center(pos, batch):
    if batch is None:
        return pos - pos.mean(dim=0, keepdim=True)
    from .._compat import scatter

    return pos - scatter(pos, batch, dim=0, reduce="mean")[batch]


def _get(data, key):
    try:
        return data[key] if key in data else None
    except (KeyError, AttributeError):
        return getattr(data, key, None)


def centered_pos(data):
    """``data.posc`` if present, else ``pos`` centered per molecule."""
    posc = _get(data, "posc")
    return posc if posc is not None else _center(data.pos, _get(data, "batch"))


def hull_inputs(data):
    """``(edge_index_hull, edge_attr_hull, posr)`` for a (batched) ``Data`` object."""
    ei, attr, r = _get(data, "edge_index_hull"), _get(data, "edge_attr_hull"), _get(data, "posr")
    if ei is not None and attr is not None and r is not None:
        return ei, attr, r  # preprocessed by the 0.x datasets
    pos, batch = data.pos, _get(data, "batch")
    ei = _get(data, "schull_index")
    if ei is None:
        from ..functional import schull_graph

        ei = schull_graph(pos, batch)
    v = _center(pos, batch)
    r = v.norm(dim=-1)
    u = torch.where(r.unsqueeze(-1) > 0, v / r.clamp_min(1e-12).unsqueeze(-1), torch.zeros_like(v))
    s, t = ei
    vec = u[t] - u[s]
    return ei, torch.cat([vec.norm(dim=-1, keepdim=True), vec], dim=1), r
