"""Pure-PyTorch replacements for the compiled PyG extensions.

The original model code depended on ``torch_scatter``, ``torch_sparse`` and
``torch_cluster``. Those packages need wheels that match your exact
PyTorch/CUDA version, which is the most common reason the code "does not
install". Everything here needs only ``torch`` (and ``torch_geometric`` for
``scatter``):

* If ``torch_scatter`` / ``torch_cluster`` are installed they are used, so
  existing setups behave exactly as before.
* Otherwise the pure-PyTorch versions below are used. They follow the same
  conventions (argument names, edge direction, tie-breaking of
  ``scatter_min`` on CPU).
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["scatter", "scatter_min", "radius_graph", "in_edges"]

# --------------------------------------------------------------------------
# scatter
# --------------------------------------------------------------------------
try:  # pragma: no cover - depends on the environment
    from torch_scatter import scatter as _ts_scatter
except ImportError:  # pragma: no cover
    _ts_scatter = None

try:  # pragma: no cover
    from torch_scatter import scatter_min as _ts_scatter_min
except ImportError:  # pragma: no cover
    _ts_scatter_min = None


def scatter(src: Tensor, index: Tensor, dim: int = -1, out=None,
            dim_size: int | None = None, reduce: str = "sum") -> Tensor:
    """``torch_scatter.scatter`` with the same signature (note ``dim=-1``)."""
    if _ts_scatter is not None:
        return _ts_scatter(src, index, dim=dim, out=out, dim_size=dim_size, reduce=reduce)
    if out is not None:
        raise NotImplementedError("`out=` is only supported with torch_scatter installed.")
    from torch_geometric.utils import scatter as _pyg_scatter

    if reduce == "add":
        reduce = "sum"
    return _pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)


def scatter_min(src: Tensor, index: Tensor, dim: int = -1,
                dim_size: int | None = None):
    """``torch_scatter.scatter_min`` for 1-D inputs.

    Returns ``(out, argmin)``. Empty segments get ``out = 0`` and
    ``argmin = src.numel()``; ties are broken by the first occurrence, as in
    the CPU kernel of ``torch_scatter``.
    """
    if _ts_scatter_min is not None:
        return _ts_scatter_min(src, index, dim=dim, dim_size=dim_size)
    if src.dim() != 1 or index.dim() != 1:
        raise NotImplementedError("pure-PyTorch scatter_min only supports 1-D inputs")
    n = src.numel()
    if dim_size is None:
        dim_size = int(index.max()) + 1 if n else 0
    big = torch.finfo(src.dtype).max if src.is_floating_point() else torch.iinfo(src.dtype).max
    out = src.new_full((dim_size,), big)
    out = out.scatter_reduce(0, index, src, reduce="amin", include_self=True)
    arange = torch.arange(n, device=src.device)
    candidate = torch.where(src == out[index], arange, torch.full_like(arange, n))
    arg = torch.full((dim_size,), n, dtype=torch.long, device=src.device)
    arg = arg.scatter_reduce(0, index, candidate, reduce="amin", include_self=True)
    out = torch.where(arg == n, torch.zeros_like(out), out)
    return out, arg


# --------------------------------------------------------------------------
# radius_graph
# --------------------------------------------------------------------------
try:  # pragma: no cover
    from torch_cluster import radius_graph as _tc_radius_graph
except ImportError:  # pragma: no cover
    _tc_radius_graph = None


def radius_graph(x: Tensor, r: float, batch: Tensor | None = None, loop: bool = False,
                 max_num_neighbors: int = 32, flow: str = "source_to_target",
                 **kwargs) -> Tensor:
    """``torch_cluster.radius_graph`` with the same conventions.

    Returns ``edge_index`` of shape ``(2, E)``. With ``flow="source_to_target"``
    ``edge_index[0]`` is the neighbour and ``edge_index[1]`` the center. At most
    ``max_num_neighbors`` neighbours (the closest ones) are kept per center.
    """
    if _tc_radius_graph is not None:
        return _tc_radius_graph(x, r, batch=batch, loop=loop,
                                max_num_neighbors=max_num_neighbors, flow=flow, **kwargs)
    n = x.size(0)
    if batch is None:
        batch = x.new_zeros(n, dtype=torch.long)
    centers, neighbors = [], []
    chunk = 2048
    with torch.no_grad():
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            d = torch.cdist(x[start:stop].detach(), x.detach())
            mask = (batch[start:stop, None] == batch[None, :]) & (d <= r)
            if not loop:
                rows = torch.arange(stop - start, device=x.device)
                mask[rows, rows + start] = False
            if mask.numel() and int(mask.sum(dim=1).max()) > max_num_neighbors:
                d = d.masked_fill(~mask, float("inf"))
                k = min(max_num_neighbors, n)
                knn = d.topk(k, dim=1, largest=False).indices
                keep = torch.zeros_like(mask)
                keep.scatter_(1, knn, True)
                mask &= keep
            c, nb = mask.nonzero(as_tuple=True)
            centers.append(c + start)
            neighbors.append(nb)
    center = torch.cat(centers) if centers else x.new_zeros(0, dtype=torch.long)
    neighbor = torch.cat(neighbors) if neighbors else x.new_zeros(0, dtype=torch.long)
    if flow == "source_to_target":
        return torch.stack([neighbor, center], dim=0)
    return torch.stack([center, neighbor], dim=0)


# --------------------------------------------------------------------------
# Triplets (replaces torch_sparse.SparseTensor in DimeNet++/SphereNet)
# --------------------------------------------------------------------------
def in_edges(nodes: Tensor, edge_index: Tensor, num_nodes: int):
    """Incoming edges of every node in ``nodes``.

    Equivalent to ``SparseTensor(row=i, col=j, value=arange(E))[nodes]`` with
    ``j, i = edge_index`` (edges ``j -> i``): returns ``(row, col, value)``
    where ``row[t]`` is the position in ``nodes``, ``col[t]`` the source node
    ``k`` of an edge ``k -> nodes[row[t]]`` and ``value[t]`` that edge's id.
    Within one node the edges are ordered by source index, as in CSR format.
    """
    j, i = edge_index
    device = edge_index.device
    perm = torch.argsort(i * num_nodes + j, stable=True)
    j_sorted = j[perm]
    deg = torch.bincount(i, minlength=num_nodes)
    ptr = torch.zeros(num_nodes + 1, dtype=torch.long, device=device)
    ptr[1:] = torch.cumsum(deg, dim=0)

    count = deg[nodes]
    row = torch.arange(nodes.numel(), device=device).repeat_interleave(count)
    first = torch.cumsum(count, dim=0) - count
    offset = torch.arange(int(count.sum()), device=device) - first.repeat_interleave(count)
    sel = ptr[nodes].repeat_interleave(count) + offset
    return row, j_sorted[sel], perm[sel]
