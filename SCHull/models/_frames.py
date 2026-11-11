"""Local-frame angles (theta, phi, tau) shared by ComENet and the *CHA hull features.

For an edge ``j -> i`` with edge vector ``v = vecs[e]`` these models describe the
position of ``j`` in a frame built from other neighbours of ``i`` (ComENet,
Wang et al. 2022), and a torsion ``tau`` between the reference neighbour of
``j`` and that of ``i``.

Version 0.2 and earlier picked "the nearest neighbour of i" as the reference
even when that neighbour *was* ``j``. ``phi`` was then the torsion between a
plane and a zero vector, i.e. ``atan2`` of rounding noise. The value changed
with the orientation, the hardware and the order of operations. Here the
references are always the nearest two neighbours of ``i`` *other than* ``j``
(and the nearest neighbour of ``j`` other than ``i`` for ``tau``). When a node
has too few neighbours the angle is set to a fixed value. The two
``tau`` features of the *CHA models are also computed from a normalized
cosine/sine; before, an unnormalized dot product was clipped to [-1, 1].
"""

from __future__ import annotations

import math

import torch

from .._compat import scatter_min

__all__ = ["k_nearest_edges", "frame_refs", "local_frame_angles"]


def k_nearest_edges(dist, node, num_nodes, k=3):
    """Ids of the ``k`` shortest edges at each node (grouped by ``node``).

    Returns a ``(num_nodes, k)`` long tensor; ``E`` (= number of edges) marks
    a missing entry.
    """
    E = dist.numel()
    d = dist.detach().clone()
    out = []
    for _ in range(k):
        _, arg = scatter_min(d, node, dim_size=num_nodes)
        out.append(arg)
        chosen = arg[arg < E]
        if chosen.numel():
            d[chosen] = float("inf")
    return torch.stack(out, dim=1)


def _first_valid(cands, valid, rank_wanted, E):
    rank = valid.long().cumsum(dim=1)
    sel = valid & (rank == rank_wanted)
    found = sel.any(dim=1)
    picked = (cands * sel).sum(dim=1)
    return torch.where(found, picked, torch.full_like(picked, E))


def frame_refs(edge_index, dist, num_nodes):
    """Reference edges for every edge ``e = (j -> i)``.

    Returns ``(r0, r1, rj)``: the nearest and second-nearest edges into ``i``
    that do not come from ``j``, and the nearest edge out of ``j`` that does
    not go to ``i``. ``E`` marks "none".
    """
    j, i = edge_index
    E = j.numel()
    eid = torch.arange(E, device=j.device)
    into_i = k_nearest_edges(dist, i, num_nodes, k=3)[i]       # edges (k -> i)
    from_j = k_nearest_edges(dist, j, num_nodes, k=2)[j]       # edges (j -> k)
    # the edge (j -> i) itself is the only edge into i from j, and the only edge out of j to i
    ok_i = (into_i != eid[:, None]) & (into_i < E)
    ok_j = (from_j != eid[:, None]) & (from_j < E)
    r0 = _first_valid(into_i, ok_i, 1, E)
    r1 = _first_valid(into_i, ok_i, 2, E)
    rj = _first_valid(from_j, ok_j, 1, E)
    return r0, r1, rj


def _gather(vecs, idx, E):
    safe = torch.where(idx < E, idx, torch.zeros_like(idx))
    return vecs[safe], idx < E


def _cross(a, b):
    return torch.linalg.cross(a, b, dim=-1)


def _snap(sin, tol):
    """Coplanar references give sin = +-rounding noise; make it exactly 0.

    Otherwise atan2 lands on either side of its branch cut and the
    ``phi < 0 -> phi + pi`` mapping turns 0 into pi at random. A common case:
    when i and j share their reference neighbour, the two torsion planes are
    the same plane.
    """
    return torch.where(sin.abs() < tol, torch.zeros_like(sin), sin)


def local_frame_angles(edge_index, vecs, dist, num_nodes, eps=None, snap=None):
    """theta, phi, (cos tau, sin tau) for every edge ``j -> i``.

    ``vecs[e]`` is the edge vector the caller uses as ``pos_ji`` (its sign
    convention is kept), ``dist`` decides which neighbours are nearest.
    Degenerate cases (missing reference, collinear points) give
    ``theta = phi = 0`` and ``tau = 0`` (cos 1, sin 0). Coplanar references
    give a sine of exactly 0 (``snap``), so phi and tau are exactly 0 or pi.
    ``eps`` (collinearity) and ``snap`` default to 1000 x the machine epsilon
    of ``vecs.dtype`` (1.2e-4 in float32, 2.2e-13 in float64).
    """
    E = vecs.size(0)
    # Tolerances follow the floating-point precision: in float32 a cross
    # product of (nearly) parallel vectors is ~1e-7, not 0.
    fine = 1e3 * torch.finfo(vecs.dtype).eps
    eps = fine if eps is None else eps
    snap = fine if snap is None else snap
    r0, r1, rj = frame_refs(edge_index, dist, num_nodes)
    pos_ji = vecs
    pos_i0, has0 = _gather(vecs, r0, E)
    pos_i1, has1 = _gather(vecs, r1, E)
    pos_jr, hasj = _gather(vecs, rj, E)
    zero = torch.zeros(E, dtype=vecs.dtype, device=vecs.device)

    # theta: angle between -pos_ji and the first reference of i
    one = torch.ones_like(zero)
    a = ((-pos_ji) * pos_i0).sum(dim=-1)
    b = _cross(-pos_ji, pos_i0).norm(dim=-1)
    # safe inputs where the angle is undefined, so atan2's gradient stays finite
    theta = torch.where(has0, torch.atan2(torch.where(has0, b, zero), torch.where(has0, a, one)), zero)

    # phi: torsion between the planes (j, i, r0) and (j, i, r1), mapped to [0, pi)
    dist_ji = pos_ji.norm(dim=-1).clamp_min(eps)
    p1 = _cross(-pos_ji, pos_i0)
    p2 = _cross(-pos_ji, pos_i1)
    n1, n2 = p1.norm(dim=-1), p2.norm(dim=-1)
    ok = has0 & has1 & (n1 > eps * dist_ji * pos_i0.norm(dim=-1)) & (n2 > eps * dist_ji * pos_i1.norm(dim=-1))
    den = (n1 * n2).clamp_min(eps)
    cos_phi = torch.where(ok, (p1 * p2).sum(dim=-1) / den, one)
    sin_phi = _snap(torch.where(ok, (_cross(p1, p2) * pos_ji).sum(dim=-1) / (dist_ji * den), zero), snap)
    phi = torch.atan2(sin_phi, cos_phi)
    phi = torch.where(phi < 0, phi + math.pi, phi)

    # tau: torsion between the reference of j and the (first) reference of i
    q1 = _cross(pos_ji, pos_jr)
    q2 = _cross(pos_ji, pos_i0)
    m1, m2 = q1.norm(dim=-1), q2.norm(dim=-1)
    ok = hasj & has0 & (m1 > eps * dist_ji * pos_jr.norm(dim=-1)) & (m2 > eps * dist_ji * pos_i0.norm(dim=-1))
    denom = (m1 * m2).clamp_min(eps)
    cos_tau = torch.where(ok, (q1 * q2).sum(dim=-1) / denom, one)
    sin_tau = _snap(torch.where(ok, (_cross(q1, q2) * pos_ji).sum(dim=-1) / (dist_ji * denom), zero), snap)
    return theta, phi, cos_tau.clamp(-1.0, 1.0), sin_tau.clamp(-1.0, 1.0)
