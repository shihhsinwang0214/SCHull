"""Core SCHull graph construction.

The SCHull graph of a 3D point cloud (e.g. the atoms of a molecule) is built in
three steps:

1. Center the point cloud at its centroid.
2. Project every point onto the unit sphere (its *direction* from the centroid).
   Points that share a direction (up to ``merge_tol``) are merged into one
   spherical point; points that sit on the centroid have no direction.
3. Take the convex hull of the spherical points. Every hull edge between two
   directions connects *all* atoms that project onto those two directions.

The resulting graph is sparse (``O(N)`` edges), connected, and - together with
the radial distances ``|x_i - centroid|`` - rigid, i.e. it determines the
geometry up to rotations and reflections. See Wang et al., ICLR 2025.

Only NumPy and SciPy are needed for this module.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

__all__ = ["SCHullGraph", "schull_graph"]


class SCHullGraph(NamedTuple):
    """Output of :func:`schull_graph`.

    Attributes
    ----------
    edge_index : np.ndarray, shape (2, E), int64
        Directed edges ``(source, target)``. Both directions of every edge are
        present, so the graph is already undirected. Indices refer to the rows
        of the *input* array (no point is ever dropped or reordered).
    edge_attr : np.ndarray, shape (E, 4), float64
        Geometric edge features computed on the unit sphere. For an edge
        ``s -> t`` with unit directions ``u_s`` and ``u_t``::

            edge_attr[e] = [ |u_t - u_s|,  (u_t - u_s)_x,  (u_t - u_s)_y,  (u_t - u_s)_z ]

        For collinear inputs (all directions on one line) the first column is
        set to 0, matching the original implementation.
    radial : np.ndarray, shape (N,), float64
        Distance of every point to the centroid, ``|x_i - mean(x)|``.
    """

    edge_index: np.ndarray
    edge_attr: np.ndarray
    radial: np.ndarray

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


def _to_numpy_positions(pos) -> np.ndarray:
    if hasattr(pos, "detach"):  # torch.Tensor, without importing torch
        pos = pos.detach().cpu().numpy()
    pos = np.asarray(pos, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(
            f"`pos` must have shape (N, 3), got {tuple(pos.shape)}. "
            "Pass one molecule / point cloud at a time."
        )
    if not np.all(np.isfinite(pos)):
        raise ValueError("`pos` contains NaN or inf.")
    return pos


def _merge_directions(u: np.ndarray, merge_tol: float):
    """Group unit vectors that coincide up to ``merge_tol``.

    Returns ``(dirs, group)`` where ``dirs`` holds one representative unit
    vector per group (sorted lexicographically, as ``np.unique`` would) and
    ``group[k]`` is the group of ``u[k]``.
    """
    uniq, inverse = np.unique(u, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    m = len(uniq)
    if m == 1 or merge_tol <= 0:
        return uniq, inverse

    # Union-find over near-identical directions.
    parent = np.arange(m)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in cKDTree(uniq).query_pairs(merge_tol):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(a) for a in range(m)])
    if np.all(roots == np.arange(m)):
        return uniq, inverse

    keep, relabel = np.unique(roots, return_inverse=True)
    # `keep` are the smallest members of each group, i.e. the representatives
    # stay in lexicographic order.
    return uniq[keep], relabel.reshape(-1)[inverse]


def _polygon_edges(dirs: np.ndarray) -> np.ndarray:
    """Hull of directions lying (numerically) on a great circle: a polygon."""
    # Best-fit plane through the origin.
    _, _, vt = np.linalg.svd(dirs, full_matrices=False)
    xy = dirs @ vt[:2].T
    order = np.argsort(np.arctan2(xy[:, 1], xy[:, 0]), kind="stable")
    return np.stack([order, np.roll(order, -1)], axis=1)


def _sphere_hull_edges(dirs: np.ndarray) -> np.ndarray:
    hull = ConvexHull(dirs, qhull_options="QJ")
    s = hull.simplices
    e = np.concatenate([s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]], axis=0)
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0)

    # All points on a sphere are extreme points, so every direction should be
    # a hull vertex. Guard against numerical corner cases anyway, so that the
    # graph stays connected.
    missing = np.setdiff1d(np.arange(len(dirs)), hull.vertices)
    if len(missing):
        warnings.warn(
            f"{len(missing)} direction(s) were not hull vertices; connecting them "
            "to their nearest neighbour on the sphere.",
            RuntimeWarning,
            stacklevel=3,
        )
        present = np.setdiff1d(np.arange(len(dirs)), missing)
        _, nn = cKDTree(dirs[present]).query(dirs[missing])
        extra = np.sort(np.stack([missing, present[nn]], axis=1), axis=1)
        e = np.unique(np.concatenate([e, extra]), axis=0)
    return e


def _direction_edges(dirs: np.ndarray, rank: int) -> np.ndarray:
    """Undirected edges between directions, shape (P, 2)."""
    m = len(dirs)
    if m == 1:
        return np.zeros((0, 2), dtype=np.int64)
    if m == 2:
        return np.array([[0, 1]], dtype=np.int64)
    if m == 3:
        return np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int64)
    if rank >= 3:
        return _sphere_hull_edges(dirs)
    # Planar (rank 2) or nearly collinear inputs: the convex hull is a polygon.
    # (A 3D hull of coplanar points would add arbitrary, rotation-dependent
    # diagonals.)
    return np.sort(_polygon_edges(dirs), axis=1)


def schull_graph(pos, tol: float = 1e-2, merge_tol: float = 1e-6) -> SCHullGraph:
    """Build the SCHull graph of one point cloud.

    Parameters
    ----------
    pos : array-like or torch.Tensor, shape (N, 3)
        Coordinates (e.g. atom positions in Angstrom).
    tol : float, default 1e-2
        Points closer than ``tol`` to the centroid have no direction and get
        no SCHull edges (they are still part of the graph, see Notes). Also
        used as the tolerance for detecting planar / collinear inputs.
    merge_tol : float, default 1e-6
        Two points whose unit directions differ by less than ``merge_tol``
        are treated as lying on the same ray from the centroid.

    Returns
    -------
    SCHullGraph
        Named tuple ``(edge_index, edge_attr, radial)``; see
        :class:`SCHullGraph`.

    Notes
    -----
    * Indices always refer to the input order. Unlike the legacy
      :meth:`SCHull.get_schull`, points at the centroid are **not** removed;
      they simply have no SCHull edges. Combine SCHull with a radius graph
      (as all the models in :mod:`SCHull.models` do) to connect them.
    * Points on the same ray are connected to the same neighbours but not to
      each other.
    * The result is invariant to rotations, translations and reflections of
      ``pos`` and equivariant to permutations of the points.

    Examples
    --------
    >>> import numpy as np
    >>> from SCHull import schull_graph
    >>> pos = np.random.default_rng(0).normal(size=(12, 3))
    >>> g = schull_graph(pos)
    >>> g.edge_index.shape[0], g.edge_attr.shape[1], g.radial.shape
    (2, 4, (12,))
    """
    pos = _to_numpy_positions(pos)
    n = len(pos)
    centered = pos - pos.mean(axis=0) if n else pos
    radial = np.linalg.norm(centered, axis=1)

    empty = SCHullGraph(
        edge_index=np.zeros((2, 0), dtype=np.int64),
        edge_attr=np.zeros((0, 4), dtype=np.float64),
        radial=radial,
    )
    on_shell = np.flatnonzero(radial > tol)
    if len(on_shell) < 2:
        return empty

    u = centered[on_shell] / radial[on_shell, None]
    dirs, group = _merge_directions(u, merge_tol)
    rank = int(np.linalg.matrix_rank(dirs, tol=tol))
    pairs = _direction_edges(dirs, rank)
    if len(pairs) == 0:
        return empty

    # Expand direction edges to atom edges (both orientations).
    order = np.argsort(group, kind="stable")
    counts = np.bincount(group, minlength=len(dirs))
    starts = np.concatenate([[0], np.cumsum(counts)])
    members = [on_shell[order[starts[g] : starts[g + 1]]] for g in range(len(dirs))]

    src, dst, sdir, tdir = [], [], [], []
    for a, b in pairs:
        ma, mb = members[a], members[b]
        ia = np.repeat(ma, len(mb))
        ib = np.tile(mb, len(ma))
        src += [ia, ib]
        dst += [ib, ia]
        sdir += [np.full(len(ia), a), np.full(len(ia), b)]
        tdir += [np.full(len(ia), b), np.full(len(ia), a)]
    src, dst = np.concatenate(src), np.concatenate(dst)
    sdir, tdir = np.concatenate(sdir), np.concatenate(tdir)

    perm = np.lexsort((dst, src))
    src, dst, sdir, tdir = src[perm], dst[perm], sdir[perm], tdir[perm]

    vec = dirs[tdir] - dirs[sdir]
    length = np.linalg.norm(vec, axis=1) if rank != 1 else np.zeros(len(vec))

    return SCHullGraph(
        edge_index=np.stack([src, dst]).astype(np.int64),
        edge_attr=np.concatenate([length[:, None], vec], axis=1),
        radial=radial,
    )
