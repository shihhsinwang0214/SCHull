"""SCHull graph construction, following the paper.

Wang, Huang, Baker, Sun, Tang, Wang. *A Theoretically-Principled Sparse,
Connected, and Rigid Graph Representation of Molecules*. ICLR 2025.

What the paper specifies (and where):

* Sec. 3.1 -- center = uniform mean of the points; project every point
  radially onto the unit sphere; the SCHull edges are the edges of the convex
  hull of the projected points (its 1-skeleton).
* Eq. (5) -- edge features ``(|x_i - x_j|, tau_ij)`` with ``tau_ij`` the
  dihedral angle between the two hull faces at the edge; node feature
  ``|x_i - x_bar|``. Theorem 3.6: with these, a maximally expressive
  one-layer GNN distinguishes any two non-isomorphic generic point clouds.
* App. D -- a point on the center connects to its nearest neighbour(s); of
  several points on the same ray, the farthest one represents the ray in the
  hull and the others connect to it.
* App. E -- a planar point cloud gives a polygon; its dihedral angles are 0.

What this package defines (the paper is silent):

* tolerances, all relative, so they do not depend on the length unit;
* collinear point clouds: the two rays are connected;
* hull faces that are not triangles (four or more coplanar projected points,
  e.g. symmetric molecules): Qhull triangulates them, which would add
  orientation-dependent diagonals. Triangles with the same plane are merged so
  that only true edges of the polytope remain;
* ``tau`` is the interior dihedral angle, ``pi`` minus the angle between the
  outward face normals, in ``[0, pi]`` and unsigned (so it is also invariant
  under reflections). It tends to 0 at the rim of an almost flat hull, which
  matches App. E.

Only NumPy and SciPy are needed here.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

__all__ = ["SCHullGraph", "build", "HULL", "SAME_RAY", "CENTER"]

#: ``SCHullGraph.kind`` values
HULL, SAME_RAY, CENTER = 0, 1, 2


class SCHullGraph(NamedTuple):
    """Result of :func:`build`. Indices refer to the rows of the input.

    Attributes:
        edge_index: ``(2, E)`` int64, directed edges, both directions present.
        distance: ``(E,)`` ``|x_t - x_s|`` (Eq. 5).
        dihedral: ``(E,)`` dihedral angle ``tau`` at the edge, in ``[0, pi]``
            (Eq. 5); 0 for planar/collinear inputs and for same-ray and center
            links.
        radial: ``(N,)`` ``|x_i - x_bar|`` (Eq. 5).
        kind: ``(E,)`` :data:`HULL` (0), :data:`SAME_RAY` (1) or :data:`CENTER` (2).
        wings: ``(E, 2)`` the third vertex of each of the two hull triangles
            that share the edge, ``-1`` if the edge has no hull faces. Used to
            recompute ``dihedral`` differentiably (:func:`SCHull.schull_features`).
        info: what happened: ``case`` ("3d", "planar", "collinear" or None),
            ``center`` (indices of center points), ``rays_merged`` (points
            attached to a ray representative), ``faces`` (number of hull faces).
    """

    edge_index: np.ndarray
    distance: np.ndarray
    dihedral: np.ndarray
    radial: np.ndarray
    kind: np.ndarray
    wings: np.ndarray
    info: dict

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


def _union_find(n, pairs):
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(a) for a in range(n)])


def _polygon(dirs):
    _, _, vt = np.linalg.svd(dirs, full_matrices=False)
    xy = dirs @ vt[:2].T
    order = np.argsort(np.arctan2(xy[:, 1], xy[:, 0]), kind="stable")
    e = np.stack([order, np.roll(order, -1)], 1)
    if len(dirs) == 2:
        e = e[:1]
    return e, np.zeros(len(e)), -np.ones((len(e), 2), dtype=np.int64)


def _hull_skeleton(dirs, coplanar_tol):
    """True edges of the convex polytope of `dirs` with interior dihedral angles."""
    try:
        hull = ConvexHull(dirs)
    except QhullError:
        hull = ConvexHull(dirs, qhull_options="QJ")
    simp, normals, offset, nbr = hull.simplices, hull.equations[:, :3], hull.equations[:, 3], hull.neighbors
    F = len(simp)
    f = np.repeat(np.arange(F), 3)
    k = np.tile(np.arange(3), F)
    g = nbr[f, k]
    cos = np.einsum("ij,ij->i", normals[f], normals[g])
    # Merge coplanar triangles into faces (Qhull triangulates non-triangular
    # faces): g's far vertex lies on f's plane.
    far = simp[g].sum(1) - simp[f, (k + 1) % 3] - simp[f, (k + 2) % 3]
    off_plane = np.abs(np.einsum("ij,ij->i", normals[f], dirs[far]) + offset[f])
    co = (f < g) & (off_plane <= coplanar_tol)
    face = _union_find(F, zip(f[co], g[co])) if co.any() else np.arange(F)
    # neighbors[f][k] is the facet opposite vertex k, sharing edge (tri[k+1], tri[k+2])
    keep = (f < g) & (face[f] != face[g])
    f, k, g, cos = f[keep], k[keep], g[keep], cos[keep]
    a, b = simp[f, (k + 1) % 3], simp[f, (k + 2) % 3]
    c_f = simp[f, k]
    c_g = simp[g].sum(1) - a - b
    edges = np.sort(np.stack([a, b], 1), axis=1)
    tau = np.pi - np.arccos(np.clip(cos, -1.0, 1.0))
    wings = np.stack([c_f, c_g], 1)
    edges, first = np.unique(edges, axis=0, return_index=True)
    tau, wings = tau[first], wings[first]
    edges = edges.astype(np.int64)
    missing = np.setdiff1d(np.arange(len(dirs)), edges.ravel())
    if len(missing):  # numerically interior point: tie it to its nearest direction
        others = np.setdiff1d(np.arange(len(dirs)), missing)
        _, nn = cKDTree(dirs[others]).query(dirs[missing])
        extra = np.stack([missing, others[nn]], 1)
        edges = np.concatenate([edges, extra])
        tau = list(tau) + [0.0] * len(extra)
        wings = list(wings) + [(-1, -1)] * len(extra)
    return edges, np.asarray(tau, float), np.asarray(wings, dtype=np.int64).reshape(-1, 2), len(np.unique(face))


def build(pos, *, center_tol: float = 1e-6, ray_tol: float = 1e-9,
          coplanar_tol: float = 1e-9) -> SCHullGraph:
    """Build the SCHull graph of one point cloud (e.g. one molecule).

    Args:
        pos: ``(N, 3)`` coordinates, a NumPy array or a torch tensor.
        center_tol: a point with ``|x_i - x_bar| <= center_tol * max_j |x_j - x_bar|``
            is on the center (App. D).
        ray_tol: two points whose unit directions differ by at most ``ray_tol``
            are on the same ray (App. D).
        coplanar_tol: two adjacent hull triangles belong to the same face when
            the far vertex of one lies within ``coplanar_tol`` of the other's
            plane (on the unit sphere); the directions are planar (collinear)
            when their third (second) singular value is at most
            ``coplanar_tol`` times the first (App. E).

    Returns:
        SCHullGraph

    Example:
        >>> import numpy as np
        >>> from SCHull import build
        >>> cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        >>> g = build(cube)
        >>> g.num_edges // 2, round(float(np.degrees(g.dihedral[0])), 1)
        (12, 90.0)
    """
    if hasattr(pos, "detach"):  # torch.Tensor, without importing torch
        pos = pos.detach().cpu().numpy()
    pos = np.asarray(pos, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"pos must have shape (N, 3), got {tuple(pos.shape)}. Pass one point cloud at a time.")
    if not np.all(np.isfinite(pos)):
        raise ValueError("pos contains NaN or inf.")
    n = len(pos)
    v = pos - pos.mean(0) if n else pos
    r = np.linalg.norm(v, axis=1)
    scale = r.max() if n else 0.0
    info = {"n": n, "center": [], "rays_merged": 0, "case": None}
    pairs, kinds, taus, wings = [], [], [], []

    shell = np.flatnonzero(r > center_tol * scale) if scale > 0 else np.zeros(0, int)
    center = np.setdiff1d(np.arange(n), shell)
    info["center"] = center.tolist()

    if len(shell):
        u = v[shell] / r[shell, None]
        ray = _union_find(len(shell), cKDTree(u).query_pairs(ray_tol)) if len(shell) > 1 else np.zeros(1, int)
        # representative of each ray = farthest point (ties: smallest index)
        reps = {}
        for k, g in enumerate(ray):
            i = shell[k]
            if g not in reps or r[i] > r[reps[g]]:
                reps[g] = i
        rep_atoms = np.array(sorted(reps.values()))
        for k, g in enumerate(ray):
            i = shell[k]
            if i != reps[g]:
                pairs.append((i, reps[g])); kinds.append(SAME_RAY); taus.append(0.0); wings.append((-1, -1))
        info["rays_merged"] = len(shell) - len(rep_atoms)

        dirs = v[rep_atoms] / r[rep_atoms, None]
        m = len(dirs)
        if m >= 2:
            s = np.linalg.svd(dirs, compute_uv=False)
            if m == 2 or s[1] <= coplanar_tol * s[0]:
                info["case"] = "collinear"          # package rule: connect the rays
                e, t, w = _polygon(dirs)
            elif m == 3 or s[2] <= coplanar_tol * s[0]:
                info["case"] = "planar"             # App. E: polygon, dihedral 0
                e, t, w = _polygon(dirs)
            else:
                info["case"] = "3d"
                e, t, w, info["faces"] = _hull_skeleton(dirs, coplanar_tol)
            w = np.where(w >= 0, rep_atoms[np.maximum(w, 0)], -1)
            for (a, b), ta, wi in zip(e, t, w):
                pairs.append((rep_atoms[a], rep_atoms[b])); kinds.append(HULL); taus.append(ta); wings.append(tuple(wi))

    # App. D: a center point connects to its nearest neighbour(s)
    if len(center) and n > 1:
        d = np.linalg.norm(pos[center, None] - pos[None], axis=-1)
        d[np.arange(len(center)), center] = np.inf
        for k, i in enumerate(center):
            best = d[k].min()
            for j in np.flatnonzero(d[k] <= best * (1 + 1e-9)):
                pairs.append((i, j)); kinds.append(CENTER); taus.append(0.0); wings.append((-1, -1))

    if not pairs:
        z = np.zeros(0)
        return SCHullGraph(np.zeros((2, 0), np.int64), z, z, r, np.zeros(0, np.int64), np.zeros((0, 2), np.int64), info)

    p = np.array(pairs, dtype=np.int64)
    p = np.sort(p, axis=1)
    _, first = np.unique(p, axis=0, return_index=True)  # a center link may duplicate another edge
    first = np.sort(first)
    p, kinds = p[first], np.array(kinds)[first]
    taus, wings = np.array(taus)[first], np.array(wings, dtype=np.int64).reshape(-1, 2)[first]
    src = np.concatenate([p[:, 0], p[:, 1]])
    dst = np.concatenate([p[:, 1], p[:, 0]])
    order = np.lexsort((dst, src))
    rep = lambda a: np.concatenate([a, a])[order]
    ei = np.stack([src[order], dst[order]])
    return SCHullGraph(
        edge_index=ei,
        distance=np.linalg.norm(pos[ei[1]] - pos[ei[0]], axis=1),
        dihedral=rep(taus),
        radial=r,
        kind=rep(kinds),
        wings=rep(wings),
        info=info,
    )
