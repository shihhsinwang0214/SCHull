"""Quick matplotlib views of a SCHull graph (``pip install matplotlib``)."""

from __future__ import annotations

import numpy as np

from .geometry import build

__all__ = ["plot_molecule", "plot_sphere"]

# Conventional CPK-style element colours; unknown elements are drawn grey.
_ELEMENT_COLORS = {1: "#d9d9d9", 6: "#404040", 7: "#2f5fd0", 8: "#e0322b", 9: "#36b236",
                   15: "#ff8000", 16: "#e6c000", 17: "#1ff01f"}
_ELEMENT_SIZES = {1: 40}
_EDGE_COLOR = "#2a78d6"


def _axes3d(ax):
    if ax is None:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(projection="3d")
    return ax


def _undirected(edge_index):
    e = np.asarray(edge_index)
    return e[:, e[0] < e[1]]


def _style(ax, title, elev=None, azim=None):
    if elev is not None or azim is not None:
        ax.view_init(elev=elev, azim=azim)
    # equal data scale on all axes: cubic limits + cubic box
    lims = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    center, half = lims.mean(axis=1), (lims[:, 1] - lims[:, 0]).max() / 2
    ax.set_xlim3d(center[0] - half, center[0] + half)
    ax.set_ylim3d(center[1] - half, center[1] + half)
    ax.set_zlim3d(center[2] - half, center[2] + half)
    try:
        ax.set_box_aspect((1, 1, 1), zoom=1.3)
    except TypeError:  # pragma: no cover - matplotlib < 3.6
        ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=11)


def plot_molecule(pos, z=None, graph=None, ax=None, title="SCHull edges", edge_color=_EDGE_COLOR,
                  elev=None, azim=None):
    """Draw atoms and SCHull edges in 3D.

    Parameters
    ----------
    pos : (N, 3) array
    z : (N,) atomic numbers, optional (used for colours)
    graph : SCHullGraph, optional. Computed with :func:`SCHull.build` if omitted.
    ax : matplotlib 3D axes, optional
    elev, azim : viewing angles passed to ``ax.view_init``
    """
    pos = np.asarray(pos, dtype=float)
    graph = build(pos) if graph is None else graph
    ax = _axes3d(ax)
    for a, b in _undirected(graph.edge_index).T:
        ax.plot(*pos[[a, b]].T, color=edge_color, lw=1.2, alpha=0.8)
    z = np.zeros(len(pos), dtype=int) if z is None else np.asarray(z)
    colors = [_ELEMENT_COLORS.get(int(k), "#8c8c8c") for k in z]
    sizes = [_ELEMENT_SIZES.get(int(k), 110) for k in z]
    ax.scatter(*pos.T, c=colors, s=sizes, edgecolors="#0b0b0b", linewidths=0.6, depthshade=False)
    _style(ax, title, elev, azim)
    return ax


def plot_sphere(pos, z=None, graph=None, ax=None, title="Directions on the unit sphere",
                edge_color=_EDGE_COLOR, elev=None, azim=None):
    """Draw the unit-sphere projection and its hull edges (center points are left out)."""
    pos = np.asarray(pos, dtype=float)
    graph = build(pos) if graph is None else graph
    ax = _axes3d(ax)
    centered = pos - pos.mean(0)
    on = np.ones(len(pos), bool)
    on[graph.info["center"]] = False
    u = np.zeros_like(centered)
    u[on] = centered[on] / graph.radial[on, None]

    t, p = np.meshgrid(np.linspace(0, np.pi, 30), np.linspace(0, 2 * np.pi, 30))
    ax.plot_wireframe(np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t),
                      color="#b0afa8", lw=0.3, alpha=0.5)
    for a, b in _undirected(graph.edge_index).T:
        if on[a] and on[b]:
            ax.plot(*u[[a, b]].T, color=edge_color, lw=1.2)
    z = np.zeros(len(pos), dtype=int) if z is None else np.asarray(z)
    colors = [_ELEMENT_COLORS.get(int(k), "#8c8c8c") for k in z[on]]
    ax.scatter(*u[on].T, c=colors, s=45, edgecolors="#0b0b0b", linewidths=0.6, depthshade=False)
    _style(ax, title, elev, azim)
    return ax
