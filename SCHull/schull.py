"""Backward-compatible alias of :mod:`SCHull.legacy` (``from SCHull.schull import SCHull``)."""

from .legacy import *  # noqa: F401,F403
from .legacy import SCHull, Qhull, build_adjacency_list  # noqa: F401
