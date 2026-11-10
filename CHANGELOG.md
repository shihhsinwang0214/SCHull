# Changelog

## 0.2.0

A usability release. The legacy API keeps working; see "Migrating" in the README.

### Added
- `schull_graph(pos)`: new, documented entry point that returns NumPy arrays
  `(edge_index, edge_attr, radial)` indexed like the input.
- `SCHullTransform`: PyTorch Geometric transform that adds `edge_index_hull`,
  `edge_attr_hull`, `posr` and `posc`, i.e. everything the `*CHA` models need.
  Works as a `pre_transform` for PyG's built-in `QM9` / `MD17` datasets.
- `SCHull.models`: the SchNet / DimeNet++ / SphereNet / ComENet / LEFTNet
  baselines and their SCHull (`*CHA`) variants are now importable after
  `pip install`, plus `SCHull.models.get_model(name)`.
- `SCHull.molecules.load_molecule(name)`: small example molecules.
- Tutorial notebooks, a test suite and GitHub Actions CI.

### Fixed
- `schull_graph` keeps atoms that sit on the centroid (e.g. the carbon of CH4);
  the legacy `get_schull` silently removed them and re-indexed the rest.
- Planar molecules (e.g. benzene): the convex hull is now the polygon of the
  directions. Before, Qhull's joggling added rotation-dependent diagonals, so
  the graph changed when the molecule was rotated.
- Atoms that lie on the same ray from the centroid are merged up to a
  tolerance (`merge_tol`), not only when their directions are bit-identical.
- Models no longer require `torch_scatter`, `torch_sparse` or `torch_cluster`
  (pure-PyTorch fallbacks; the extensions are still used when installed).
- NumPy 2 compatibility (`np.math` was removed).
- `torch.cross` now always uses `dim=-1` (the old call picked the wrong axis
  when a batch had exactly 3 edges).
- SphereNet/DimeNet++ used a global `device`, which failed on `cuda:1`, etc.
- `examples/md17_dataset.py` imported the removed `mol_unit_sphere` module.

### Changed
- `setup.py` replaced by `pyproject.toml`; `torch` is now an optional
  dependency (`pip install "SCHull[pyg]"` or `"SCHull[models]"`).
- `models/` moved to `SCHull/models/`; `md17_dataset.py` moved to `examples/`.
- Removed the unused duplicate `comenet_features.py` and committed `__pycache__`.
