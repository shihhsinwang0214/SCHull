# Changelog

## 0.3.0

Rebuilt around the paper's definitions. Each feature below cites the paper.
The legacy builders are unchanged.

### Added
- `SCHull.build(pos)`: the SCHull graph as defined in the paper, with the
  Eq. (5) features `distance`, `dihedral` (tau) and `radial`. It also returns
  `kind` (hull edge / same-ray link / center link), `wings` (vertices of the
  two hull triangles at each edge) and `info` (which special cases occurred).
  Needs only numpy + scipy.
- `SCHull.schull_graph(pos, batch)`: batched, used like `radius_graph`.
- `SCHull.schull_radius_graph(pos, r, batch)`: the union of a radius graph and
  SCHull from Sec. 3.4, returning a mask of the SCHull edges.
- `SCHull.schull_features(pos, edge_index, wing_index, batch)`: the Eq. (5)
  features, differentiable w.r.t. `pos`.
- `SCHull.SCHullInteractionGraph`: drop-in `interaction_graph` for PyG's
  SchNet and similar models.
- `SCHull().get_schull_unit(pos)`: the SCHull4Science builder (protein
  experiments), verbatim, next to the existing `get_schull`.
- `experiments/proteins`: the protein experiments (Fold, Reaction, LBA)
  formerly in SCHull4Science. `experiments/molecules`: the MD17 dataset.

### Changed (graph construction; legacy builders unaffected)
- Atoms on the centroid connect to their nearest neighbour(s) (App. D). Before,
  they had no SCHull edge (0.2) or were removed (0.1).
- Atoms on the same ray: the farthest one represents the ray in the hull and
  the others connect to it (App. D). Before, they copied the representative's
  neighbours and were not connected to it.
- Hull faces with four or more corners (symmetric molecules such as cubane) are
  no longer triangulated, so only true polytope edges remain. Qhull's
  triangulation gave orientation-dependent diagonals: a cube gave 13 different
  graphs over 20 rotations.
- `SCHullTransform` now stores `schull_index`, `schull_wing_index`,
  `schull_kind`, `schull_dist`, `schull_dihedral` and `posr`.
- The `*CHA` models derive their hull inputs from `pos` and `schull_index`, or
  build the graph on the fly. 0.1/0.2 datasets with `edge_index_hull`,
  `edge_attr_hull` and `posr` still work.

### Fixed (models; changes their outputs)
- Local-frame angles (ComENet, ComENetCHA, and the hull features of every
  `*CHA` model). The reference neighbour of an edge `j -> i` could be `j`
  itself, which made `phi` the torsion between a plane and a zero vector, i.e.
  rounding noise. References are now the nearest two neighbours of `i` other
  than `j`. Coplanar references give an exact 0/pi instead of a random sign.
  The two `tau` features of the `*CHA` models are now computed from a
  normalized cosine and sine; before, an unnormalized dot product was clipped
  to [-1, 1].
- SphereNet / SphereNetCHA: the self-reference torsion (`k_n == k_t`) is set to
  2*pi, its exact value, instead of atan2 of rounding noise.
- The collinearity and coplanarity tolerances of these angles scale with the
  dtype (1000 x machine epsilon), because in float32 a cross product of
  parallel vectors is about 1e-7, not 0.
- Effect on QM9 (HOMO-LUMO gap, 3k training molecules): the same molecule,
  rotated, used to get predictions that differed by 24-113 meV on average
  (SchNetCHA, ComENetCHA, LEFTNetCHA). Now the difference is 0.03-0.8 meV.
  Test MAE stayed the same or improved (ComENetCHA 334 -> 309 meV, mean of
  2 seeds).
- All ten models are now invariant to rotations and translations in the tests.
  Before, seven failed. Retrained models will differ slightly from the
  published numbers.

### Moved
- `SCHull/schull.py` -> `SCHull/legacy.py` (`SCHull.schull` still works).
- `SCHull/models/_compat.py` -> `SCHull/_compat.py`.
- `examples/md17_dataset.py` -> `experiments/molecules/md17_dataset.py`.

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
