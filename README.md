# SCHull

**Sparse, Connected and rigid graphs for 3D molecules and point clouds, built from a convex Hull.**

[![tests](https://github.com/shihhsinwang0214/SCHull/actions/workflows/tests.yml/badge.svg)](https://github.com/shihhsinwang0214/SCHull/actions/workflows/tests.yml)

This repository accompanies the ICLR 2025 oral paper
**[A Theoretically-Principled Sparse, Connected, and Rigid Graph Representation of Molecules](https://openreview.net/forum?id=OIvg3MqWX2)**
by [Shih-Hsin Wang](https://shihhsinwang0214.github.io/persnoal_website/)\*, Yuhao Huang\*, Justin Baker, Yuan-En Sun, Qi Tang and Bao Wang.
📄 [Slides](https://shihhsinwang0214.github.io/persnoal_website/assets/ICLR25/ICLR_2025_oral_slides.pdf) · 🧵 [Poster](https://shihhsinwang0214.github.io/persnoal_website/assets/ICLR25/ICLR_2025_oral_poster.pdf)

<p align="center"><img src="docs/assets/aspirin_schull.png" width="640" alt="Aspirin with its SCHull edges, and the convex hull of the atom directions on the unit sphere"></p>

**How it works.** Center the molecule at its centroid, project every atom onto the unit
sphere, and take the convex hull of the projected points. The hull edges are the SCHull
edges (Sec. 3.1). The graph is

* **sparse**: at most `3N − 6` edges for atoms in general position (Prop. 3.1);
* **connected**: every atom is reached, however far apart the atoms are (Cor. 3.2, App. D);
* **rigid**: edge lengths, dihedral angles and distances to the centroid determine the
  geometry up to rotations and reflections (Thm. 3.6);
* **invariant**: rotating, reflecting, translating or reordering the atoms gives the same graph.

SCHull is a graph *construction*, like a radius graph or a kNN graph. You can add it to
any 3D GNN, which is what the paper does (Sec. 3.4).

---

## Installation

```bash
# graph construction only (numpy + scipy)
pip install "git+https://github.com/shihhsinwang0214/SCHull.git"

# + PyTorch / PyTorch Geometric helpers and the GNN models
pip install torch            # pick the build for your machine: https://pytorch.org
pip install "SCHull[models] @ git+https://github.com/shihhsinwang0214/SCHull.git"
```

No `torch_scatter`, `torch_sparse`, `torch_cluster` or `pyg-lib` needed. These wheels must
match your exact PyTorch/CUDA version. `torch_scatter` and `torch_cluster` are used if they
are installed, and pure-PyTorch code is used otherwise.

---

## Quick start

Pick the level you need.

### 1. The graph and the paper's features (NumPy)

```python
import SCHull
from SCHull.molecules import load_molecule   # a few bundled example molecules

z, pos = load_molecule("aspirin")             # pos: (N, 3), e.g. in Angstrom
g = SCHull.build(pos)

g.edge_index    # (2, 114) directed edges, both directions, indices = rows of pos
g.distance      # (114,)   |x_t - x_s|                       Eq. (5)
g.dihedral      # (114,)   dihedral angle of the hull at the edge, in [0, pi]   Eq. (5)
g.radial        # (21,)    |x_i - centroid|                  Eq. (5)
g.kind          # (114,)   0 hull edge, 1 same-ray link, 2 center link (App. D)
```

### 2. One line in any PyTorch model

`schull_graph` is used like `torch_geometric.nn.radius_graph`:

```python
edge_index = SCHull.schull_graph(pos, batch)
# Sec. 3.4: a small radius graph plus SCHull
edge_index, is_schull = SCHull.schull_radius_graph(pos, r=2.0, batch=batch)
```

Models that take an `interaction_graph`, such as PyG's SchNet, need no other change:

```python
from torch_geometric.nn.models import SchNet

model = SchNet(cutoff=2.0, interaction_graph=SCHull.SCHullInteractionGraph(cutoff=2.0))
energy = model(batch.z, batch.pos, batch.batch)
```

### 3. Cache the graphs for training

Convex hulls are computed on the CPU, about 1 ms per QM9 molecule. Compute them once with
a `pre_transform`:

```python
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader

dataset = QM9("data/QM9", pre_transform=SCHull.SCHullTransform())
loader = DataLoader(dataset[:110_000], batch_size=32, shuffle=True)
```

The transform adds `schull_index`, `schull_wing_index`, `schull_kind`, `schull_dist`,
`schull_dihedral` and `posr`. PyG offsets the index attributes correctly when it batches
molecules. `SCHull.schull_features(pos, schull_index, schull_wing_index, batch)` recomputes
the Eq. (5) features from `pos`, differentiably, for models trained on forces.

### 4. The paper's models

```python
from SCHull.models import SchNetCHA

model = SchNetCHA(cutoff=5.0, num_layers=4, hidden_channels=128)
for batch in loader:
    pred = model(batch).squeeze(-1)              # one prediction per molecule
    loss = (pred - batch.y[:, 4]).abs().mean()   # QM9 target 4 = HOMO-LUMO gap
```

The `*CHA` models read `schull_index` if the dataset has it, and otherwise build the
graph on the fly.

---

## Tutorials

| notebook | what you learn |
|---|---|
| [`tutorials/01_schull_basics.ipynb`](tutorials/01_schull_basics.ipynb) | build and plot the graph; check that it is sparse, connected, invariant and rigid; the special cases |
| [`tutorials/02_pyg_and_models.ipynb`](tutorials/02_pyg_and_models.ipynb) | add SCHull to an existing model in one line, cache it with `SCHullTransform`, train a `*CHA` model |

Both notebooks are stored with their outputs, so you can read them on GitHub.

---

## Models

| backbone | baseline | with SCHull | paper |
|---|---|---|---|
| SchNet | `SchNet` | `SchNetCHA` | [Schütt et al. 2017](https://arxiv.org/abs/1706.08566) |
| DimeNet++ | `DimeNetPP` | `DimeNetPPCHA` | [Gasteiger et al. 2020](https://arxiv.org/abs/2011.14115) |
| SphereNet | `SphereNet` | `SphereNetCHA` | [Liu et al. 2022](https://openreview.net/forum?id=givsRXsOt9r) |
| ComENet | `ComENet` | `ComENetCHA` | [Wang et al. 2022](https://arxiv.org/abs/2206.08515) |
| LEFTNet | `LEFTNet` | `LEFTNetCHA` | [Du et al. 2023](https://arxiv.org/abs/2304.04757) |

"CHA" stands for *convex-hull augmented*. The model passes messages on the radius graph
and on the SCHull graph, and `cha_rate` (default 0.5) sets the share of the radius-graph
branch. Every model is called as `model(batch)` and returns `(num_graphs, out_channels)`.
`get_model("leftnetcha", ...)` builds any of them by name. The baselines follow
[DIG](https://github.com/divelab/DIG) and the LEFTNet reference code.

The protein models of the paper (ProNet, GVP-GNN, SEGNN, MACE) are in
[`experiments/proteins`](experiments/proteins).

---

## How the special cases are handled

| case | rule | source |
|---|---|---|
| atom on the centroid (e.g. C in CH₄) | connected to its nearest neighbour(s) | App. D |
| several atoms on one ray | the farthest represents the ray in the hull; the others connect to it | App. D |
| planar molecule | the hull is a polygon; dihedral angles are 0 | App. E |
| collinear molecule | the two rays are connected | this package |
| hull faces with 4+ corners (symmetric molecules) | Qhull's triangulation is undone: only true polytope edges are kept | this package |

The tolerances (`center_tol`, `ray_tol`, `coplanar_tol`) are relative. Their defaults
only catch cases that are degenerate up to floating-point error. Every `SCHull.build`
result reports what happened in `g.info`.

---

## Reproducing the paper

The code used for the paper's experiments is kept, with the same output:

```python
from SCHull import SCHull
pos_c, z_c, edge_index, edge_attr, radial = SCHull().get_schull(pos, z)   # molecules (QM9, MD17)
pos_c, pos_unit, edge_index = SCHull().get_schull_unit(pos)              # proteins (SCHull4Science)
```

On generic inputs these give the same edges as `SCHull.build`. They differ on the special
cases above: the legacy code drops atoms on the centroid, does not connect atoms on the same
ray to each other, and keeps Qhull's diagonals. Experiment code is in
[`experiments/`](experiments). Version 0.3 also fixed the local-frame angles of the `*CHA`
models, so retrained models will differ slightly from the published numbers (see the
[changelog](CHANGELOG.md)).

---

## Tests

```bash
pip install -e ".[dev]"
pytest
```

---

## Citation

```bibtex
@inproceedings{wang2025schull,
  title     = {A Theoretically-Principled Sparse, Connected, and Rigid Graph Representation of Molecules},
  author    = {Wang, Shih-Hsin and Huang, Yuhao and Baker, Justin and Sun, Yuan-En and Tang, Qi and Wang, Bao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025}
}
```

Questions or bugs: please [open an issue](https://github.com/shihhsinwang0214/SCHull/issues)
or email `shwang@csie.ntu.edu.tw`. Released under the [MIT License](LICENSE).
