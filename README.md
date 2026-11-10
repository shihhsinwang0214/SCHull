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
edges. The graph is

* **sparse**: at most `3N − 6` edges for atoms in general position, so it grows linearly with the number of atoms;
* **connected**: every atom (except one sitting exactly on the centroid) is reached, however far apart the atoms are;
* **rigid**: together with each atom's distance to the centroid, the edges determine the geometry up to rotations and reflections;
* **E(3)-invariant**: rotating, reflecting or translating the input gives the same graph.

The paper adds SCHull edges to SchNet, DimeNet++, SphereNet, ComENet and LEFTNet. All of
these models, with and without SCHull, are included in `SCHull.models`.

---

## Installation

```bash
# graph construction only (needs just numpy + scipy)
pip install "git+https://github.com/shihhsinwang0214/SCHull.git"

# + PyTorch Geometric transform and the GNN models
pip install torch            # pick the build for your machine: https://pytorch.org
pip install "SCHull[models] @ git+https://github.com/shihhsinwang0214/SCHull.git"
```

From a clone:

```bash
git clone https://github.com/shihhsinwang0214/SCHull.git
cd SCHull
pip install -e ".[models]"      # or ".[dev]" to also run the tests
```

You do **not** need `torch_scatter`, `torch_sparse`, `torch_cluster` or `pyg-lib`, whose
wheels must match your exact PyTorch/CUDA version. `torch_scatter` and `torch_cluster` are
used automatically if they are installed (giving bit-identical results to the original
code), and pure-PyTorch implementations are used otherwise.

---

## Quick start

### 1. Build the graph (NumPy)

```python
from SCHull import schull_graph
from SCHull.molecules import load_molecule   # a few bundled example molecules

z, pos = load_molecule("aspirin")             # pos: (N, 3) array, e.g. in Angstrom
edge_index, edge_attr, radial = schull_graph(pos)

edge_index.shape   # (2, 114): directed edges, both directions included
edge_attr.shape    # (114, 4)
radial.shape       # (21,)
```

`pos` can be a NumPy array or a torch tensor (one molecule at a time). The result is a
named tuple, so `g = schull_graph(pos)` followed by `g.edge_index`, `g.edge_attr`, `g.radial`
also works.

| output | shape | dtype | meaning |
|---|---|---|---|
| `edge_index` | `(2, E)` | int64 | `[source; target]`, symmetric, indices refer to the rows of `pos` |
| `edge_attr` | `(E, 4)` | float64 | `[‖u_t − u_s‖, (u_t − u_s)_x, (u_t − u_s)_y, (u_t − u_s)_z]`, where `u` is the unit direction of an atom from the centroid |
| `radial` | `(N,)` | float64 | `‖x_i − centroid‖` |

### 2. Use it with PyTorch Geometric

`SCHullTransform` adds the SCHull graph to a `torch_geometric.data.Data` object:

```python
import torch
from torch_geometric.data import Data
from SCHull import SCHullTransform

data = Data(z=torch.as_tensor(z), pos=torch.as_tensor(pos, dtype=torch.float32))
data = SCHullTransform()(data)
# Data(pos=[21, 3], z=[21], edge_index_hull=[2, 114], edge_attr_hull=[114, 4], posr=[21], posc=[21, 3])
```

| attribute added | shape | meaning |
|---|---|---|
| `edge_index_hull` | `(2, E)` | SCHull edges (batched correctly by PyG) |
| `edge_attr_hull` | `(E, 4)` | same as `edge_attr` above |
| `posr` | `(N,)` | distance to the centroid |
| `posc` | `(N, 3)` | positions centered at the centroid |

Use it as a `pre_transform` so the hulls are computed once and cached with the dataset:

```python
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader

dataset = QM9("data/QM9", pre_transform=SCHullTransform())
loader = DataLoader(dataset[:110_000], batch_size=32, shuffle=True)
```

### 3. Train a model with SCHull edges

```python
from SCHull.models import SchNetCHA

model = SchNetCHA(cutoff=5.0, num_layers=4, hidden_channels=128)
optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

for batch in loader:
    pred = model(batch).squeeze(-1)              # one prediction per molecule
    loss = (pred - batch.y[:, 7]).abs().mean()   # QM9 target 7 = U0
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

---

## Tutorials

| notebook | what you learn |
|---|---|
| [`tutorials/01_schull_basics.ipynb`](tutorials/01_schull_basics.ipynb) | build and plot the graph; check that it is sparse, connected, invariant and rigid; special cases |
| [`tutorials/02_pyg_and_models.ipynb`](tutorials/02_pyg_and_models.ipynb) | `SCHullTransform`, batching, QM9/MD17, training a `*CHA` model end to end |

Both notebooks are stored with their outputs, so you can read them on GitHub without running anything.

---

## Models

| backbone | baseline | with SCHull | paper |
|---|---|---|---|
| SchNet | `SchNet` | `SchNetCHA` | [Schütt et al. 2017](https://arxiv.org/abs/1706.08566) |
| DimeNet++ | `DimeNetPP` | `DimeNetPPCHA` | [Gasteiger et al. 2020](https://arxiv.org/abs/2011.14115) |
| SphereNet | `SphereNet` | `SphereNetCHA` | [Liu et al. 2022](https://openreview.net/forum?id=givsRXsOt9r) |
| ComENet | `ComENet` | `ComENetCHA` | [Wang et al. 2022](https://arxiv.org/abs/2206.08515) |
| LEFTNet | `LEFTNet` | `LEFTNetCHA` | [Du et al. 2023](https://arxiv.org/abs/2304.04757) |

```python
from SCHull.models import get_model
model = get_model("LEFTNetCHA", cutoff=5.0, num_layers=4, hidden_channels=128)
```

"CHA" stands for *convex-hull augmented*: the model passes messages on the usual radius
graph **and** on the SCHull graph, and mixes the two with `cha_rate` (the share of the
radius-graph branch, default 0.5). Every model is called as `model(batch)` and returns a
tensor of shape `(num_graphs, out_channels)`. The `*CHA` models need the attributes added
by `SCHullTransform`; the baselines only need `z`, `pos` and `batch`.

The baseline implementations follow [DIG](https://github.com/divelab/DIG) and the LEFTNet
reference code.

---

## Things worth knowing

* **Atoms on the centroid.** An atom within `tol` (default 0.01) of the centroid, such as
  the carbon of CH₄, has no direction and gets no SCHull edge. It stays in the graph with
  its original index; the models still reach it through their radius graph.
* **Planar molecules** (e.g. benzene): the projected points lie on a great circle and the
  hull is a polygon, so every atom has two SCHull neighbours.
* **Atoms on the same ray** from the centroid (directions closer than `merge_tol`, default
  1e-6) share their neighbours and are not connected to each other.
* **Linear molecules** (e.g. CO₂): the first `edge_attr` column is 0, a convention kept from
  the original code.
* **Forces.** The hull features are precomputed, so they are constants with respect to
  `pos` under autograd. `LEFTNetCHA(pos_require_grad=True)` predicts forces with its own
  output head, as in the paper's MD17 experiments.
* **Speed.** Building the graph takes about 1 ms for a QM9-sized molecule on one CPU core
  (a few minutes for all of QM9). With `pre_transform` it is done once and cached.

---

## Migrating from version 0.1

Old code keeps working:

```python
from SCHull import SCHull
pos_c, z_c, edge_index, edge_attr, radial = SCHull().get_schull(pos, z)
```

`SCHull.get_schull` is the implementation used for the paper's experiments and is kept
unchanged, so existing preprocessed datasets stay reproducible. On generic inputs it gives
exactly the same edges as `schull_graph`. The differences:

| | `SCHull().get_schull` (legacy) | `schull_graph` (new) |
|---|---|---|
| atoms on the centroid | removed; remaining atoms are re-indexed | kept, no SCHull edge |
| returned positions | centered copy | not returned (your input is unchanged) |
| planar molecules | Qhull adds diagonals that depend on the orientation | polygon (invariant) |
| atoms on the same ray | merged only if the directions are bit-identical | merged up to `merge_tol` |
| output types | Python lists | NumPy arrays |

Other changes: the models moved from `models/` to `SCHull.models` (use
`from SCHull.models import SchNetCHA` instead of adding `models/` to `sys.path`), and
`md17_dataset.py` moved to [`examples/`](examples/md17_dataset.py). See the
[changelog](CHANGELOG.md).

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
or email `shwang@math.utah.edu`. Released under the [MIT License](LICENSE).
