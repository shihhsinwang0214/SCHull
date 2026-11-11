"""MD17 with SCHull edges, as used in the ICLR 2025 experiments.

Usage::

    python experiments/molecules/md17_dataset.py --name aspirin --root data/MD17

or from Python::

    from md17_dataset import MD17
    dataset = MD17(root="data/MD17", name="aspirin")
    split = dataset.get_idx_split(len(dataset), train_size=1000, valid_size=1000, seed=42)

Each item has ``z``, ``pos``, ``y`` (energy), ``force`` and the SCHull graph,
in the form the ``*CHA`` models in :mod:`SCHull.models` read.

``legacy=True`` (default) reproduces the preprocessing of the paper exactly
(positions are centered and atoms lying on the centroid are removed).
``legacy=False`` uses :class:`SCHull.SCHullTransform`, which follows App. D of
the paper (every atom is kept; one on the centroid connects to its nearest
neighbours).

Requires ``torch_geometric>=2.4`` and ``scikit-learn``.
"""

import argparse
import os.path as osp

import numpy as np
import torch
from sklearn.utils import shuffle
from torch_geometric.data import Data, InMemoryDataset, download_url
from tqdm import tqdm

from SCHull import SCHull, SCHullTransform

MD17_NAMES = ["aspirin", "benzene2017", "ethanol", "malonaldehyde",
              "naphthalene", "salicylic", "toluene", "uracil"]


class MD17(InMemoryDataset):
    r"""MD17 (`Chmiela et al., 2017 <https://advances.sciencemag.org/content/3/5/e1603015.short>`_)
    with SCHull edges.

    Args:
        root (str): Data folder; files go to ``root/<name>``.
        name (str): One of :obj:`MD17_NAMES`.
        legacy (bool): Reproduce the paper's preprocessing exactly (see module docstring).
        transform, pre_transform, pre_filter: As in :class:`torch_geometric.data.InMemoryDataset`.
    """

    def __init__(self, root="data/MD17", name="aspirin", legacy=True,
                 transform=None, pre_transform=None, pre_filter=None):
        if name not in MD17_NAMES:
            raise ValueError(f"Unknown MD17 molecule {name!r}. Choose from {MD17_NAMES}.")
        self.name = name
        self.legacy = legacy
        self.url = f"http://www.quantum-machine.org/gdml/data/npz/md17_{name}.npz"
        super().__init__(osp.join(root, name), transform, pre_transform, pre_filter)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return f"md17_{self.name}.npz"

    @property
    def processed_file_names(self):
        return f"{self.name}_{'legacy' if self.legacy else 'v2'}_pyg.pt"

    def download(self):
        download_url(self.url, self.raw_dir)

    def process(self):
        raw = np.load(osp.join(self.raw_dir, self.raw_file_names))
        E, F, R, z = raw["E"], raw["F"], raw["R"], raw["z"]

        schull = SCHull()
        transform = SCHullTransform()
        data_list = []
        for i in tqdm(range(len(E)), desc=f"SCHull({self.name})"):
            y = torch.tensor(E[i], dtype=torch.float32)
            if self.legacy:
                pos, z_i, edge_index, edge_attr, radial = schull.get_schull(R[i], z)
                keep = np.linalg.norm(R[i] - R[i].mean(0), axis=1) > schull.tol
                pos = torch.tensor(pos, dtype=torch.float32)
                data = Data(
                    pos=pos, posc=pos, z=torch.tensor(z_i, dtype=torch.long), y=y,
                    force=torch.tensor(F[i][keep], dtype=torch.float32),
                    edge_index_hull=torch.tensor(edge_index, dtype=torch.long).view(2, -1),
                    edge_attr_hull=torch.tensor(edge_attr, dtype=torch.float32).view(-1, 4),
                    posr=torch.tensor(radial, dtype=torch.float32),
                )
            else:
                data = transform(Data(
                    pos=torch.tensor(R[i], dtype=torch.float32),
                    z=torch.tensor(z, dtype=torch.long), y=y,
                    force=torch.tensor(F[i], dtype=torch.float32),
                ))
            data_list.append(data)

        if self.pre_filter is not None:
            data_list = [d for d in data_list if self.pre_filter(d)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]
        self.save(data_list, self.processed_paths[0])

    def get_idx_split(self, data_size, train_size, valid_size, seed):
        ids = shuffle(range(data_size), random_state=seed)
        return {
            "train": torch.tensor(ids[:train_size]),
            "valid": torch.tensor(ids[train_size:train_size + valid_size]),
            "test": torch.tensor(ids[train_size + valid_size:]),
        }


if __name__ == "__main__":
    from torch_geometric.loader import DataLoader

    parser = argparse.ArgumentParser(description="Download and preprocess MD17 with SCHull edges.")
    parser.add_argument("--root", default="data/MD17")
    parser.add_argument("--name", default="aspirin", choices=MD17_NAMES)
    parser.add_argument("--no-legacy", action="store_true", help="keep every atom (SCHullTransform)")
    args = parser.parse_args()

    dataset = MD17(root=args.root, name=args.name, legacy=not args.no_legacy)
    print(dataset, dataset[0])
    split = dataset.get_idx_split(len(dataset), train_size=1000, valid_size=1000, seed=42)
    loader = DataLoader(dataset[split["train"]], batch_size=32, shuffle=True)
    print(next(iter(loader)))
