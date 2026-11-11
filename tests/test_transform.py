import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from torch_geometric.data import Batch, Data  # noqa: E402

from SCHull import SCHullTransform, build, schull_graph  # noqa: E402
from SCHull.molecules import load_molecule  # noqa: E402


def make(name):
    z, pos = load_molecule(name)
    return Data(z=torch.as_tensor(z), pos=torch.as_tensor(pos, dtype=torch.float32))


def test_attributes():
    data = SCHullTransform()(make("aspirin"))
    g = build(data.pos.double().numpy())
    assert torch.equal(data.schull_index, torch.from_numpy(g.edge_index))
    assert data.schull_wing_index.shape == data.schull_index.shape
    assert data.schull_kind.shape == data.schull_dist.shape == data.schull_dihedral.shape == (g.num_edges,)
    assert data.schull_dist.dtype == torch.float32
    assert data.posr.shape == (data.num_nodes,)
    assert "schull_dist" not in SCHullTransform(features=False)(make("aspirin"))


def test_keeps_every_atom_and_connects_the_center():
    data = SCHullTransform()(make("methane"))
    assert data.num_nodes == 5
    assert 0 in data.schull_index                      # App. D


def test_batching_offsets():
    t = SCHullTransform()
    mols = [t(make(n)) for n in ["water", "ethanol", "aspirin"]]
    batch = Batch.from_data_list(mols)
    ei, wi = schull_graph(batch.pos, batch.batch, return_wing_index=True)
    assert torch.equal(batch.schull_index, ei)
    assert torch.equal(batch.schull_wing_index, wi)
