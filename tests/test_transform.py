import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from torch_geometric.data import Batch, Data  # noqa: E402

from SCHull import SCHullTransform, schull_graph  # noqa: E402
from SCHull.molecules import load_molecule  # noqa: E402


def make(name):
    z, pos = load_molecule(name)
    return Data(z=torch.as_tensor(z), pos=torch.as_tensor(pos, dtype=torch.float32))


def test_attributes():
    data = SCHullTransform()(make("aspirin"))
    g = schull_graph(data.pos)
    assert torch.equal(data.edge_index_hull, torch.from_numpy(g.edge_index))
    assert data.edge_attr_hull.shape == (g.num_edges, 4)
    assert data.edge_attr_hull.dtype == torch.float32
    assert data.posr.shape == (data.num_nodes,)
    assert torch.allclose(data.posc.mean(0), torch.zeros(3), atol=1e-5)


def test_keeps_all_atoms():
    data = SCHullTransform()(make("methane"))
    assert data.num_nodes == 5 and data.posr.shape == (5,)


def test_batching_offsets_hull_edges():
    t = SCHullTransform()
    a, b = t(make("water")), t(make("ethanol"))
    batch = Batch.from_data_list([a, b])
    assert torch.equal(batch.edge_index_hull[:, : a.edge_index_hull.size(1)], a.edge_index_hull)
    assert torch.equal(batch.edge_index_hull[:, a.edge_index_hull.size(1):], b.edge_index_hull + a.num_nodes)
    assert batch.edge_attr_hull.size(0) == batch.edge_index_hull.size(1)
