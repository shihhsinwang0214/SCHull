import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from torch_geometric.data import Batch, Data  # noqa: E402

from SCHull import build, schull_features, schull_graph, schull_radius_graph  # noqa: E402
from SCHull.molecules import list_molecules, load_molecule  # noqa: E402

from conftest import random_rotation  # noqa: E402


def molecules(dtype=torch.float64):
    return [Data(z=torch.as_tensor(z), pos=torch.as_tensor(p, dtype=dtype)) for z, p in map(load_molecule, list_molecules())]


def test_batched_equals_per_molecule():
    mols = molecules()
    b = Batch.from_data_list(mols)
    ei = schull_graph(b.pos, b.batch)
    ref = np.concatenate([build(m.pos.numpy()).edge_index + int(b.ptr[k]) for k, m in enumerate(mols)], 1)
    assert np.array_equal(ei.numpy(), ref)


def test_features_match_numpy_and_are_differentiable():
    mols = molecules()
    b = Batch.from_data_list(mols)
    ei, wi = schull_graph(b.pos, b.batch, return_wing_index=True)
    pos = b.pos.clone().requires_grad_(True)
    dist, tau, radial = schull_features(pos, ei, wi, b.batch)
    ref = [build(m.pos.numpy()) for m in mols]
    np.testing.assert_allclose(tau.detach().numpy(), np.concatenate([g.dihedral for g in ref]), atol=1e-9)
    np.testing.assert_allclose(dist.detach().numpy(), np.concatenate([g.distance for g in ref]), atol=1e-12)
    np.testing.assert_allclose(radial.detach().numpy(), np.concatenate([g.radial for g in ref]), atol=1e-12)
    (dist.sum() + tau.sum() + radial.sum()).backward()
    assert torch.isfinite(pos.grad).all()


def test_radius_union():
    b = Batch.from_data_list(molecules(torch.float32))
    ei, is_schull = schull_radius_graph(b.pos, 2.0, b.batch)
    hull = {tuple(e) for e in schull_graph(b.pos, b.batch).t().tolist()}
    got = {tuple(e) for e in ei[:, is_schull].t().tolist()}
    assert got == hull
    assert len({tuple(e) for e in ei.t().tolist()}) == ei.size(1)


def test_interaction_graph_with_pyg_schnet():
    from torch_geometric.nn.models import SchNet

    from SCHull import SCHullInteractionGraph

    torch.manual_seed(0)
    model = SchNet(hidden_channels=32, num_filters=32, num_interactions=2, cutoff=2.0,
                   interaction_graph=SCHullInteractionGraph(cutoff=2.0)).double().eval()
    mols = molecules()
    R = torch.as_tensor(random_rotation(np.random.default_rng(0)))
    b1 = Batch.from_data_list(mols)
    b2 = Batch.from_data_list([Data(z=m.z, pos=m.pos @ R.T + 1.5) for m in mols])
    with torch.no_grad():
        out1, out2 = model(b1.z, b1.pos, b1.batch), model(b2.z, b2.pos, b2.batch)
    assert out1.shape == (len(mols), 1)
    torch.testing.assert_close(out1, out2, atol=1e-9, rtol=1e-9)
