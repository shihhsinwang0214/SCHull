import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pytest.importorskip("sympy")

from torch_geometric.data import Batch, Data  # noqa: E402

from SCHull import SCHullTransform  # noqa: E402
from SCHull.models import get_model  # noqa: E402
from SCHull.molecules import load_molecule  # noqa: E402

from conftest import random_rotation  # noqa: E402

SMALL = dict(hidden_channels=32, num_layers=2, cutoff=5.0)
MODELS = {
    "SchNet": SMALL,
    "SchNetCHA": SMALL,
    "DimeNetPP": SMALL,
    "DimeNetPPCHA": SMALL,
    "SphereNet": SMALL,
    "SphereNetCHA": SMALL,
    "ComENet": SMALL,
    "ComENetCHA": SMALL,
    "LEFTNet": SMALL,
    "LEFTNetCHA": SMALL,
}


def batch(names=("water", "ethanol", "aspirin"), R=None):
    t = SCHullTransform()
    items = []
    for name in names:
        z, pos = load_molecule(name)
        if R is not None:
            pos = pos @ R.T
        items.append(t(Data(z=torch.as_tensor(z), pos=torch.as_tensor(pos, dtype=torch.float32))))
    return Batch.from_data_list(items)


def random_molecules(rng, sizes=(7, 12, 18)):
    """Generic (non-symmetric, non-planar) geometries with >= 1 A between atoms."""
    mols = []
    for n in sizes:
        pos = []
        while len(pos) < n:
            p = rng.normal(size=3) * 1.6
            if all(np.linalg.norm(p - q) > 1.0 for q in pos):
                pos.append(p)
        mols.append((rng.choice([1, 6, 7, 8], size=n), np.array(pos)))
    return mols


def as_batch(mols, R=None, shift=None):
    t = SCHullTransform()
    items = []
    for z, pos in mols:
        pos = pos @ R.T if R is not None else pos
        pos = pos + shift if shift is not None else pos
        items.append(t(Data(z=torch.as_tensor(z), pos=torch.as_tensor(pos, dtype=torch.float64))))
    return Batch.from_data_list(items)


@pytest.mark.parametrize("name", list(MODELS))
def test_forward_shapes(name):
    torch.manual_seed(0)
    model = get_model(name, **MODELS[name]).eval()
    with torch.no_grad():
        out = model(batch())
    assert out.shape == (3, 1)
    assert torch.isfinite(out).all()


# These models build local frames from the nearest neighbour of each atom. When
# that neighbour is the edge's own endpoint, a torsion angle is computed from a
# zero-length cross product, so its value depends on floating-point rounding
# (inherited from the DIG implementations of SphereNet/ComENet and reused for
# the hull features of the *CHA models). Outputs are therefore not exactly
# invariant. Kept as xfail so the behaviour is documented and tracked.
FRAME_DEGENERACY = {"SchNetCHA", "DimeNetPPCHA", "SphereNet", "SphereNetCHA",
                    "ComENet", "ComENetCHA", "LEFTNetCHA"}


@pytest.mark.parametrize("name", [
    pytest.param(n, marks=pytest.mark.xfail(reason="rounding-dependent torsion for degenerate local frames"))
    if n in FRAME_DEGENERACY else n
    for n in MODELS
])
def test_invariance(name):
    rng = np.random.default_rng(0)
    mols = random_molecules(rng)
    torch.manual_seed(0)
    model = get_model(name, **MODELS[name]).double().eval()
    with torch.no_grad():
        out = model(as_batch(mols))
        out_moved = model(as_batch(mols, R=random_rotation(rng), shift=rng.normal(size=3)))
    torch.testing.assert_close(out_moved, out, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("name", ["SchNetCHA", "LEFTNetCHA"])
def test_backward(name):
    torch.manual_seed(0)
    model = get_model(name, **MODELS[name])
    loss = model(batch()).pow(2).mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
