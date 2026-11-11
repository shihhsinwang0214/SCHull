"""The legacy API must keep its behaviour (paper reproducibility)."""
import numpy as np

from SCHull import SCHull
from SCHull.molecules import load_molecule
from SCHull.schull import SCHull as SCHullAlias


def test_alias():
    assert SCHullAlias is SCHull


def test_get_schull_drops_center_atoms_as_before():
    z, pos = load_molecule("methane")
    pos_c, z_c, ei, ea, r = SCHull().get_schull(pos, z)
    assert len(z_c) == 4 and z_c.tolist() == [1, 1, 1, 1]
    np.testing.assert_allclose(pos_c.mean(0) * 5 / 4, -pos[0] + pos.mean(0), atol=1e-12)
    assert np.asarray(ea).shape == (len(ei[0]), 4)


def test_get_schull_unit():
    z, pos = load_molecule("aspirin")
    pos_c, pos_u, ei = SCHull().get_schull_unit(pos)
    np.testing.assert_allclose(np.linalg.norm(pos_u, axis=1), 1.0)
    _, _, ei5, _, _ = SCHull().get_schull(pos, z)
    assert np.array_equal(np.asarray(ei), np.asarray(ei5))
