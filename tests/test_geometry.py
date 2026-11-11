"""SCHull.build against the paper's definitions (Sec. 3.1, Eq. 5, App. D-E)."""
import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from SCHull import CENTER, HULL, SAME_RAY, SCHull, build
from SCHull.molecules import list_molecules, load_molecule

from conftest import random_rotation

CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
OCTAHEDRON = np.vstack([np.eye(3), -np.eye(3)])
_ANG = np.arange(6) * np.pi / 3
RING = np.stack([np.cos(_ANG), np.sin(_ANG), np.zeros(6)], 1)
SHAPES = {
    "cube": CUBE,
    "octahedron": OCTAHEDRON,
    "cubane": np.concatenate([0.78 * CUBE, 1.1 * CUBE]),        # every H on the ray of its C
    "ideal_benzene": np.concatenate([1.39 * RING, 2.47 * RING]),
    "ideal_methane": np.array([[0, 0, 0], [1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]], float) * 0.63,
}
SHAPES.update({name: load_molecule(name)[1] for name in list_molecules()})


def edges(g):
    return {tuple(sorted(e)) for e in g.edge_index.T.tolist()}


def n_components(g, n):
    a = coo_matrix((np.ones(g.num_edges), tuple(g.edge_index)), shape=(n, n))
    return connected_components(a, directed=False)[0]


def check(pos, g):
    n = len(pos)
    ei = g.edge_index
    assert ei.dtype == np.int64 and ei.shape == (2, g.num_edges)
    for a in (g.distance, g.dihedral, g.kind):
        assert a.shape == (g.num_edges,)
    assert g.wings.shape == (g.num_edges, 2) and g.radial.shape == (n,)
    assert (ei[0] != ei[1]).all()
    assert len(set(map(tuple, ei.T.tolist()))) == g.num_edges, "duplicate edges"
    assert set(map(tuple, ei.T.tolist())) == {(b, a) for a, b in ei.T.tolist()}, "not symmetric"
    if n >= 2:
        assert n_components(g, n) == 1, "not connected (App. D connects every point)"
    np.testing.assert_allclose(g.distance, np.linalg.norm(pos[ei[1]] - pos[ei[0]], axis=1))
    assert (g.dihedral >= 0).all() and (g.dihedral <= np.pi + 1e-12).all()


@pytest.mark.parametrize("name", list(SHAPES))
def test_shapes_connected_and_invariant(rng, name):
    pos = SHAPES[name]
    g = build(pos)
    check(pos, g)
    for _ in range(10):
        R = random_rotation(rng) * (1 if rng.random() < 0.5 else -1)   # rotations and reflections
        g2 = build(pos @ R.T + rng.normal(size=3) * 5)
        assert edges(g2) == edges(g)
        np.testing.assert_allclose(g2.dihedral, g.dihedral, atol=1e-9)
        np.testing.assert_allclose(g2.radial, g.radial, atol=1e-9)
    perm = rng.permutation(len(pos))
    gp = build(pos[perm])
    assert {tuple(sorted((perm[a], perm[b]))) for a, b in edges(gp)} == edges(g)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 10, 30, 100, 300])
def test_random_clouds(rng, n):
    for _ in range(10):
        pos = rng.normal(size=(n, 3)) * rng.uniform(0.5, 5)
        g = build(pos)
        check(pos, g)
        assert (g.kind == HULL).all()
        if n > 2:
            assert g.num_edges // 2 <= 3 * n - 6          # Prop. 3.1


def test_cube_has_its_12_true_edges():
    g = build(CUBE)
    assert g.num_edges == 24 and g.info["faces"] == 6
    np.testing.assert_allclose(g.dihedral, np.pi / 2)


def test_octahedron_dihedral():
    g = build(OCTAHEDRON)
    assert g.num_edges == 24
    np.testing.assert_allclose(g.dihedral, np.arccos(-1 / 3))


def test_center_point_connects_to_nearest_neighbours():                # App. D
    g = build(SHAPES["ideal_methane"])
    assert g.info["center"] == [0]
    center_edges = {e for e, k in zip(map(tuple, g.edge_index.T.tolist()), g.kind) if k == CENTER}
    assert {b for a, b in center_edges if a == 0} == {1, 2, 3, 4}       # all four H are equally near


def test_same_ray_points_connect_to_the_farthest():                     # App. D
    g = build(SHAPES["ideal_benzene"])
    assert g.info["rays_merged"] == 6 and g.info["case"] == "planar"
    same = {e for e, k in zip(map(tuple, g.edge_index.T.tolist()), g.kind) if k == SAME_RAY}
    assert {tuple(sorted(e)) for e in same} == {(c, c + 6) for c in range(6)}
    hull = {tuple(sorted(e)) for e, k in zip(map(tuple, g.edge_index.T.tolist()), g.kind) if k == HULL}
    assert all(a >= 6 and b >= 6 for a, b in hull)                       # only H (farther) on the hexagon


def test_planar_polygon_has_zero_dihedral():                            # App. E
    pos = np.c_[np.random.default_rng(1).normal(size=(9, 2)), np.zeros(9)]
    g = build(pos)
    assert g.info["case"] == "planar"
    assert (np.bincount(g.edge_index[0]) == 2).all()
    np.testing.assert_allclose(g.dihedral, 0)


def test_collinear():
    g = build(np.array([[-1.16, 0, 0], [0, 0, 0], [1.16, 0, 0]]))
    assert g.info["case"] == "collinear"
    assert edges(g) == {(0, 2), (0, 1), (1, 2)}


def test_degenerate_inputs():
    assert build(np.zeros((0, 3))).num_edges == 0
    assert build(np.zeros((1, 3))).num_edges == 0
    assert build(np.array([[0.0, 0, 0], [1.0, 0, 0]])).num_edges == 2
    g = build(np.zeros((3, 3)))                                          # coincident points
    assert n_components(g, 3) == 1
    with pytest.raises(ValueError):
        build(np.zeros((5, 2)))
    with pytest.raises(ValueError):
        build(np.full((5, 3), np.nan))


def test_same_edges_as_legacy_on_generic_inputs(rng):
    for _ in range(100):
        n = int(rng.integers(4, 60))
        pos = rng.normal(size=(n, 3))
        _, _, ei, _, _ = SCHull().get_schull(pos, np.zeros(n, dtype=int))
        assert {tuple(sorted(e)) for e in zip(*ei)} == edges(build(pos))


def test_torch_input():
    torch = pytest.importorskip("torch")
    assert build(torch.randn(12, 3)).radial.shape == (12,)


def test_docstring_examples():
    import doctest

    import SCHull
    import SCHull.geometry
    import SCHull.molecules

    for module in (SCHull, SCHull.geometry, SCHull.molecules):
        assert doctest.testmod(module).failed == 0
