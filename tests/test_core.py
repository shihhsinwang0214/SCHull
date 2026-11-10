import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from SCHull import SCHull, schull_graph
from SCHull.molecules import list_molecules, load_molecule

from conftest import random_rotation


def edge_set(g):
    return set(map(tuple, g.edge_index.T.tolist()))


def n_components(edge_index, nodes):
    nodes = np.asarray(nodes)
    remap = -np.ones(nodes.max() + 1 if len(nodes) else 0, dtype=int)
    remap[nodes] = np.arange(len(nodes))
    a, b = remap[edge_index[0]], remap[edge_index[1]]
    adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(nodes), len(nodes)))
    return connected_components(adj, directed=False)[0]


def check_graph(pos, g, tol=1e-2):
    n = len(pos)
    ei = g.edge_index
    assert ei.dtype == np.int64 and ei.shape[0] == 2
    assert g.edge_attr.shape == (ei.shape[1], 4)
    assert g.radial.shape == (n,)
    assert (ei[0] != ei[1]).all(), "self loops"
    assert len(edge_set(g)) == ei.shape[1], "duplicate edges"
    assert edge_set(g) == {(b, a) for a, b in edge_set(g)}, "not symmetric"
    on_shell = np.flatnonzero(g.radial > tol)
    if len(on_shell) >= 2:
        assert set(np.unique(ei)) == set(on_shell), "an atom has no SCHull edge"
        assert n_components(ei, on_shell) == 1, "graph is not connected"


@pytest.mark.parametrize("n", [2, 3, 4, 5, 10, 30, 100])
def test_random_clouds(rng, n):
    for _ in range(20):
        pos = rng.normal(size=(n, 3)) * rng.uniform(0.5, 5)
        check_graph(pos, schull_graph(pos))


@pytest.mark.parametrize("name", list_molecules())
def test_example_molecules(name):
    _, pos = load_molecule(name)
    check_graph(pos, schull_graph(pos))


def test_sparse(rng):
    pos = rng.normal(size=(200, 3))
    g = schull_graph(pos)
    # convex polyhedron with N vertices has at most 3N - 6 edges
    assert g.num_edges // 2 <= 3 * 200 - 6


@pytest.mark.parametrize("name", ["aspirin", "benzene", "caffeine", "water"])
def test_invariance(rng, name):
    _, pos = load_molecule(name)
    g = schull_graph(pos)
    for _ in range(10):
        R = random_rotation(rng)
        if rng.random() < 0.5:
            R = -R  # reflection
        g2 = schull_graph(pos @ R.T + rng.normal(size=3) * 10)
        assert edge_set(g2) == edge_set(g)
        np.testing.assert_allclose(g2.radial, g.radial, atol=1e-9)
        np.testing.assert_allclose(g2.edge_attr[:, 0], g.edge_attr[:, 0], atol=1e-9)
        np.testing.assert_allclose(g2.edge_attr[:, 1:], g.edge_attr[:, 1:] @ R.T, atol=1e-9)


def test_permutation_equivariance(rng):
    pos = rng.normal(size=(25, 3))
    perm = rng.permutation(25)
    g, gp = schull_graph(pos), schull_graph(pos[perm])
    assert {(perm[a], perm[b]) for a, b in edge_set(gp)} == edge_set(g)
    np.testing.assert_allclose(gp.radial, g.radial[perm])


def test_planar_molecule_is_a_cycle():
    _, pos = load_molecule("benzene")  # planar: the hull of the directions is a 12-gon
    g = schull_graph(pos)
    check_graph(pos, g)
    assert (np.bincount(g.edge_index[0]) == 2).all()

    # Ideal benzene: every H lies exactly on the ray of its C -> a hexagon of
    # directions, each holding 2 atoms -> 6 * (2 x 2) undirected edges.
    ang = np.arange(6) * np.pi / 3
    ring = np.stack([np.cos(ang), np.sin(ang), np.zeros(6)], 1)
    ideal = np.concatenate([1.39 * ring, 2.47 * ring])
    g = schull_graph(ideal)
    check_graph(ideal, g)
    assert g.num_edges == 2 * 6 * 4


def test_center_atom_is_kept_but_isolated():
    z, pos = load_molecule("methane")
    g = schull_graph(pos)
    assert g.radial.shape == (5,)
    assert 0 not in g.edge_index  # carbon sits on the centroid
    check_graph(pos, g)


def test_collinear():
    z, pos = load_molecule("carbon_dioxide")
    g = schull_graph(pos)
    assert edge_set(g) == {(0, 2), (2, 0)}
    np.testing.assert_allclose(g.edge_attr[:, 0], 0)  # legacy convention for collinear inputs


def test_same_ray_points_are_merged(rng):
    x = rng.normal(size=(6, 3))
    # centroid stays at the origin; point 12 is on the ray of point 0 (up to rounding)
    pos = np.vstack([x, -x, 2.5 * x[0], -2.5 * x[0]])
    g = schull_graph(pos)
    check_graph(pos, g)
    nb = lambda i: {b for a, b in edge_set(g) if a == i}
    assert nb(0) == nb(12)
    assert (0, 12) not in edge_set(g)


def test_degenerate_inputs():
    for pos in [np.zeros((0, 3)), np.zeros((1, 3)), np.zeros((4, 3)), np.array([[0, 0, 0], [1.0, 0, 0]])]:
        g = schull_graph(pos)
        assert g.edge_index.shape[0] == 2
    with pytest.raises(ValueError):
        schull_graph(np.zeros((5, 2)))
    with pytest.raises(ValueError):
        schull_graph(np.full((5, 3), np.nan))


def test_matches_legacy_on_generic_inputs(rng):
    legacy = SCHull()
    for _ in range(100):
        n = int(rng.integers(4, 40))
        pos = rng.normal(size=(n, 3))
        _, _, ei, ea, r = legacy.get_schull(pos, np.zeros(n, dtype=int))
        g = schull_graph(pos)
        np.testing.assert_array_equal(np.asarray(ei).reshape(2, -1), g.edge_index)
        np.testing.assert_allclose(np.asarray(ea).reshape(-1, 4), g.edge_attr)
        np.testing.assert_allclose(r, g.radial)


def test_torch_input():
    torch = pytest.importorskip("torch")
    pos = torch.randn(12, 3, dtype=torch.float32)
    g = schull_graph(pos)
    assert g.radial.shape == (12,)


def test_docstring_examples():
    import doctest

    import SCHull
    import SCHull.core
    import SCHull.molecules

    for module in (SCHull, SCHull.core, SCHull.molecules):
        assert doctest.testmod(module).failed == 0
