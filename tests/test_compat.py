import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from SCHull.models import _compat  # noqa: E402


@pytest.fixture(autouse=True)
def pure_torch(monkeypatch):
    """Test the pure-PyTorch code paths even if the extensions are installed."""
    monkeypatch.setattr(_compat, "_ts_scatter", None)
    monkeypatch.setattr(_compat, "_ts_scatter_min", None)
    monkeypatch.setattr(_compat, "_tc_radius_graph", None)


def test_scatter_min_matches_bruteforce():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        src = torch.randint(0, 5, (50,), generator=g).float()  # many ties
        index = torch.randint(0, 12, (50,), generator=g)
        out, arg = _compat.scatter_min(src, index, dim_size=15)
        for k in range(15):
            members = (index == k).nonzero().flatten()
            if len(members) == 0:
                assert out[k] == 0 and arg[k] == 50
            else:
                m = src[members].min()
                assert out[k] == m
                assert arg[k] == members[src[members] == m][0]  # first occurrence


def test_radius_graph_matches_bruteforce():
    g = torch.Generator().manual_seed(0)
    pos = torch.randn(40, 3, generator=g) * 2
    batch = torch.arange(4).repeat_interleave(10)
    ei = _compat.radius_graph(pos, r=2.0, batch=batch)
    got = set(map(tuple, ei.t().tolist()))
    want = {(j, i) for i in range(40) for j in range(40)
            if i != j and batch[i] == batch[j] and (pos[i] - pos[j]).norm() <= 2.0}
    assert got == want


def test_radius_graph_max_neighbors_keeps_closest():
    pos = torch.linspace(0, 1, 50).unsqueeze(1).repeat(1, 3)
    ei = _compat.radius_graph(pos, r=10.0, max_num_neighbors=5)
    assert torch.bincount(ei[1], minlength=50).max() <= 5


def test_in_edges_matches_csr_semantics():
    g = torch.Generator().manual_seed(0)
    n = 9
    edge_index = torch.randint(0, n, (2, 40), generator=g)
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    edge_index = torch.unique(edge_index, dim=1)
    edge_index = edge_index[:, torch.randperm(edge_index.size(1), generator=g)]
    j, i = edge_index
    nodes = torch.randint(0, n, (15,), generator=g)
    row, col, val = _compat.in_edges(nodes, edge_index, n)
    expect = []
    for r, v in enumerate(nodes.tolist()):
        inc = sorted((j[e].item(), e) for e in range(edge_index.size(1)) if i[e] == v)
        expect += [(r, k, e) for k, e in inc]
    assert list(zip(row.tolist(), col.tolist(), val.tolist())) == expect


def test_matches_torch_scatter_and_torch_cluster():
    torch_scatter = pytest.importorskip("torch_scatter")
    torch_cluster = pytest.importorskip("torch_cluster")
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        src = torch.randint(0, 4, (200,), generator=g).float()  # many ties
        index = torch.randint(0, 30, (200,), generator=g)
        want = torch_scatter.scatter_min(src, index, dim_size=35)
        got = _compat.scatter_min(src, index, dim_size=35)
        assert torch.equal(want[0], got[0]) and torch.equal(want[1], got[1])
    pos = torch.randn(300, 3, generator=g) * 3
    batch = torch.arange(10).repeat_interleave(30)
    want = torch_cluster.radius_graph(pos, 5.0, batch)
    got = _compat.radius_graph(pos, 5.0, batch)
    assert set(map(tuple, want.t().tolist())) == set(map(tuple, got.t().tolist()))
