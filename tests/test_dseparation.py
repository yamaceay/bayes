"""SEMANTICS.md §5: d-separation."""
import itertools

import networkx as nx
import numpy as np
import pytest
from conftest import brute_joint, random_specs

from bayesq import BayesModel


def graph(specs):
    g = nx.DiGraph()
    g.add_nodes_from(s['variable'] for s in specs)
    g.add_edges_from((p, s['variable']) for s in specs for p in s.get('evidences', []))
    return g


def random_sets(rng, names):
    shuffled = list(rng.permutation(names))
    nx_ = int(rng.integers(1, 3))
    ny = int(rng.integers(1, 3))
    x, y = shuffled[:nx_], shuffled[nx_:nx_ + ny]
    rest = shuffled[nx_ + ny:]
    z = rest[:int(rng.integers(0, len(rest) + 1))]
    return x, y, z


@pytest.mark.parametrize('seed', range(300))
def test_matches_networkx(seed):
    rng = np.random.default_rng(20000 + seed)
    specs, names, _ = random_specs(rng, n_min=3, n_max=9, max_card=2)
    model = BayesModel.given(specs)
    g = graph(specs)
    for _ in range(5):
        x, y, z = random_sets(rng, names)
        if not y:
            continue
        assert model.d_separated(x, y, given=z) == nx.is_d_separator(g, set(x), set(y), set(z))


@pytest.mark.parametrize('seed', range(100))
def test_d_separation_implies_numerical_independence(seed):
    rng = np.random.default_rng(21000 + seed)
    specs, names, cards = random_specs(rng, n_min=3, n_max=6)
    model = BayesModel.given(specs)
    joint, order = brute_joint(specs)
    for _ in range(5):
        x, y, z = random_sets(rng, names)
        if not y or not model.d_separated(x, y, given=z):
            continue
        # P(x, y | z) == P(x | z) P(y | z) for every z with P(z) > 0.
        keep = x + y + z
        marg = joint.sum(axis=tuple(i for i, n in enumerate(order) if n not in keep))
        kept = [n for n in order if n in keep]
        marg = np.transpose(marg, [kept.index(v) for v in keep])
        marg = marg.reshape(int(np.prod([cards[v] for v in x])), int(np.prod([cards[v] for v in y])), -1)
        for k in range(marg.shape[2]):
            pz = marg[:, :, k].sum()
            if pz <= 0:
                continue
            pxy = marg[:, :, k] / pz
            np.testing.assert_allclose(pxy, np.outer(pxy.sum(1), pxy.sum(0)), atol=1e-12)


# Textbook cases: chain, fork, collider, descendant of a collider.

def model_from_edges(edges, nodes):
    parents = {n: [a for a, b in edges if b == n] for n in nodes}
    return BayesModel.given([
        {'variable': n, 'values': [[0.5] * 2 ** len(parents[n]), [0.5] * 2 ** len(parents[n])],
         **({'evidences': parents[n]} if parents[n] else {})}
        for n in nodes
    ])


def test_chain():
    m = model_from_edges([('A', 'B'), ('B', 'C')], 'ABC')
    assert not m.d_separated('A', 'C')
    assert m.d_separated('A', 'C', given='B')


def test_fork():
    m = model_from_edges([('B', 'A'), ('B', 'C')], 'ABC')
    assert not m.d_separated('A', 'C')
    assert m.d_separated('A', 'C', given=['B'])


def test_collider_and_its_descendant():
    m = model_from_edges([('A', 'B'), ('C', 'B'), ('B', 'D')], 'ABCD')
    assert m.d_separated('A', 'C')
    assert not m.d_separated('A', 'C', given='B')   # explaining away
    assert not m.d_separated('A', 'C', given='D')   # observing a descendant opens it too


def test_disconnected():
    m = model_from_edges([('A', 'B')], 'ABC')
    assert m.d_separated(['A', 'B'], 'C')


def test_symmetric():
    rng = np.random.default_rng(3)
    specs, names, _ = random_specs(rng, n_min=6, n_max=6)
    m = BayesModel.given(specs)
    for a, b in itertools.combinations(names, 2):
        assert m.d_separated(a, b) == m.d_separated(b, a)


def test_arguments():
    m = model_from_edges([('A', 'B')], 'AB')
    with pytest.raises(ValueError, match='unknown variable'):
        m.d_separated('A', 'Q')
    with pytest.raises(ValueError, match='overlap'):
        m.d_separated('A', 'A')
    with pytest.raises(ValueError, match='overlap'):
        m.d_separated('A', 'B', given='A')
    with pytest.raises(ValueError, match='at least one'):
        m.d_separated([], 'B')
