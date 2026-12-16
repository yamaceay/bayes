"""SEMANTICS.md §5: d-separation."""
import itertools

import numpy as np
import pytest
from conftest import brute_joint, oracle, random_specs

from bayesq import BayesNet


def graph(specs, nx):
    g = nx.DiGraph()
    g.add_nodes_from(specs)
    g.add_edges_from((p, v) for v, s in specs.items() for p in s['parents'])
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
    nx = oracle().nx
    model = BayesNet(specs)
    g = graph(specs, nx)
    for _ in range(5):
        x, y, z = random_sets(rng, names)
        if not y:
            continue
        assert model.d_separated(x, y, given=z) == nx.is_d_separator(g, set(x), set(y), set(z))


@pytest.mark.parametrize('seed', range(100))
def test_d_separation_implies_numerical_independence(seed):
    rng = np.random.default_rng(21000 + seed)
    specs, names, cards = random_specs(rng, n_min=3, n_max=6)
    model = BayesNet(specs)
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
    return BayesNet({n: {'parents': parents[n], 'values': [[0.5] * 2 ** len(parents[n])] * 2}
                     for n in nodes})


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
    m = BayesNet(specs)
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


# active_path: SEMANTICS.md §5

def brute_active_trails(specs, xs, ys, zs):
    """Every active simple trail from X to Y, by enumerating simple paths in
    the skeleton and checking Def. 3.6 directly."""
    parents = {v: set(s['parents']) for v, s in specs.items()}
    neighbours = {v: set(parents[v]) for v in specs}
    for v in specs:
        for p in parents[v]:
            neighbours[p].add(v)
    descendants_or_self = {}
    for v in specs:
        seen, stack = set(), [v]
        while stack:
            u = stack.pop()
            if u not in seen:
                seen.add(u)
                stack.extend(c for c in specs if u in parents[c])
        descendants_or_self[v] = seen

    def active(trail):
        for a, b, c in zip(trail, trail[1:], trail[2:]):
            collider = a in parents[b] and c in parents[b]
            if collider and not (descendants_or_self[b] & set(zs)):
                return False
            if not collider and b in zs:
                return False
        return True

    found = []

    def extend(trail):
        if trail[-1] in ys:
            if active(trail):
                found.append(list(trail))
            return
        for n in sorted(neighbours[trail[-1]]):
            if n not in trail and n not in xs:
                trail.append(n)
                if active(trail[-3:]) if len(trail) >= 3 else True:
                    extend(trail)
                trail.pop()

    for x in xs:
        extend([x])
    return found


def is_trail(specs, path):
    parents = {v: set(s['parents']) for v, s in specs.items()}
    return len(set(path)) == len(path) and all(a in parents[b] or b in parents[a] for a, b in zip(path, path[1:]))


@pytest.mark.parametrize('seed', range(300))
def test_active_path_is_a_shortest_active_trail(seed):
    rng = np.random.default_rng(21000 + seed)
    specs, names, _ = random_specs(rng, n_min=3, n_max=8, max_card=2)
    model = BayesNet(specs)
    for _ in range(5):
        x, y, z = random_sets(rng, names)
        if not y:
            continue
        trails = brute_active_trails(specs, set(x), set(y), set(z))
        path = model.active_path(x, y, given=z)
        if not trails:
            assert path is None
            assert model.d_separated(x, y, given=z)
            continue
        assert path is not None and not model.d_separated(x, y, given=z)
        assert path[0] in x and path[-1] in y and is_trail(specs, path)
        assert path in trails  # active
        assert len(path) == min(len(t) for t in trails)


def test_active_path_textbook():
    net = BayesNet({'Rain': [], 'Sprinkler': [], 'GrassWet': ['Rain', 'Sprinkler'], 'Shoes': 'GrassWet'})
    assert net.active_path('Rain', 'Sprinkler') is None
    assert net.active_path('Rain', 'Sprinkler', given='GrassWet') == ['Rain', 'GrassWet', 'Sprinkler']
    assert net.active_path('Rain', 'Sprinkler', given='Shoes') == ['Rain', 'GrassWet', 'Sprinkler']
    assert net.active_path('Rain', 'Shoes') == ['Rain', 'GrassWet', 'Shoes']
    assert net.active_path('Rain', 'Shoes', given='GrassWet') is None
    assert net.active_path(['Rain', 'GrassWet'], 'Shoes') == ['GrassWet', 'Shoes']


def test_active_path_argument_errors():
    net = BayesNet({'A': [], 'B': 'A'})
    with pytest.raises(ValueError, match='unknown'):
        net.active_path('A', 'C')
    with pytest.raises(ValueError, match='overlap'):
        net.active_path('A', 'B', given='A')
