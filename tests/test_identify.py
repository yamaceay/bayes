"""SEMANTICS.md §16: identifiability of do() questions with hidden variables.

The oracle evaluates the ID / IDC formulas numerically on the distribution
of the observed variables alone, and compares with the truncated
factorisation in the full network (which knows the hidden CPTs). If the
formula succeeds and matches on random networks, the question really is
answerable from observed data."""
import warnings

import numpy as np
import pytest
from conftest import brute_joint, random_specs

from bayesq import BayesNet


class Fail(Exception):
    pass


# Factors: (variables tuple, array with one axis per variable)

def lift(f, names):
    """f's array with one axis per name in `names` (size 1 where f lacks it)."""
    own = [v for v in names if v in f[0]]
    arr = np.transpose(f[1], [f[0].index(v) for v in own])
    return arr.reshape([arr.shape[own.index(v)] if v in f[0] else 1 for v in names])


def union(a, b):
    return tuple(a[0]) + tuple(v for v in b[0] if v not in a[0])


def multiply(a, b):
    names = union(a, b)
    return names, lift(a, names) * lift(b, names)


def sum_out(f, drop):
    axes = tuple(i for i, v in enumerate(f[0]) if v in drop)
    return tuple(v for v in f[0] if v not in drop), f[1].sum(axis=axes)


def divide(a, b):
    names = union(a, b)
    num, den = np.broadcast_arrays(lift(a, names), lift(b, names))
    with np.errstate(invalid='ignore', divide='ignore'):
        return names, np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


def fix(f, values):
    index = tuple(values[v] if v in values else slice(None) for v in f[0])
    return tuple(v for v in f[0] if v not in values), f[1][index]


class Projected:
    """The latent projection of a DAG onto its observed variables."""

    def __init__(self, parents, hidden, order):
        self.order = [v for v in order if v not in hidden]
        children = {v: [c for c in order if v in parents[c]] for v in order}

        def reach(start):          # observed nodes reached through hidden-only interiors
            out, stack, seen = set(), list(children[start]), set()
            while stack:
                v = stack.pop()
                if v in seen:
                    continue
                seen.add(v)
                if v in hidden:
                    stack.extend(children[v])
                else:
                    out.add(v)
            return out
        self.pa = {v: set() for v in self.order}
        for a in self.order:
            for b in reach(a):
                self.pa[b].add(a)
        self.bi = set()
        for u in hidden:
            r = sorted(reach(u))
            self.bi |= {frozenset((a, b)) for i, a in enumerate(r) for b in r[i + 1:]}

    def ancestors(self, ys, V, cut=()):
        out, stack = set(), list(ys)
        while stack:
            v = stack.pop()
            if v in out:
                continue
            out.add(v)
            if v not in cut:
                stack.extend(p for p in self.pa[v] if p in V)
        return out

    def components(self, S):
        left, comps = set(S), []
        while left:
            comp, stack = set(), [min(left, key=self.order.index)]
            while stack:
                v = stack.pop()
                if v in comp:
                    continue
                comp.add(v)
                stack.extend(w for w in S if frozenset((v, w)) in self.bi)
            comps.append(frozenset(comp))
            left -= comp
        return comps


def conditional(P, vi, V, G):
    before = [v for v in G.order if v in V and G.order.index(v) < G.order.index(vi)]
    return divide(sum_out(P, V - set(before) - {vi}), sum_out(P, V - set(before)))


def ID(y, x, P, V, G):
    """Shpitser & Pearl (2006), Figure 3, evaluated numerically. Returns a
    factor over y, x and P's context variables."""
    if not x:
        return sum_out(P, V - y)
    A = G.ancestors(y, V)
    if A != V:
        return ID(y, x & A, sum_out(P, V - A), A, G)
    W = (V - x) - G.ancestors(y, V, cut=x)
    if W:
        return fix(ID(y, x | W, P, V, G), {w: 0 for w in W})   # the result does not depend on w
    C = G.components(V - x)
    if len(C) > 1:
        product = None
        for s in C:
            f = ID(set(s), V - s, P, V, G)
            product = f if product is None else multiply(product, f)
        return sum_out(product, V - (y | x))
    S = C[0]
    CG = G.components(V)
    if CG == [frozenset(V)]:
        raise Fail
    if S in CG:
        product = None
        for vi in [v for v in G.order if v in S]:
            f = conditional(P, vi, V, G)
            product = f if product is None else multiply(product, f)
        return sum_out(product, S - y)
    Sp = next(c for c in CG if S <= c)
    product = None
    for vi in [v for v in G.order if v in Sp]:
        f = conditional(P, vi, V, G)
        product = f if product is None else multiply(product, f)
    return ID(y, x & Sp, product, set(Sp), G)


def oracle(specs, hidden, ys, xs, zs):
    """P(ys | do(xs), zs) from the observed distribution alone, or Fail."""
    order = topological(specs)
    G = Projected({v: list(specs[v]['parents']) for v in specs}, set(hidden), order)
    joint, names = brute_joint(specs)
    P = sum_out((tuple(names), joint), set(hidden))
    V = set(G.order)
    xs, zs = dict(xs), dict(zs)
    moved = True
    while moved:                    # IDC: move evidence into the intervention while allowed
        moved = False
        for z in [v for v in order if v in zs]:
            parents = {v: [p for p in specs[v]['parents'] if v not in xs and p != z] for v in specs}
            rest = [w for w in zs if w != z]
            if BayesNet({v: {'parents': parents[v]} for v in specs}).d_separated(list(ys), z, list(xs) + rest):
                xs[z] = zs.pop(z)
                moved = True
                break
    f = ID(set(ys) | set(zs), set(xs), P, V, G)
    f = fix(f, {**xs, **zs})
    f = (f[0], f[1] / f[1].sum())
    return np.transpose(f[1], [f[0].index(v) for v in ys])


def topological(specs):
    order, left = [], dict(specs)
    while left:
        ready = sorted(v for v, s in left.items() if all(p in order for p in s['parents']))
        order += ready
        for v in ready:
            del left[v]
    return order


def query_text(ys, xs, zs):
    parts = ([f"do({', '.join(f'{k}={v}' for k, v in xs.items())})"] if xs else []) + \
        [f'{k}={v}' for k, v in zs.items()]
    return ', '.join(ys) + (' | ' + ', '.join(parts) if parts else '')


def confounded_specs(rng):
    """Binary observed V0..Vn-1 with random arrows, plus hidden U0, U1 that
    each cause two or three observed variables (common causes on purpose)."""
    n = int(rng.integers(3, 6))
    names = [f'V{i}' for i in range(n)]
    parents = {v: [p for p in names[:i] if rng.random() < 0.45] for i, v in enumerate(names)}
    hidden = [f'U{j}' for j in range(int(rng.integers(1, 3)))]
    for u in hidden:
        for c in rng.choice(names, size=int(rng.integers(2, min(3, n) + 1)), replace=False):
            parents[str(c)].append(u)
    specs = {u: {'parents': [], 'values': rng.dirichlet([1, 1], 1).T.tolist()} for u in hidden}
    for v in names:
        specs[v] = {'parents': parents[v], 'values': rng.dirichlet([1, 1], 2 ** len(parents[v])).T.tolist()}
    return specs, hidden


def random_case(seed):
    rng = np.random.default_rng(160000 + seed)
    if seed % 2:
        specs, names, _ = random_specs(rng, n_min=4, n_max=7, max_card=2)
        hidden = sorted(rng.choice(names, size=int(rng.integers(1, 3)), replace=False).tolist())
    else:
        specs, hidden = confounded_specs(rng)
    observed = sorted(v for v in specs if v not in hidden)
    picks = rng.permutation(observed).tolist()
    nx, ny = int(rng.integers(1, 3)), int(rng.integers(1, 3))
    xs = {v: int(rng.integers(2)) for v in picks[:nx]}
    ys = picks[nx:nx + ny]
    rest = picks[nx + ny:]
    zs = {v: int(rng.integers(2)) for v in rest[:int(rng.integers(0, 2))]}
    return specs, hidden, ys, xs, zs


@pytest.mark.parametrize('seed', range(400))
def test_random_networks_against_the_formula(seed):
    specs, hidden, ys, xs, zs = random_case(seed)
    if not ys:
        return
    net = BayesNet(specs)
    claimed = net.identifiable(query_text(ys, xs, zs), hidden=hidden)
    try:
        answer = oracle(specs, hidden, ys, xs, zs)
    except Fail:
        assert claimed is False
        return
    assert claimed is True
    truth = net.predict_proba(ys, zs or None, do=xs).values
    np.testing.assert_allclose(answer, truth, atol=1e-9)


def test_the_random_cases_include_both_answers():
    answers = [BayesNet(c[0]).identifiable(query_text(*c[2:]), hidden=c[1])
               for c in map(random_case, range(400)) if c[2]]
    assert answers.count(True) > 100 and answers.count(False) > 40, (answers.count(True), answers.count(False))


def graph(edges, extra=()):
    names = sorted({v for e in edges for v in e} | set(extra))
    return BayesNet({v: {'states': [0, 1], 'parents': [a for a, b in edges if b == v]} for v in names})


@pytest.mark.parametrize('edges, query, hidden, expected', [
    ([('Z', 'X'), ('Z', 'Y'), ('X', 'Y')], 'Y | do(X)', [], True),                       # no hidden variables
    ([('U', 'X'), ('U', 'Y'), ('X', 'Y')], 'Y | do(X)', ['U'], False),                   # the bow
    ([('U', 'X'), ('U', 'Y'), ('X', 'Y')], 'Y | X', ['U'], True),                        # no do: always
    ([('U', 'X'), ('U', 'Z'), ('Z', 'Y'), ('X', 'Y')], 'Y | do(X)', ['U'], True),        # back-door through Z
    ([('U', 'X'), ('U', 'Y'), ('X', 'M'), ('M', 'Y')], 'Y | do(X)', ['U'], True),        # front-door
    ([('Z', 'X'), ('X', 'Y'), ('U', 'X'), ('U', 'Y')], 'Y | do(X)', ['U'], False),       # instrument
    ([('W', 'Z'), ('Z', 'X'), ('X', 'Y'), ('U1', 'W'), ('U1', 'X'), ('U2', 'W'), ('U2', 'Y')],
     'Y | do(X)', ['U1', 'U2'], True),                                                   # Napkin
    ([('U', 'X'), ('U', 'M'), ('X', 'M'), ('M', 'Y')], 'Y | do(X)', ['U'], False),       # confounded mediator
    ([('U', 'X'), ('U', 'Z'), ('Z', 'Y'), ('X', 'Y')], 'Y | do(X), Z', ['U'], True),     # IDC moves Z into do
    ([('U', 'X'), ('U', 'Y'), ('X', 'Y'), ('Y', 'Z')], 'Y | do(X), Z', ['U'], False),    # still the bow
    ([('U', 'X'), ('U', 'Y'), ('X', 'Y')], 'X | do(Y)', ['U'], True),                    # X does not depend on Y
    ([('U', 'X'), ('U', 'Y'), ('X', 'Y')], 'Y | do(X=1)', ['U'], False),                 # states are allowed
    ([('U', 'X'), ('U', 'H'), ('H', 'Y'), ('X', 'Y')], 'Y | do(X)', ['U', 'H'], False),  # a bow through a hidden chain
    ([('X', 'H'), ('H', 'Y')], 'Y | do(X)', ['H'], True),                                # a hidden mediator
    ([('U', 'X'), ('U', 'Z'), ('X', 'Z'), ('Z', 'Y')], 'Y | do(X), Z', ['U'], True),     # needs Z's arrow out removed
    ([('U', 'X'), ('U', 'Z'), ('X', 'Z'), ('Z', 'Y')], 'Y, Z | do(X)', ['U'], False),    # ...which P(y, z | do(x)) is not
])
def test_textbook_cases(edges, query, hidden, expected):
    assert graph(edges).identifiable(query, hidden=hidden) is expected


@pytest.mark.parametrize('edges, ys, xs, zs, hidden', [
    ([('U', 'X'), ('U', 'Y'), ('X', 'M'), ('M', 'Y')], ['Y'], {'X': 1}, {}, ['U']),
    ([('W', 'Z'), ('Z', 'X'), ('X', 'Y'), ('U1', 'W'), ('U1', 'X'), ('U2', 'W'), ('U2', 'Y')], ['Y'], {'X': 0}, {}, ['U1', 'U2']),
    ([('U', 'X'), ('U', 'Z'), ('X', 'Z'), ('Z', 'Y')], ['Y'], {'X': 1}, {'Z': 0}, ['U']),
    ([('X', 'H'), ('H', 'Y')], ['Y'], {'X': 1}, {}, ['H']),
])
def test_identifiable_textbook_cases_hold_numerically(edges, ys, xs, zs, hidden):
    rng = np.random.default_rng(len(edges))
    names = topological({v: {'parents': [a for a, b in edges if b == v]} for e in edges for v in e})
    specs = {}
    for v in names:
        ps = [a for a, b in edges if b == v]
        specs[v] = {'parents': ps, 'values': rng.dirichlet([1, 1], 2 ** len(ps)).T.tolist()}
    truth = BayesNet(specs).predict_proba(ys, zs or None, do=xs).values
    np.testing.assert_allclose(oracle(specs, hidden, ys, xs, zs), truth, atol=1e-12)


def test_textbook_formulas_hold_numerically():
    # The front-door case: the oracle's formula equals the true effect.
    rng = np.random.default_rng(1)
    specs = {'U': {'parents': [], 'values': rng.dirichlet([1, 1], 1).T.tolist()}}
    for v, ps in [('X', ['U']), ('M', ['X']), ('Y', ['U', 'M'])]:
        specs[v] = {'parents': ps, 'values': rng.dirichlet([1, 1], 2 ** len(ps)).T.tolist()}
    truth = BayesNet(specs).predict_proba('Y', do={'X': 1}).values
    np.testing.assert_allclose(oracle(specs, ['U'], ['Y'], {'X': 1}, {}), truth, atol=1e-12)
    with pytest.raises(Fail):   # and the bow fails in the oracle too
        oracle({'U': specs['U'], 'X': specs['X'],
                'Y': {'parents': ['U', 'X'], 'values': specs['Y']['values']}}, ['U'], ['Y'], {'X': 1}, {})


def confounded_with_mediator():
    # U -> X, U -> Y, X -> M -> Y and X -> Y: the front door is broken by X -> Y,
    # so P(Y | do(X)) is not identifiable, but P(Y | do(M)) is (adjust for X).
    rng = np.random.default_rng(2)
    spec = {'U': {'states': [0, 1], 'cpt': [0.4, 0.6]}}
    for v, ps in [('X', ['U']), ('M', ['X']), ('Y', ['U', 'X', 'M'])]:
        spec[v] = {'states': [0, 1], 'parents': ps, 'values': rng.dirichlet([2, 2], 2 ** len(ps)).T.tolist()}
    truth = BayesNet(spec)
    rows = []                       # 1000 rows in the true proportions, without U
    for x, m, y in np.ndindex(2, 2, 2):
        rows += [{'X': x, 'M': m, 'Y': y}] * int(round(1000 * truth.P(f'X={x}, M={m}, Y={y}')))
    model = BayesNet({'U': {'states': [0, 1]}, 'X': 'U', 'M': 'X', 'Y': ['U', 'X', 'M']})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        model.fit(rows, max_iter=30)
    return model


def test_fit_records_hidden_variables_and_queries_warn():
    model = confounded_with_mediator()
    assert model.hidden == ['U']
    assert model.identifiable('Y | do(M)') is True
    assert model.identifiable('Y | do(X)') is False
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        model.P('Y=1 | do(M=1)')                                     # identifiable: no warning
        model.P('Y=1 | X=1')                                         # no do: no warning
        model.identifiable('Y | do(X)')                              # asking is not a query
    with pytest.warns(UserWarning, match='not identifiable'):
        model.P('Y=1 | do(X=1)')
    with pytest.warns(UserWarning, match="'U'"):
        model.predict('Y', do={'X': 1})
    with pytest.warns(UserWarning, match='not identifiable'):
        model.predict_proba('Y', [{'M': 0}, {'M': 1}], do={'X': 1})
    assert BayesNet({'A': {'states': [0, 1]}, 'B': 'A'}).fit([{'A': 0, 'B': 1}, {'A': 1, 'B': 0}]).hidden == []
    assert graph([('A', 'B')]).hidden == []


@pytest.mark.parametrize('query, hidden, match', [
    ('U | do(X)', ['U'], 'hidden'),
    ('Y | do(U)', ['U'], 'hidden'),
    ('Y | do(X), U', ['U'], 'hidden'),
    ('Y | do(X)', ['Q'], 'unknown'),
    ('Y | do(Q)', ['U'], 'unknown'),
    ('Y | do(X), X', ['U'], 'twice'),
    ('Y, X | do(X)', ['U'], 'overlap'),
])
def test_errors(query, hidden, match):
    with pytest.raises(ValueError, match=match):
        graph([('U', 'X'), ('U', 'Y'), ('X', 'Y')]).identifiable(query, hidden=hidden)
