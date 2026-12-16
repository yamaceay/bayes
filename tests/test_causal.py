"""SEMANTICS.md §3: interventions, P(Q | do(X=x), E=e)."""
import warnings
from fractions import Fraction as F

import numpy as np
import pytest
from conftest import brute_query, random_query, random_specs

from bayesq import BayesNet

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    from pgmpy.inference import CausalInference
    from test_pgmpy_parity import to_pgmpy


def descendants(specs, roots):
    children = {}
    for v, s in specs.items():
        for p in s.get('parents', []):
            children.setdefault(p, []).append(v)
    seen, stack = set(), list(roots)
    while stack:
        for c in children.get(stack.pop(), []):
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return seen


# Against the definition (truncated factorisation, enumerated).

@pytest.mark.parametrize('seed', range(300))
def test_do_queries_match_truncated_factorisation(seed):
    rng = np.random.default_rng(9000 + seed)
    specs, names, cards = random_specs(rng, n_min=3, zero_prob=0.1)
    net = BayesNet(specs)
    for _ in range(4):
        q, ev, rest = random_query(rng, names, cards)
        if not rest:
            continue
        nd = int(rng.integers(1, min(2, len(rest)) + 1))
        do = {v: int(rng.integers(cards[v])) for v in rest[:nd]}
        expected = brute_query(specs, q, ev, do=do)
        if expected is None:
            with pytest.raises(ValueError, match='impossible'):
                net.predict_proba(q, ev, do=do)
            continue
        np.testing.assert_allclose(net.predict_proba(q, ev, do=do).values, expected, atol=1e-12)


# Hand-computed: the kidney-stone data (Charig et al. 1986), the standard
# Simpson's-paradox example (Pearl, Glymour & Jewell 2016, §1.2 and §3.2).
# Z = stone size (0 small, 1 large), T = treatment (0 A, 1 B), R = recovered.

N_SMALL, N_LARGE = 357, 343
TREATED = {(0, 0): 87, (0, 1): 263, (1, 0): 270, (1, 1): 80}          # (T, Z): patients
RECOVERED = {(0, 0): 81, (0, 1): 192, (1, 0): 234, (1, 1): 55}        # (T, Z): recovered


def kidney_net():
    p_z = [F(N_SMALL, 700), F(N_LARGE, 700)]
    p_t = {(t, z): F(TREATED[t, z], (N_SMALL, N_LARGE)[z]) for t in (0, 1) for z in (0, 1)}
    p_r = {(t, z): F(RECOVERED[t, z], TREATED[t, z]) for t in (0, 1) for z in (0, 1)}
    cols = [(0, 0), (0, 1), (1, 0), (1, 1)]  # (T, Z), Z changes fastest
    return BayesNet({
        'R': {'parents': ['T', 'Z'], 'values': [[float(1 - p_r[c]) for c in cols], [float(p_r[c]) for c in cols]]},
        'T': {'parents': 'Z', 'values': [[float(p_t[0, 0]), float(p_t[0, 1])], [float(p_t[1, 0]), float(p_t[1, 1])]]},
        'Z': {'values': [[float(p_z[0])], [float(p_z[1])]]},
    }), p_z, p_r


def test_kidney_stones_observational():
    net, _, _ = kidney_net()
    # 273/350 recovered on A, 289/350 on B: B looks better.
    assert net.P('R=1 | T=0') == pytest.approx(273 / 350)
    assert net.P('R=1 | T=1') == pytest.approx(289 / 350)


def test_kidney_stones_interventional():
    net, p_z, p_r = kidney_net()
    # Adjustment for the confounder: P(R=1 | do(T=t)) = sum_z P(R=1 | t, z) P(z).
    for t in (0, 1):
        expected = float(sum(p_r[t, z] * p_z[z] for z in (0, 1)))
        assert net.predict_proba('R', do={'T': t})[1] == pytest.approx(expected, abs=1e-12)
    a, b = net.P('R=1 | do(T=0)'), net.P('R=1 | do(T=1)')
    assert a == pytest.approx(0.8325, abs=1e-4) and b == pytest.approx(0.7789, abs=1e-4)
    assert a > b  # A is better once stone size is accounted for: the paradox resolved


# Properties from SEMANTICS.md §3.

@pytest.mark.parametrize('seed', range(60))
def test_ancestors_are_unaffected(seed):
    rng = np.random.default_rng(12000 + seed)
    specs, names, cards = random_specs(rng, n_min=4)
    net = BayesNet(specs)
    x = names[int(rng.integers(len(names)))]
    others = [v for v in names if v != x and v not in descendants(specs, [x])]
    if not others:
        return
    a = others[int(rng.integers(len(others)))]
    np.testing.assert_allclose(net.predict_proba(a, do={x: 0}).values, net.predict_proba(a).values, atol=1e-12)


@pytest.mark.parametrize('seed', range(60))
def test_intervening_on_a_root_equals_conditioning(seed):
    rng = np.random.default_rng(13000 + seed)
    specs, names, cards = random_specs(rng, n_min=3)
    net = BayesNet(specs)
    x = next(v for v, s in specs.items() if not s['parents'])
    q, ev, _ = random_query(rng, [v for v in names if v != x], cards)
    try:
        expected = net.predict_proba(q, {**ev, x: 1}).values
    except ValueError:
        return
    np.testing.assert_allclose(net.predict_proba(q, ev, do={x: 1}).values, expected, atol=1e-12)


def test_evidence_downstream_of_outcome():
    # Z -> X, Z -> Y, X -> Y, Y -> E. With E observed after intervening on X:
    # P(y | do(x), e) is proportional to P(e | y) * sum_z P(z) P(y | x, z).
    pz = [0.3, 0.7]
    px = [[0.9, 0.2], [0.1, 0.8]]                                # P(X | Z)
    py1 = {(0, 0): 0.1, (0, 1): 0.5, (1, 0): 0.6, (1, 1): 0.9}   # P(Y=1 | X, Z)
    pe1 = [0.2, 0.85]                                            # P(E=1 | Y)
    cols = [(0, 0), (0, 1), (1, 0), (1, 1)]
    net = BayesNet({
        'Z': {'values': [[pz[0]], [pz[1]]]},
        'X': {'parents': 'Z', 'values': px},
        'Y': {'parents': ['X', 'Z'], 'values': [[1 - py1[c] for c in cols], [py1[c] for c in cols]]},
        'E': {'parents': 'Y', 'values': [[1 - pe1[0], 1 - pe1[1]], [pe1[0], pe1[1]]]},
    })
    x = 1
    p_y1_do = sum(pz[z] * py1[x, z] for z in (0, 1))
    unnorm = [pe1[0] * (1 - p_y1_do), pe1[1] * p_y1_do]
    expected = np.array(unnorm) / sum(unnorm)
    np.testing.assert_allclose(net.predict_proba('Y', {'E': 1}, do={'X': x}).values, expected, atol=1e-12)


# Against pgmpy, where pgmpy is correct (no evidence; query not an ancestor).

@pytest.mark.parametrize('seed', range(100))
def test_do_without_evidence_matches_pgmpy(seed):
    rng = np.random.default_rng(14000 + seed)
    specs, names, _ = random_specs(rng, n_min=3)
    net = BayesNet(specs)
    causal = CausalInference(to_pgmpy(specs).model)
    x = names[int(rng.integers(len(names)))]
    candidates = [v for v in names if v != x]
    q = [candidates[int(rng.integers(len(candidates)))]]
    if x in descendants(specs, q):
        return  # pgmpy rejects querying an ancestor of the intervention
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        theirs = causal.query(q, do={x: 0}, show_progress=False)
    np.testing.assert_allclose(net.predict_proba(q, do={x: 0}).values, theirs.values, atol=1e-10)


def test_pgmpy_disagrees_with_definition_when_evidence_is_given():
    # Documents SEMANTICS.md §3, difference 2. If pgmpy fixes this, this test
    # fails and the document should be updated.
    specs = {
        'Z': {'parents': [], 'values': [[0.3], [0.7]]},
        'X': {'parents': ['Z'], 'values': [[0.9, 0.2], [0.1, 0.8]]},
        'Y': {'parents': ['X', 'Z'], 'values': [[0.9, 0.5, 0.4, 0.1], [0.1, 0.5, 0.6, 0.9]]},
        'E': {'parents': ['Y'], 'values': [[0.8, 0.15], [0.2, 0.85]]},
    }
    truth = brute_query(specs, ['Y'], {'E': 1}, do={'X': 1})
    ours = BayesNet(specs).predict_proba('Y', {'E': 1}, do={'X': 1}).values
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        theirs = CausalInference(to_pgmpy(specs).model).query(
            ['Y'], do={'X': 1}, evidence={'E': 1}, show_progress=False).values
    np.testing.assert_allclose(ours, truth, atol=1e-12)
    assert not np.allclose(theirs, truth, atol=1e-3)


# Arguments and printing.

@pytest.fixture
def net():
    return kidney_net()[0]


def test_do_shows_in_notation(net):
    assert 'P(R | do(T=1), Z=0)' in repr(net.predict_proba('R', {'Z': 0}, do={'T': 1}))


def test_do_overlapping_query(net):
    with pytest.raises(ValueError, match='intervened'):
        net.predict_proba('R', do={'R': 1})


def test_do_overlapping_evidence(net):
    with pytest.raises(ValueError, match='intervened'):
        net.predict_proba('R', {'T': 0}, do={'T': 1})


def test_do_unknown_variable(net):
    with pytest.raises(ValueError, match="unknown variable 'Q'"):
        net.predict_proba('R', do={'Q': 1})


def test_do_bad_state(net):
    with pytest.raises(ValueError, match='not a state'):
        net.predict_proba('R', do={'T': 3})


def test_do_needs_a_mapping(net):
    with pytest.raises(TypeError):
        net.predict_proba('R', do=['T'])


def test_p_string_twice_in_conditions(net):
    with pytest.raises(ValueError, match='twice'):
        net.P('R | do(T=0), do(T=1)')
