"""SEMANTICS.md §1-2: the engine against brute-force enumeration of the joint."""
import numpy as np
import pytest
from conftest import brute_query, random_query, random_specs

from bayesq import BayesNet, Distribution

SEEDS = range(300)


@pytest.mark.parametrize('seed', SEEDS)
def test_distributions_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    specs, names, cards = random_specs(rng, zero_prob=0.15)
    net = BayesNet(specs)
    for _ in range(5):
        q, ev, _ = random_query(rng, names, cards)
        expected = brute_query(specs, q, ev)
        if expected is None:
            with pytest.raises(ValueError, match='impossible'):
                net.predict_proba(q, ev)
            continue
        result = net.predict_proba(q, ev)
        assert result.variables == q
        assert list(result.cardinality) == [cards[v] for v in q]
        np.testing.assert_allclose(result.values, expected, atol=1e-12)


@pytest.mark.parametrize('seed', range(40))
def test_larger_networks_match_brute_force(seed):
    rng = np.random.default_rng(1000 + seed)
    specs, names, cards = random_specs(rng, n_min=8, n_max=11, max_card=3, max_parents=4)
    net = BayesNet(specs)
    for _ in range(3):
        q, ev, _ = random_query(rng, names, cards, max_evidence=4)
        np.testing.assert_allclose(net.predict_proba(q, ev).values, brute_query(specs, q, ev), atol=1e-12)


def test_lookup_get_value_and_values_agree():
    rng = np.random.default_rng(7)
    specs, names, cards = random_specs(rng, n_min=5, n_max=5)
    d = BayesNet(specs).predict_proba(names[:2], {names[3]: 0})
    assert d.values.sum() == pytest.approx(1.0)
    for a in range(cards[names[0]]):
        for b in range(cards[names[1]]):
            assert d.get_value(**{names[0]: a, names[1]: b}) == d.values[a, b] == d[a, b]
    assert d.to_dict() == {(a, b): d.values[a, b] for a in range(cards[names[0]]) for b in range(cards[names[1]])}


def test_single_variable_distribution():
    d = BayesNet({'X': {'states': ['a', 'b'], 'values': [[0.3], [0.7]]}}).predict_proba('X')
    assert isinstance(d, Distribution)
    assert d.state_names == {'X': ['a', 'b']}
    assert d['b'] == pytest.approx(0.7)
    assert d.to_dict() == {'a': pytest.approx(0.3), 'b': pytest.approx(0.7)}


def test_bad_lookups():
    d = BayesNet({'X': {'values': [[0.3], [0.7]]}}).predict_proba('X')
    for bad in [lambda: d.get_value(), lambda: d.get_value(X=2), lambda: d.get_value(X=0, Y=1),
                lambda: d[2], lambda: d[0, 1]]:
        with pytest.raises((ValueError, KeyError)):
            bad()


# §1 validity

def test_wrong_number_of_columns():
    with pytest.raises(ValueError, match='shape'):
        BayesNet({'A': {'values': [[0.5], [0.5]]},
                  'B': {'parents': 'A', 'values': [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]}})


def test_ragged_values():
    with pytest.raises(ValueError, match='2-D|shape'):
        BayesNet({'A': {'values': [[0.5, 0.2], [0.5]]}})


def test_one_dimensional_values():
    with pytest.raises(ValueError, match='2-D'):
        BayesNet({'A': {'values': [0.5, 0.5]}})


def test_negative_values():
    with pytest.raises(ValueError, match='non-negative'):
        BayesNet({'A': {'values': [[1.2], [-0.2]]}})


def test_tolerance_matches_pgmpy():
    # pgmpy accepts columns within atol=0.01 of 1 and does not renormalise.
    assert BayesNet({'A': {'values': [[0.4], [0.595]]}}).P('A=1') == pytest.approx(0.595 / 0.995)
    with pytest.raises(ValueError, match='column'):
        BayesNet({'A': {'values': [[0.4], [0.58]]}})


def test_variable_with_one_state():
    net = BayesNet({'A': {'values': [[1.0]]}, 'B': {'parents': 'A', 'values': [[0.25], [0.75]]}})
    assert net.P('B=1 | A=0') == pytest.approx(0.75)


def test_inspection():
    net = BayesNet({'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
                    'Wet': {'parents': 'Rain', 'values': [[0.9, 0.2], [0.1, 0.8]]}})
    assert net.variables == ['Rain', 'Wet']
    assert net.states == {'Rain': ['no', 'yes'], 'Wet': [0, 1]}
    assert net.parents == {'Rain': [], 'Wet': ['Rain']}
    np.testing.assert_allclose(net.values('Wet'), [[0.9, 0.2], [0.1, 0.8]])
    np.testing.assert_allclose(net.values('Rain'), [[0.8], [0.2]])


def test_impossible_evidence_is_public_and_a_value_error():
    import bayesq
    from bayesq import ImpossibleEvidence
    assert 'ImpossibleEvidence' in bayesq.__all__ and issubclass(ImpossibleEvidence, ValueError)
    net = BayesNet({'A': {'states': ['x', 'y'], 'cpt': [1.0, 0.0]}, 'B': {'states': [0, 1], 'parents': 'A', 'cpt': {'x': {1: 0.5}, 'y': {1: 0.5}}}})
    for call in [lambda: net.P('B=1 | A=y'), lambda: net.predict('B', {'A': 'y'}),
                 lambda: net.explain('B=1', {'A': 'y'}), lambda: net.rank_observations('B', {'A': 'y'})]:
        with pytest.raises(ImpossibleEvidence, match='impossible'):
            call()
