"""SEMANTICS.md §1–2: the engine against brute-force enumeration of the joint."""
import numpy as np
import pytest
from conftest import brute_query, random_query, random_specs

from bayesq import BayesModel, Factor

SEEDS = range(300)


@pytest.mark.parametrize('seed', SEEDS)
def test_observational_queries_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    specs, names, cards = random_specs(rng, zero_prob=0.15)
    model = BayesModel.given(specs)
    for _ in range(5):
        q, ev, _ = random_query(rng, names, cards)
        expected = brute_query(specs, q, ev)
        if expected is None:
            with pytest.raises(ValueError, match='impossible'):
                model.when(q, ev).then()
            continue
        result = model.when(q, ev).then().cpd
        assert result.variables == q
        assert list(result.cardinality) == [cards[v] for v in q]
        np.testing.assert_allclose(result.values, expected, atol=1e-12)


@pytest.mark.parametrize('seed', range(40))
def test_larger_networks_match_brute_force(seed):
    rng = np.random.default_rng(1000 + seed)
    specs, names, cards = random_specs(rng, n_min=8, n_max=11, max_card=3, max_parents=4)
    model = BayesModel.given(specs)
    for _ in range(3):
        q, ev, _ = random_query(rng, names, cards, max_evidence=4)
        expected = brute_query(specs, q, ev)
        np.testing.assert_allclose(model.when(q, ev).then().cpd.values, expected, atol=1e-12)


def test_result_sums_to_one_and_get_value_matches_values():
    rng = np.random.default_rng(7)
    specs, names, cards = random_specs(rng, n_min=5, n_max=5)
    model = BayesModel.given(specs)
    f = model.when(names[:2], {names[3]: 0}).then().cpd
    assert f.values.sum() == pytest.approx(1.0)
    for a in range(cards[names[0]]):
        for b in range(cards[names[1]]):
            assert f.get_value(**{names[0]: a, names[1]: b}) == f.values[a, b]


def test_factor_is_exported_type():
    m = BayesModel.given([{'variable': 'X', 'values': [[0.3], [0.7]]}])
    f = m.when('X').then().cpd
    assert isinstance(f, Factor)
    assert f.state_names == {'X': [0, 1]}
    np.testing.assert_allclose(f.values, [0.3, 0.7])


def test_get_value_rejects_bad_assignment():
    m = BayesModel.given([{'variable': 'X', 'values': [[0.3], [0.7]]}])
    f = m.when('X').then().cpd
    with pytest.raises(ValueError):
        f.get_value()
    with pytest.raises(ValueError):
        f.get_value(X=2)
    with pytest.raises(ValueError):
        f.get_value(X=0, Y=1)


# §1 validity

def test_wrong_number_of_columns():
    with pytest.raises(ValueError, match='shape'):
        BayesModel.given([
            {'variable': 'A', 'values': [[0.5], [0.5]]},
            {'variable': 'B', 'values': [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]], 'evidences': ['A']},
        ])


def test_ragged_values():
    with pytest.raises(ValueError, match='2-D|shape'):
        BayesModel.given([{'variable': 'A', 'values': [[0.5, 0.2], [0.5]]}])


def test_one_dimensional_values():
    with pytest.raises(ValueError, match='2-D'):
        BayesModel.given([{'variable': 'A', 'values': [0.5, 0.5]}])


def test_negative_values():
    with pytest.raises(ValueError, match='non-negative'):
        BayesModel.given([{'variable': 'A', 'values': [[1.2], [-0.2]]}])


def test_tolerance_matches_pgmpy():
    # pgmpy accepts columns within atol=0.01 of 1 and does not renormalise.
    m = BayesModel.given([{'variable': 'A', 'values': [[0.4], [0.595]]}])
    assert m.when('A').then().cpd.values[1] == pytest.approx(0.595 / 0.995)
    with pytest.raises(ValueError, match='column'):
        BayesModel.given([{'variable': 'A', 'values': [[0.4], [0.58]]}])


def test_variable_with_one_state():
    m = BayesModel.given([
        {'variable': 'A', 'values': [[1.0]]},
        {'variable': 'B', 'values': [[0.25], [0.75]], 'evidences': ['A']},
    ])
    assert m.when('B', {'A': 0}).then().cpd.values[1] == pytest.approx(0.75)
