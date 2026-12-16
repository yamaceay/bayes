"""SEMANTICS.md §1 (states, cpt), §3a (map) and §6 (probability strings)."""
import itertools
import warnings

import numpy as np
import pytest
from conftest import brute_query, random_query, random_specs

from bayesq import BayesModel, Factor

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    from pgmpy.models import DiscreteBayesianNetwork

WATER = [
    {'variable': 'Rain', 'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
    {'variable': 'Sprinkler', 'states': ['off', 'on'], 'evidences': ['Rain'],
     'cpt': {'no': {'on': 0.01}, 'yes': {'on': 0.4}}},
    {'variable': 'GrassWet', 'states': ['dry', 'wet'], 'evidences': ['Rain', 'Sprinkler'],
     'cpt': {('no', 'off'): {'wet': 0.1}, ('no', 'on'): {'wet': 0.9},
             ('yes', 'off'): {'wet': 0.9}, ('yes', 'on'): {'wet': 0.99}}},
]

# The same model by index, as in examples/01_water.py.
WATER_BY_INDEX = [
    {'variable': 'Rain', 'values': [[0.8], [0.2]]},
    {'variable': 'Sprinkler', 'values': [[0.99, 0.6], [0.01, 0.4]], 'evidences': ['Rain']},
    {'variable': 'GrassWet', 'values': [[0.9, 0.1, 0.1, 0.01], [0.1, 0.9, 0.9, 0.99]],
     'evidences': ['Rain', 'Sprinkler']},
]


@pytest.fixture
def water():
    return BayesModel.given(WATER)


def name_states(rng, specs):
    """Give every variable random distinct string states."""
    named = []
    for s in specs:
        k = len(s['values'])
        states = [f"s{int(i)}" for i in rng.permutation(10)[:k]]
        named.append({**s, 'states': states})
    return named


# §1 states

def test_named_states_give_same_numbers_as_indices(water):
    by_index = BayesModel.given(WATER_BY_INDEX)
    np.testing.assert_allclose(water.when('GrassWet', {'Rain': 'yes'}).then().cpd.values,
                               by_index.when('GrassWet', {'Rain': 1}).then().cpd.values)


def test_named_results_use_names(water):
    result = water.when('GrassWet', {'Rain': 'yes'}).then()
    assert result.cpd.state_names == {'GrassWet': ['dry', 'wet']}
    assert result.cpd.get_value(GrassWet='wet') == pytest.approx(0.936)
    assert str(result).startswith('P(GrassWet | Rain=yes)')
    assert 'GrassWet(wet)' in str(result.cpd)


def test_named_do(water):
    result = water.when('GrassWet').do({'Sprinkler': 'on'}).then()
    assert result.cpd.get_value(GrassWet='wet') == pytest.approx(0.8 * 0.9 + 0.2 * 0.99)
    assert str(result).startswith('P(GrassWet | do(Sprinkler=on))')


def test_index_is_not_a_named_state(water):
    with pytest.raises(ValueError, match=r"Rain=1 is not a state of Rain; its states are \['no', 'yes'\]"):
        water.when('GrassWet', {'Rain': 1})
    with pytest.raises(ValueError, match='not a state'):
        water.when('GrassWet').do({'Sprinkler': 0})


def test_float_and_bool_are_not_int_states():
    m = BayesModel.given(WATER_BY_INDEX)
    for bad in (1.0, True):
        with pytest.raises(ValueError, match='not a state'):
            m.when('GrassWet', {'Rain': bad})


def test_numpy_int_is_an_int_state():
    m = BayesModel.given(WATER_BY_INDEX)
    assert m.when('GrassWet', {'Rain': np.int64(1)}).then().cpd.values[1] == pytest.approx(0.936)


def test_int_states_can_be_any_ints():
    m = BayesModel.given([{'variable': 'Dice', 'states': [1, 2, 3], 'values': [[0.5], [0.3], [0.2]]}])
    assert m.when('Dice').then().cpd.get_value(Dice=3) == pytest.approx(0.2)
    assert m.P('Dice=3') == pytest.approx(0.2)


@pytest.mark.parametrize('states, match', [
    (['a', 'a'], 'twice'),
    ([1, '1'], 'twice'),
    (['a'], 'states'),
    ([True, False], 'str or an int'),
    ([1.5, 2.5], 'str or an int'),
])
def test_invalid_states(states, match):
    with pytest.raises(ValueError, match=match):
        BayesModel.given([{'variable': 'A', 'states': states, 'values': [[0.5], [0.5]]}])


@pytest.mark.parametrize('seed', range(80))
def test_random_named_networks_match_pgmpy(seed):
    rng = np.random.default_rng(30000 + seed)
    specs, names, cards = random_specs(rng)
    named = name_states(rng, specs)
    states = {s['variable']: s['states'] for s in named}
    model = BayesModel.given(named)
    theirs = DiscreteBayesianNetwork([(p, s['variable']) for s in named for p in s.get('evidences', [])])
    theirs.add_nodes_from(states)
    for s in named:
        parents = s.get('evidences', [])
        theirs.add_cpds(TabularCPD(s['variable'], cards[s['variable']], s['values'],
                                   evidence=parents or None, evidence_card=[cards[p] for p in parents] or None,
                                   state_names={v: states[v] for v in [s['variable'], *parents]}))
    engine = VariableElimination(theirs)
    for _ in range(4):
        q, ev, _ = random_query(rng, names, cards)
        named_ev = {v: states[v][i] for v, i in ev.items()}
        a = model.when(q, named_ev).then().cpd
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            b = engine.query(q, evidence=named_ev or None, show_progress=False)
        assert a.state_names == b.state_names
        np.testing.assert_allclose(a.values, b.values, atol=1e-10)
        assert str(a) == str(b)


# §1 cpt

def test_cpt_equals_values(water):
    by_index = BayesModel.given(WATER_BY_INDEX)
    for q, ev, ev_i in [('Rain', {'GrassWet': 'wet'}, {'GrassWet': 1}),
                        ('Sprinkler', {'GrassWet': 'wet', 'Rain': 'no'}, {'GrassWet': 1, 'Rain': 0})]:
        np.testing.assert_allclose(water.when(q, ev).then().cpd.values,
                                   by_index.when(q, ev_i).then().cpd.values, atol=1e-12)


@pytest.mark.parametrize('seed', range(60))
def test_cpt_round_trip(seed):
    """Writing a random `values` table as `cpt` gives the same model."""
    rng = np.random.default_rng(31000 + seed)
    specs, names, cards = random_specs(rng)
    named = name_states(rng, specs)
    states = {s['variable']: s['states'] for s in named}
    as_cpt = []
    for s in named:
        parents = s.get('evidences', [])
        table = np.asarray(s['values'])
        rest = {k: v for k, v in s.items() if k != 'values'}
        if not parents:
            as_cpt.append({**rest, 'cpt': dict(zip(s['states'], table[:, 0]))})
            continue
        combos = itertools.product(*[states[p] for p in parents])
        cpt = {}
        for col, combo in enumerate(combos):
            dist = dict(zip(s['states'], table[:, col]))
            if rng.random() < 0.5:
                del dist[s['states'][int(rng.integers(len(s['states'])))]]  # leave one out
            key = combo[0] if len(parents) == 1 and rng.random() < 0.5 else combo
            cpt[key] = dist if rng.random() < 0.7 else [table[i, col] for i in range(len(s['states']))]
        as_cpt.append({**rest, 'cpt': cpt})
    a, b = BayesModel.given(named), BayesModel.given(as_cpt)
    for _ in range(3):
        q, ev, _ = random_query(rng, names, cards)
        named_ev = {v: states[v][i] for v, i in ev.items()}
        np.testing.assert_allclose(a.when(q, named_ev).then().cpd.values,
                                   b.when(q, named_ev).then().cpd.values, atol=1e-12)


def _cpt_model(cpt, states=('no', 'yes'), parents=None, parent_states=('lo', 'hi')):
    specs = [{'variable': 'A', 'states': list(states), 'cpt': cpt, **({'evidences': ['B']} if parents else {})}]
    if parents:
        specs.append({'variable': 'B', 'states': list(parent_states), 'cpt': [0.5, 0.5]})
    return BayesModel.given(specs)


@pytest.mark.parametrize('cpt, match', [
    ({'maybe': 0.5}, "unknown state 'maybe'"),
    ({}, 'at most one'),
    ({'yes': 1.2}, 'more than 1'),
    ([0.5, 0.3, 0.2], 'one probability per state'),
    ({'yes': 0.5, 'no': 0.4}, 'column'),
    ('0.5', 'list or a dict'),
])
def test_invalid_root_cpt(cpt, match):
    with pytest.raises(ValueError, match=match):
        _cpt_model(cpt)


@pytest.mark.parametrize('cpt, match', [
    ({'lo': {'yes': 0.5}}, r"missing .*\('hi',\)"),
    ({'lo': {'yes': 0.5}, ('lo',): {'yes': 0.5}, 'hi': [0.5, 0.5]}, 'twice'),
    ({'lo': {'yes': 0.5}, 'hi': [0.5, 0.5], 'mid': [0.5, 0.5]}, "unknown parent state"),
    ({('lo', 'x'): {'yes': 0.5}, 'hi': [0.5, 0.5]}, 'one state per parent'),
    ([0.5, 0.5], 'dict from parent states'),
])
def test_invalid_child_cpt(cpt, match):
    with pytest.raises(ValueError, match=match):
        _cpt_model(cpt, parents=True)


def test_values_and_cpt_together():
    with pytest.raises(ValueError, match='exactly one'):
        BayesModel.given([{'variable': 'A', 'values': [[0.5], [0.5]], 'cpt': [0.5, 0.5]}])
    with pytest.raises(ValueError, match='exactly one'):
        BayesModel.given([{'variable': 'A'}])


def test_cpt_without_states_uses_indices():
    m = BayesModel.given([{'variable': 'A', 'values': [[0.5], [0.5]]},
                          {'variable': 'B', 'evidences': ['A'], 'cpt': {0: [0.9, 0.1], 1: {1: 0.7}}}])
    assert m.P('B=1 | A=1') == pytest.approx(0.7)


def test_left_out_state_rounding():
    m = _cpt_model({'yes': 0.1 + 0.2, 'no': 0.7})  # one of each: sum is 1.0000000000000002
    assert m.P('A=yes') == pytest.approx(0.3)
    m = BayesModel.given([{'variable': 'A', 'states': ['a', 'b', 'c'], 'cpt': {'a': 0.1 + 0.2, 'b': 0.7}}])
    assert m.P('A=c') == 0.0


# §6 probability strings

def test_p_point_value(water):
    assert water.P('Rain=yes | GrassWet=wet') == pytest.approx(
        water.when('Rain', {'GrassWet': 'wet'}).then().cpd.get_value(Rain='yes'))
    assert isinstance(water.P('Rain=yes'), float)


def test_p_distribution(water):
    f = water.P('Sprinkler | GrassWet=wet, Rain=no')
    assert isinstance(f, Factor)
    np.testing.assert_allclose(f.values, water.when('Sprinkler', {'GrassWet': 'wet', 'Rain': 'no'}).then().cpd.values)


def test_p_joint_point_value(water):
    joint = water.when(['Rain', 'Sprinkler'], {'GrassWet': 'wet'}).then().cpd
    assert water.P('Rain=yes, Sprinkler=off | GrassWet=wet') == pytest.approx(
        joint.get_value(Rain='yes', Sprinkler='off'))


def test_p_do(water):
    assert water.P('GrassWet=wet | do(Sprinkler=on)') == pytest.approx(0.8 * 0.9 + 0.2 * 0.99)
    assert water.P('GrassWet=wet | do(Sprinkler=on, Rain=no)') == pytest.approx(0.9)
    assert water.P('Rain=yes | do(Sprinkler=on), GrassWet=wet') == pytest.approx(
        water.when('Rain', {'GrassWet': 'wet'}).do({'Sprinkler': 'on'}).then().cpd.get_value(Rain='yes'))


def test_p_wrapper_and_spaces(water):
    assert water.P('P( Rain = yes |GrassWet= wet )') == pytest.approx(water.P('Rain=yes | GrassWet=wet'))


def test_p_index_states():
    m = BayesModel.given(WATER_BY_INDEX)
    assert m.P('GrassWet=1 | Rain=1') == pytest.approx(0.936)


def test_p_state_containing_equals_sign():
    m = BayesModel.given([{'variable': 'Age', 'states': ['<7.5', '>=7.5'], 'cpt': [0.4, 0.6]}])
    assert m.P('Age=>=7.5') == pytest.approx(0.6)


@pytest.mark.parametrize('text, match', [
    ('Rain=yes, Sprinkler | GrassWet=wet', 'either'),
    ('Rain | GrassWet', 'needs a state'),
    ('Rain=maybe', 'not a state'),
    ('Snow=yes', "unknown variable 'Snow'"),
    ('', 'empty'),
    ('Rain | ', 'empty'),
    ('Rain | do(Sprinkler)', 'needs a state'),
    ('Rain | GrassWet=wet | Sprinkler=on', 'one'),
    ('Rain=yes | Rain=no', 'also evidence'),
    ('Rain | do(Sprinkler=on', 'parenthes'),
])
def test_p_errors(water, text, match):
    with pytest.raises(ValueError, match=match):
        water.P(text)


@pytest.mark.parametrize('seed', range(60))
def test_p_matches_brute_force(seed):
    rng = np.random.default_rng(32000 + seed)
    specs, names, cards = random_specs(rng, n_min=3)
    model = BayesModel.given(specs)
    q, ev, rest = random_query(rng, names, cards)
    do = {v: int(rng.integers(cards[v])) for v in rest[:1]}
    expected = brute_query(specs, q, ev, do)
    assign = {v: int(rng.integers(cards[v])) for v in q}
    conds = ([f"do({', '.join(f'{k}={v}' for k, v in do.items())})"] if do else []) + [f'{k}={v}' for k, v in ev.items()]
    text = ', '.join(f'{v}={assign[v]}' for v in q) + (' | ' + ', '.join(conds) if conds else '')
    if expected is None:
        with pytest.raises(ValueError, match='impossible'):
            model.P(text)
        return
    assert model.P(text) == pytest.approx(expected[tuple(assign[v] for v in q)], abs=1e-12)


# §3a map

def test_map_joint_differs_from_marginals():
    # P(A, B): (0,0)=0.35 (0,1)=0.05 (1,0)=0.3 (1,1)=0.3. Marginally A=1 (0.6) and
    # B=0 (0.65) are most likely; jointly (0, 0) is.
    m = BayesModel.given([
        {'variable': 'A', 'values': [[0.4], [0.6]]},
        {'variable': 'B', 'values': [[0.875, 0.5], [0.125, 0.5]], 'evidences': ['A']},
    ])
    assert m.when(['A', 'B']).then().map() == {'A': 0, 'B': 0}
    assert m.when('A').then().map() == {'A': 1}
    assert m.when('B').then().map() == {'B': 0}


def test_map_ties_go_to_first():
    m = BayesModel.given([{'variable': 'A', 'states': ['x', 'y'], 'cpt': [0.5, 0.5]}])
    assert m.when('A').then().map() == {'A': 'x'}


def test_map_named_and_do(water):
    assert water.when('Rain', {'GrassWet': 'wet'}).then().map() == {'Rain': 'yes'}
    assert water.when('GrassWet').do({'Sprinkler': 'on'}).then().map() == {'GrassWet': 'wet'}


@pytest.mark.parametrize('seed', range(80))
def test_map_matches_brute_force_and_pgmpy(seed):
    rng = np.random.default_rng(33000 + seed)
    specs, names, cards = random_specs(rng)
    model = BayesModel.given(specs)
    from test_pgmpy_parity import to_pgmpy
    engine = to_pgmpy(specs)
    for _ in range(3):
        q, ev, _ = random_query(rng, names, cards)
        expected = brute_query(specs, q, ev)
        flat = np.sort(expected.ravel())
        if len(flat) > 1 and flat[-1] - flat[-2] < 1e-9:
            continue  # tie: pgmpy's order may differ
        best = dict(zip(q, np.unravel_index(np.argmax(expected), expected.shape)))
        ours = model.when(q, ev).then().map()
        assert ours == best
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert ours == engine.map_query(q, evidence=ev or None, show_progress=False)
