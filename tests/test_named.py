"""SEMANTICS.md §1 (states, cpt), §3a-3b (predict, batches) and §6 (P strings)."""
import itertools
import warnings

import numpy as np
import pytest
from conftest import brute_query, oracle, random_query, random_specs, to_pgmpy

from bayesq import BayesNet, Distribution

WATER = {
    'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
    'Sprinkler': {'states': ['off', 'on'], 'parents': 'Rain',
                  'cpt': {'no': {'on': 0.01}, 'yes': {'on': 0.4}}},
    'GrassWet': {'states': ['dry', 'wet'], 'parents': ['Rain', 'Sprinkler'],
                 'cpt': {('no', 'off'): {'wet': 0.1}, ('no', 'on'): {'wet': 0.9},
                         ('yes', 'off'): {'wet': 0.9}, ('yes', 'on'): {'wet': 0.99}}},
}

# The same network by index.
WATER_BY_INDEX = {
    'Rain': {'values': [[0.8], [0.2]]},
    'Sprinkler': {'parents': ['Rain'], 'values': [[0.99, 0.6], [0.01, 0.4]]},
    'GrassWet': {'parents': ['Rain', 'Sprinkler'], 'values': [[0.9, 0.1, 0.1, 0.01], [0.1, 0.9, 0.9, 0.99]]},
}


@pytest.fixture
def water():
    return BayesNet(WATER)


def name_states(rng, specs):
    """Give every variable random distinct string states."""
    return {v: {**s, 'states': [f"s{int(i)}" for i in rng.permutation(10)[:len(s['values'])]]}
            for v, s in specs.items()}


# §1 states

def test_named_states_give_same_numbers_as_indices(water):
    np.testing.assert_allclose(water.predict_proba('GrassWet', {'Rain': 'yes'}).values,
                               BayesNet(WATER_BY_INDEX).predict_proba('GrassWet', {'Rain': 1}).values)


def test_named_results_use_names(water):
    d = water.predict_proba('GrassWet', {'Rain': 'yes'})
    assert d.state_names == {'GrassWet': ['dry', 'wet']}
    assert d['wet'] == d.get_value(GrassWet='wet') == pytest.approx(0.936)
    assert 'P(GrassWet | Rain=yes)' in repr(d)
    assert 'GrassWet(wet)' in str(d)


def test_named_do(water):
    d = water.predict_proba('GrassWet', do={'Sprinkler': 'on'})
    assert d['wet'] == pytest.approx(0.8 * 0.9 + 0.2 * 0.99)
    assert 'P(GrassWet | do(Sprinkler=on))' in repr(d)


def test_index_is_not_a_named_state(water):
    with pytest.raises(ValueError, match=r"Rain=1 is not a state of Rain; its states are \['no', 'yes'\]"):
        water.predict_proba('GrassWet', {'Rain': 1})
    with pytest.raises(ValueError, match='not a state'):
        water.predict_proba('GrassWet', do={'Sprinkler': 0})


def test_float_and_bool_are_not_int_states():
    net = BayesNet(WATER_BY_INDEX)
    for bad in (1.0, True):
        with pytest.raises(ValueError, match='not a state'):
            net.predict_proba('GrassWet', {'Rain': bad})


def test_numpy_int_is_an_int_state():
    assert BayesNet(WATER_BY_INDEX).predict_proba('GrassWet', {'Rain': np.int64(1)})[1] == pytest.approx(0.936)


def test_int_states_can_be_any_ints():
    net = BayesNet({'Dice': {'states': [1, 2, 3], 'values': [[0.5], [0.3], [0.2]]}})
    assert net.predict_proba('Dice')[3] == pytest.approx(0.2)
    assert net.P('Dice=3') == pytest.approx(0.2)


@pytest.mark.parametrize('states, match', [
    (['a', 'a'], 'twice'),
    ([1, '1'], 'twice'),
    (['a'], 'states'),
    ([True, False], 'str or an int'),
    ([1.5, 2.5], 'str or an int'),
])
def test_invalid_states(states, match):
    with pytest.raises(ValueError, match=match):
        BayesNet({'A': {'states': states, 'values': [[0.5], [0.5]]}})


@pytest.mark.parametrize('seed', range(80))
def test_random_named_networks_match_pgmpy(seed):
    o = oracle()
    DiscreteBayesianNetwork, TabularCPD, VariableElimination = o.DiscreteBayesianNetwork, o.TabularCPD, o.VariableElimination
    rng = np.random.default_rng(30000 + seed)
    specs, names, cards = random_specs(rng)
    named = name_states(rng, specs)
    states = {v: s['states'] for v, s in named.items()}
    net = BayesNet(named)
    theirs = DiscreteBayesianNetwork([(p, v) for v, s in named.items() for p in s['parents']])
    theirs.add_nodes_from(states)
    for v, s in named.items():
        parents = s['parents']
        theirs.add_cpds(TabularCPD(v, cards[v], s['values'],
                                   evidence=parents or None, evidence_card=[cards[p] for p in parents] or None,
                                   state_names={u: states[u] for u in [v, *parents]}))
    engine = VariableElimination(theirs)
    for _ in range(4):
        q, ev, _ = random_query(rng, names, cards)
        named_ev = {v: states[v][i] for v, i in ev.items()}
        a = net.predict_proba(q, named_ev)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            b = engine.query(q, evidence=named_ev or None, show_progress=False)
        assert a.state_names == b.state_names
        np.testing.assert_allclose(a.values, b.values, atol=1e-10)
        assert str(a) == str(b)


# §1 cpt

def test_cpt_equals_values(water):
    by_index = BayesNet(WATER_BY_INDEX)
    for q, ev, ev_i in [('Rain', {'GrassWet': 'wet'}, {'GrassWet': 1}),
                        ('Sprinkler', {'GrassWet': 'wet', 'Rain': 'no'}, {'GrassWet': 1, 'Rain': 0})]:
        np.testing.assert_allclose(water.predict_proba(q, ev).values, by_index.predict_proba(q, ev_i).values,
                                   atol=1e-12)


@pytest.mark.parametrize('seed', range(60))
def test_cpt_round_trip(seed):
    """Writing a random `values` table as `cpt` gives the same network."""
    rng = np.random.default_rng(31000 + seed)
    specs, names, cards = random_specs(rng)
    named = name_states(rng, specs)
    states = {v: s['states'] for v, s in named.items()}
    as_cpt = {}
    for v, s in named.items():
        parents = s['parents']
        table = np.asarray(s['values'])
        rest = {'parents': parents, 'states': s['states']}
        if not parents:
            as_cpt[v] = {**rest, 'cpt': dict(zip(s['states'], table[:, 0]))}
            continue
        cpt = {}
        for col, combo in enumerate(itertools.product(*[states[p] for p in parents])):
            dist = dict(zip(s['states'], table[:, col]))
            if rng.random() < 0.5:
                del dist[s['states'][int(rng.integers(len(s['states'])))]]  # leave one out
            key = combo[0] if len(parents) == 1 and rng.random() < 0.5 else combo
            cpt[key] = dist if rng.random() < 0.7 else list(table[:, col])
        as_cpt[v] = {**rest, 'cpt': cpt}
    a, b = BayesNet(named), BayesNet(as_cpt)
    for _ in range(3):
        q, ev, _ = random_query(rng, names, cards)
        named_ev = {v: states[v][i] for v, i in ev.items()}
        np.testing.assert_allclose(a.predict_proba(q, named_ev).values, b.predict_proba(q, named_ev).values,
                                   atol=1e-12)


def _cpt_net(cpt, parents=False):
    spec = {'A': {'states': ['no', 'yes'], 'cpt': cpt, 'parents': ['B'] if parents else []}}
    if parents:
        spec['B'] = {'states': ['lo', 'hi'], 'cpt': [0.5, 0.5]}
    return BayesNet(spec)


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
        _cpt_net(cpt)


@pytest.mark.parametrize('cpt, match', [
    ({'lo': {'yes': 0.5}}, r"missing .*\('hi',\)"),
    ({'lo': {'yes': 0.5}, ('lo',): {'yes': 0.5}, 'hi': [0.5, 0.5]}, 'twice'),
    ({'lo': {'yes': 0.5}, 'hi': [0.5, 0.5], 'mid': [0.5, 0.5]}, "unknown parent state"),
    ({('lo', 'x'): {'yes': 0.5}, 'hi': [0.5, 0.5]}, 'one state per parent'),
    ([0.5, 0.5], 'dict from parent states'),
])
def test_invalid_child_cpt(cpt, match):
    with pytest.raises(ValueError, match=match):
        _cpt_net(cpt, parents=True)


def test_values_and_cpt_together():
    with pytest.raises(ValueError, match='not both'):
        BayesNet({'A': {'values': [[0.5], [0.5]], 'cpt': [0.5, 0.5]}})


def test_cpt_without_states_uses_indices():
    net = BayesNet({'A': {'values': [[0.5], [0.5]]}, 'B': {'parents': 'A', 'cpt': {0: [0.9, 0.1], 1: {1: 0.7}}}})
    assert net.P('B=1 | A=1') == pytest.approx(0.7)


def test_left_out_state_rounding():
    assert _cpt_net({'yes': 0.1 + 0.2, 'no': 0.7}).P('A=yes') == pytest.approx(0.3)
    net = BayesNet({'A': {'states': ['a', 'b', 'c'], 'cpt': {'a': 0.1 + 0.2, 'b': 0.7}}})
    assert net.P('A=c') == 0.0


def test_structure_shorthand():
    net = BayesNet({'A': [], 'B': 'A', 'C': ['A', 'B']})
    assert net.parents == {'A': [], 'B': ['A'], 'C': ['A', 'B']}


# §6 probability strings

def test_p_point_value(water):
    assert water.P('Rain=yes | GrassWet=wet') == pytest.approx(water.predict_proba('Rain', {'GrassWet': 'wet'})['yes'])
    assert isinstance(water.P('Rain=yes'), float)


def test_p_distribution(water):
    d = water.P('Sprinkler | GrassWet=wet, Rain=no')
    assert isinstance(d, Distribution)
    np.testing.assert_allclose(d.values, water.predict_proba('Sprinkler', {'GrassWet': 'wet', 'Rain': 'no'}).values)


def test_p_joint_point_value(water):
    joint = water.predict_proba(['Rain', 'Sprinkler'], {'GrassWet': 'wet'})
    assert water.P('Rain=yes, Sprinkler=off | GrassWet=wet') == pytest.approx(joint['yes', 'off'])


def test_p_do(water):
    assert water.P('GrassWet=wet | do(Sprinkler=on)') == pytest.approx(0.8 * 0.9 + 0.2 * 0.99)
    assert water.P('GrassWet=wet | do(Sprinkler=on, Rain=no)') == pytest.approx(0.9)
    assert water.P('Rain=yes | do(Sprinkler=on), GrassWet=wet') == pytest.approx(
        water.predict_proba('Rain', {'GrassWet': 'wet'}, do={'Sprinkler': 'on'})['yes'])


def test_p_wrapper_and_spaces(water):
    assert water.P('P( Rain = yes |GrassWet= wet )') == pytest.approx(water.P('Rain=yes | GrassWet=wet'))


def test_p_index_states():
    assert BayesNet(WATER_BY_INDEX).P('GrassWet=1 | Rain=1') == pytest.approx(0.936)


def test_p_state_containing_equals_sign():
    net = BayesNet({'Age': {'states': ['<7.5', '>=7.5'], 'cpt': [0.4, 0.6]}})
    assert net.P('Age=>=7.5') == pytest.approx(0.6)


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
    net = BayesNet(specs)
    q, ev, rest = random_query(rng, names, cards)
    do = {v: int(rng.integers(cards[v])) for v in rest[:1]}
    expected = brute_query(specs, q, ev, do)
    assign = {v: int(rng.integers(cards[v])) for v in q}
    conds = ([f"do({', '.join(f'{k}={v}' for k, v in do.items())})"] if do else []) + [f'{k}={v}' for k, v in ev.items()]
    text = ', '.join(f'{v}={assign[v]}' for v in q) + (' | ' + ', '.join(conds) if conds else '')
    if expected is None:
        with pytest.raises(ValueError, match='impossible'):
            net.P(text)
        return
    assert net.P(text) == pytest.approx(expected[tuple(assign[v] for v in q)], abs=1e-12)


# §3a predict

def test_predict_joint_differs_from_marginals():
    # P(A, B): (0,0)=0.35 (0,1)=0.05 (1,0)=0.3 (1,1)=0.3. Alone, A=1 (0.6) and
    # B=0 (0.65) are most likely; jointly (0, 0) is.
    net = BayesNet({'A': {'values': [[0.4], [0.6]]}, 'B': {'parents': 'A', 'values': [[0.875, 0.5], [0.125, 0.5]]}})
    assert net.predict(['A', 'B']) == {'A': 0, 'B': 0}
    assert net.predict('A') == 1
    assert net.predict('B') == 0


def test_predict_ties_go_to_first():
    assert BayesNet({'A': {'states': ['x', 'y'], 'cpt': [0.5, 0.5]}}).predict('A') == 'x'


def test_predict_named_and_do(water):
    assert water.predict('Rain', {'GrassWet': 'wet'}) == 'yes'
    assert water.predict('GrassWet', do={'Sprinkler': 'on'}) == 'wet'


def unique_best(specs, q, ev):
    """The argmax assignment of P(q | ev) by brute force, or None on a tie."""
    expected = brute_query(specs, q, ev)
    flat = np.sort(expected.ravel())
    if len(flat) > 1 and flat[-1] - flat[-2] < 1e-9:
        return None
    return dict(zip(q, (int(i) for i in np.unravel_index(np.argmax(expected), expected.shape))))


@pytest.mark.parametrize('seed', range(80))
def test_predict_matches_brute_force(seed):
    rng = np.random.default_rng(33000 + seed)
    specs, names, cards = random_specs(rng)
    net = BayesNet(specs)
    for _ in range(3):
        q, ev, _ = random_query(rng, names, cards)
        best = unique_best(specs, q, ev)
        if best is None:
            continue
        assert net.predict(q, ev) == best
        if len(q) == 1:
            assert net.predict(q[0], ev) == best[q[0]]


@pytest.mark.parametrize('seed', range(80))
def test_predict_matches_pgmpy(seed):
    rng = np.random.default_rng(33000 + seed)
    specs, names, cards = random_specs(rng)
    net, engine = BayesNet(specs), to_pgmpy(specs)
    for _ in range(3):
        q, ev, _ = random_query(rng, names, cards)
        if unique_best(specs, q, ev) is None:
            continue  # tie: pgmpy's order may differ
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert net.predict(q, ev) == engine.map_query(q, evidence=ev or None, show_progress=False)


# §3b batches

def test_batch_equals_single_calls(water):
    rows = [{'GrassWet': 'wet'}, {'GrassWet': 'dry', 'Sprinkler': 'on'}, {}]
    assert water.predict('Rain', rows) == [water.predict('Rain', r) for r in rows]
    probs = water.predict_proba('Rain', rows)
    assert [d.values.tolist() for d in probs] == [water.predict_proba('Rain', r).values.tolist() for r in rows]


def test_batch_drops_target_and_missing(water):
    rows = [{'Rain': 'no', 'GrassWet': 'wet', 'Sprinkler': None}, {'Rain': 'yes', 'GrassWet': float('nan')}]
    assert water.predict('Rain', rows) == [water.predict('Rain', {'GrassWet': 'wet'}), water.predict('Rain')]


def test_batch_from_dataframe(water):
    df = oracle().pd.DataFrame({'Rain': ['no', 'yes'], 'GrassWet': ['wet', 'dry'], 'Sprinkler': ['off', None]})
    assert water.predict('Rain', df) == [water.predict('Rain', {'GrassWet': 'wet', 'Sprinkler': 'off'}),
                                         water.predict('Rain', {'GrassWet': 'dry'})]
    assert water.predict(['Rain', 'Sprinkler'], df)[1] == water.predict(['Rain', 'Sprinkler'], {'GrassWet': 'dry'})


def test_batch_computes_each_distinct_evidence_once(monkeypatch):
    net = BayesNet({'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
                    'Wet': {'states': ['dry', 'wet'], 'parents': 'Rain', 'cpt': {'no': {'wet': 0.1}, 'yes': {'wet': 0.9}}},
                    'Cloud': {'states': ['no', 'yes'], 'parents': 'Rain', 'cpt': {'no': {'yes': 0.3}, 'yes': {'yes': 0.9}}}})
    rows = [{'Wet': 'wet', 'Cloud': 'yes'}, {'Cloud': 'yes', 'Wet': 'wet'}, {'Wet': 'dry', 'Rain': 'yes'},
            {'Wet': 'dry', 'Cloud': None}, {}] * 50
    calls = []
    original = BayesNet._infer
    monkeypatch.setattr(BayesNet, '_infer', lambda self, *a: calls.append(1) or original(self, *a))
    result = net.predict_proba('Rain', rows)
    assert len(calls) == 3                                    # {Wet, Cloud} either order, {Wet=dry}, {}
    monkeypatch.setattr(BayesNet, '_infer', original)
    for row, d in zip(rows, result):
        single = net.predict_proba('Rain', {k: v for k, v in row.items() if k != 'Rain' and v is not None})
        assert d.to_dict() == single.to_dict()
    assert result[0] is not result[5] and result[0].values is not result[5].values
    result[0].values[0] = 7
    assert result[5]['no'] != 7
    assert net.predict('Rain', rows)[:5] == [net.predict('Rain', r) for r in [rows[0], rows[1], {'Wet': 'dry'}, {'Wet': 'dry'}, {}]]


def test_batch_with_impossible_row_raises():
    from bayesq import ImpossibleEvidence
    net = BayesNet({'A': {'states': ['x', 'y'], 'cpt': [1.0, 0.0]}, 'B': {'states': [0, 1], 'parents': 'A', 'cpt': {'x': {1: 0.5}, 'y': {1: 0.5}}}})
    with pytest.raises(ImpossibleEvidence):
        net.predict_proba('B', [{'A': 'x'}, {'A': 'y'}])
