"""SEMANTICS.md §14: decisions and the value of information."""
import itertools

import numpy as np
import pytest
from conftest import brute_joint, brute_query, random_specs

from bayesq import BayesNet


def descendants(specs, d):
    out, stack = set(), [d]
    while stack:
        v = stack.pop()
        for c, s in specs.items():
            if v in s['parents'] and c not in out:
                out.add(c)
                stack.append(c)
    return out


def brute_eu(specs, cards, d, utility, evidence):
    """EU(a) for every action by brute force: enumerate the joint under
    do(D=a), keep the assignments matching the evidence, and average their
    total utility."""
    eus = []
    for a in range(cards[d]):
        joint, names = brute_joint(specs, {d: a})
        numerator = total_p = 0.0
        for x in itertools.product(*[range(cards[n]) for n in names]):
            p = joint[x]
            assignment = dict(zip(names, x))
            if p == 0 or any(assignment[v] != s for v, s in evidence.items()):
                continue
            u = 0.0
            for key, table in utility.items():
                keys = (key,) if isinstance(key, str) else key
                states = tuple(assignment[k] for k in keys)
                u += table.get(states[0] if isinstance(key, str) else states, 0.0)
            numerator += p * u
            total_p += p
        assert total_p > 0
        eus.append(numerator / total_p)
    return eus


def random_utility(rng, names, cards):
    utility = {}
    for _ in range(int(rng.integers(1, 3))):
        if rng.random() < 0.5:
            v = str(rng.choice(names))
            utility[v] = {s: float(rng.normal(0, 10)) for s in range(cards[v]) if rng.random() < 0.8}
        else:
            a, b = (str(x) for x in rng.choice(names, size=2, replace=False))
            utility[(a, b)] = {(x, y): float(rng.normal(0, 10))
                               for x in range(cards[a]) for y in range(cards[b]) if rng.random() < 0.8}
    return utility


def random_case(seed):
    rng = np.random.default_rng(90000 + seed)
    specs, names, cards = random_specs(rng, n_min=3, n_max=6, zero_prob=0.0)
    d = str(rng.choice(names))
    allowed = [v for v in names if v != d and v not in descendants(specs, d)]
    evidence = {v: int(rng.integers(cards[v])) for v in allowed if rng.random() < 0.3}
    return rng, specs, names, cards, d, evidence


@pytest.mark.parametrize('seed', range(80))
def test_expected_utility_matches_brute_force(seed):
    rng, specs, names, cards, d, evidence = random_case(seed)
    utility = random_utility(rng, names, cards)
    decision = BayesNet(specs).decide(d, utility, evidence)
    eus = brute_eu(specs, cards, d, utility, evidence)
    assert list(decision.expected) == list(range(cards[d]))
    assert list(decision.expected.values()) == pytest.approx(eus)
    best = max(range(cards[d]), key=lambda a: (round(eus[a], 12), -a))
    assert decision.best == best


@pytest.mark.parametrize('seed', range(60))
def test_value_of_information_matches_brute_force(seed):
    rng, specs, names, cards, d, evidence = random_case(seed)
    utility = random_utility(rng, names, cards)
    result = BayesNet(specs).value_of_information(d, utility, evidence)
    expected = []
    base = max(brute_eu(specs, cards, d, utility, evidence))
    for v in specs:  # definition order: the spec dict's order
        if v == d or v in descendants(specs, d) or v in evidence:
            continue
        pv = brute_query(specs, [v], evidence, {})
        value = sum(pv[x] * max(brute_eu(specs, cards, d, utility, {**evidence, v: x}))
                    for x in range(cards[v]) if pv[x] > 0) - base
        expected.append((v, value))
    expected.sort(key=lambda e: -round(e[1], 12))
    assert [v for v, _ in result] == [v for v, _ in expected]
    assert [x for _, x in result] == pytest.approx([x for _, x in expected], abs=1e-9)
    assert all(x >= -1e-9 for _, x in result)


# A hand-worked treatment decision.

def clinic():
    return BayesNet({
        'Disease': {'states': ['no', 'yes'], 'cpt': {'yes': 0.3}},
        'Test': {'states': ['negative', 'positive'], 'parents': 'Disease',
                 'cpt': {'no': {'positive': 0.1}, 'yes': {'positive': 0.8}}},
        'Treat': {'states': ['no', 'yes'], 'parents': 'Test',
                  'cpt': {'negative': {'yes': 0.1}, 'positive': {'yes': 0.9}}},
        'Healthy': {'states': ['no', 'yes'], 'parents': ['Disease', 'Treat'],
                    'cpt': {('no', 'no'): {'yes': 1.0}, ('no', 'yes'): {'yes': 0.95},
                            ('yes', 'no'): {'yes': 0.2}, ('yes', 'yes'): {'yes': 0.9}}},
    })


UTILITY = {'Healthy': {'yes': 100}, 'Treat': {'yes': -5}}


def test_hand_worked_decision():
    net = clinic()
    # No test: P(D)=0.3. EU(no) = 100 (0.7*1 + 0.3*0.2) = 76.
    # EU(yes) = 100 (0.7*0.95 + 0.3*0.9) - 5 = 93.5 - 5 = 88.5.
    decision = net.decide('Treat', UTILITY)
    assert decision.expected == pytest.approx({'no': 76.0, 'yes': 88.5})
    assert decision.best == 'yes'
    # Negative test: P(D=yes | neg) = 0.3*0.2 / (0.3*0.2 + 0.7*0.9) = 0.06/0.69.
    p = 0.06 / 0.69
    decision = net.decide('Treat', UTILITY, {'Test': 'negative'})
    assert decision.expected['no'] == pytest.approx(100 * ((1 - p) + p * 0.2))
    assert decision.expected['yes'] == pytest.approx(100 * ((1 - p) * 0.95 + p * 0.9) - 5)
    assert decision.best == 'no'
    assert 'yes' in str(decision) and 'no' in str(decision)


def test_hand_worked_value_of_information():
    net = clinic()
    # Knowing the disease: treat only if ill. 0.7*100 + 0.3*(90 - 5) = 95.5; without: 88.5.
    voi = dict(net.value_of_information('Treat', UTILITY))
    assert voi['Disease'] == pytest.approx(95.5 - 88.5)
    # The test: P(pos)=0.3*0.8+0.7*0.1=0.31. Each outcome's best EU, weighted.
    def best(evidence):
        return max(net.decide('Treat', UTILITY, evidence).expected.values())
    expected = 0.31 * best({'Test': 'positive'}) + 0.69 * best({'Test': 'negative'}) - 88.5
    assert voi['Test'] == pytest.approx(expected)
    assert set(voi) == {'Disease', 'Test'}  # Healthy is a descendant of Treat
    assert dict(net.value_of_information('Treat', UTILITY, candidates=['Test'])) == {'Test': pytest.approx(expected)}


def test_perfect_copy_is_worth_knowing_its_cause():
    net = BayesNet({
        'Disease': {'states': ['no', 'yes'], 'cpt': {'yes': 0.3}},
        'Scan': {'states': ['no', 'yes'], 'parents': 'Disease', 'cpt': {'no': {'yes': 0.0}, 'yes': {'yes': 1.0}}},
        'Treat': {'states': ['no', 'yes'], 'cpt': [0.5, 0.5]},
        'Healthy': {'states': ['no', 'yes'], 'parents': ['Disease', 'Treat'],
                    'cpt': {('no', 'no'): {'yes': 1.0}, ('no', 'yes'): {'yes': 0.95},
                            ('yes', 'no'): {'yes': 0.2}, ('yes', 'yes'): {'yes': 0.9}}},
    })
    voi = dict(net.value_of_information('Treat', UTILITY))
    assert voi['Scan'] == pytest.approx(95.5 - 88.5) and voi['Disease'] == pytest.approx(95.5 - 88.5)


def test_unconnected_variable_is_worth_nothing():
    net = BayesNet({'Coin': {'cpt': [0.5, 0.5]}, 'D': {'cpt': [0.5, 0.5]},
                    'Out': {'parents': 'D', 'values': [[0.9, 0.2], [0.1, 0.8]]}})
    assert dict(net.value_of_information('D', {'Out': {1: 10}})) == {'Coin': pytest.approx(0, abs=1e-12)}


def test_ties_go_to_the_first_action():
    net = BayesNet({'D': {'states': ['a', 'b', 'c'], 'cpt': [0.2, 0.3, 0.5]}})
    decision = net.decide('D', {'D': {'b': 1.0, 'c': 1.0}})
    assert decision.best == 'b'
    assert net.decide('D', {}).best == 'a'
    assert str(net.decide('D', {'D': {'c': 2}})).splitlines()[1].strip().startswith('c')


def test_tuple_keys_and_int_states():
    net = BayesNet({'A': {'states': [1, 2], 'cpt': [0.4, 0.6]}, 'D': {'states': [0, 1], 'cpt': [0.5, 0.5]},
                    'B': {'states': ['x', 'y'], 'parents': ['A', 'D'],
                          'values': [[0.9, 0.5, 0.3, 0.1], [0.1, 0.5, 0.7, 0.9]]}})
    utility = {('A', 'B'): {(1, 'y'): 10, (2, 'y'): 4}}
    eu1 = 0.4 * 0.5 * 10 + 0.6 * 0.9 * 4
    assert net.decide('D', utility).expected[1] == pytest.approx(eu1)


@pytest.mark.parametrize('call, match', [
    (lambda n: n.decide('Nope', UTILITY), 'unknown variable'),
    (lambda n: n.decide('Treat', {'Healthy': {'maybe': 1}}), 'not a state'),
    (lambda n: n.decide('Treat', {'Nope': {'yes': 1}}), 'unknown variable'),
    (lambda n: n.decide('Treat', {('Healthy', 'Healthy'): {}}), 'twice'),
    (lambda n: n.decide('Treat', {('Healthy', 'Disease'): {'yes': 1}}), 'tuple'),
    (lambda n: n.decide('Treat', UTILITY, {'Healthy': 'yes'}), 'descendant'),
    (lambda n: n.decide('Treat', UTILITY, {'Treat': 'yes'}), 'decision'),
    (lambda n: n.decide('Treat', {'Healthy': {'yes': 'a lot'}}), 'number'),
    (lambda n: n.value_of_information('Treat', UTILITY, candidates=['Healthy']), 'descendant'),
    (lambda n: n.value_of_information('Treat', UTILITY, {'Test': 'positive'}, candidates=['Test']), 'evidence'),
])
def test_errors(call, match):
    with pytest.raises(ValueError, match=match):
        call(clinic())


def test_impossible_evidence():
    net = BayesNet({'R': {'values': [[1.0], [0.0]]}, 'D': {'cpt': [0.5, 0.5]},
                    'O': {'parents': ['R', 'D'], 'values': [[0.5] * 4, [0.5] * 4]}})
    with pytest.raises(ValueError, match='impossible'):
        net.decide('D', {'O': {1: 1}}, {'R': 1})
