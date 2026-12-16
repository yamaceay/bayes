"""SEMANTICS.md §11: sensitivity of a query to each CPT entry."""
import copy
import itertools

import numpy as np
import pytest
from conftest import brute_query, random_query, random_specs

from bayesq import BayesNet


def covaried(specs, var, state, col, theta):
    """A copy of `specs` with P(var=state | column col) set to theta and the
    rest of that column co-varied as SEMANTICS.md §11 says."""
    new = copy.deepcopy(specs)
    table = np.asarray(new[var]['values'], dtype=float)
    column = table[:, col]
    old = column[state]
    others = [j for j in range(len(column)) if j != state]
    if old < 1:
        column[others] = column[others] * (1 - theta) / (1 - old)
    else:
        column[others] = (1 - theta) / len(others)
    column[state] = theta
    table[:, col] = column
    new[var]['values'] = table.tolist()
    return new


def parameters(specs, cards):
    """Every (name, var, state, column) in definition order: variables, columns, states."""
    out = []
    for v, s in specs.items():
        parent_states = itertools.product(*[range(cards[p]) for p in s['parents']])
        for col, combo in enumerate(parent_states):
            cond = ', '.join(f'{p}={x}' for p, x in zip(s['parents'], combo))
            for x in range(cards[v]):
                out.append((f'P({v}={x}' + (f' | {cond})' if cond else ')'), v, x, col))
    return out


def ancestors(specs, roots, do):
    seen, stack = set(), list(roots)
    while stack:
        v = stack.pop()
        if v in seen:
            continue
        seen.add(v)
        if v not in do:
            stack.extend(specs[v]['parents'])
    return seen - set(do)


def query_text(target, state, ev, do):
    conds = ([f"do({', '.join(f'{k}={v}' for k, v in do.items())})"] if do else []) + [f'{k}={v}' for k, v in ev.items()]
    return f'{target}={state}' + (' | ' + ', '.join(conds) if conds else '')


@pytest.mark.parametrize('seed', range(80))
def test_matches_finite_differences(seed):
    rng = np.random.default_rng(60000 + seed)
    specs, names, cards = random_specs(rng, n_min=2, n_max=5)
    q, ev, rest = random_query(rng, names, cards, max_query=1, max_evidence=2)
    do = {rest[0]: 0} if rest and rng.random() < 0.3 else {}
    target, state = q[0], int(rng.integers(cards[q[0]]))
    if brute_query(specs, [target], ev, do) is None:
        return
    result = dict(BayesNet(specs).sensitivity(query_text(target, state, ev, do)))
    relevant = ancestors(specs, [target, *ev], do)
    expected_names = [name for name, v, _, _ in parameters(specs, cards) if v in relevant]
    assert sorted(result) == sorted(expected_names)
    h = 1e-6
    for name, v, x, col in parameters(specs, cards):
        if v not in relevant:
            continue
        theta = np.asarray(specs[v]['values'])[x, col]
        lo, hi = max(theta - h, 0.0), min(theta + h, 1.0)

        def f(t):
            p = brute_query(covaried(specs, v, x, col, t), [target], ev, do)
            return None if p is None else p[state]

        f_lo, f_hi = f(lo), f(hi)
        if f_lo is None or f_hi is None:
            continue  # the evidence becomes impossible right next to theta
        slope = (f_hi - f_lo) / (hi - lo)
        assert result[name] == pytest.approx(slope, rel=1e-4, abs=1e-6), name


def test_hand_derived_function():
    # P(Rain=yes | Wet=wet) as a function of theta = P(Wet=wet | Rain=no):
    # f(theta) = 0.2 * 0.9 / (0.2 * 0.9 + 0.8 * theta), so
    # f'(theta) = -0.8 * 0.18 / (0.18 + 0.8 * theta) ** 2.
    net = BayesNet({
        'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
        'Wet': {'states': ['dry', 'wet'], 'parents': 'Rain', 'cpt': {'no': {'wet': 0.1}, 'yes': {'wet': 0.9}}},
    })
    result = dict(net.sensitivity('Rain=yes | Wet=wet'))
    assert result['P(Wet=wet | Rain=no)'] == pytest.approx(-0.8 * 0.18 / (0.18 + 0.8 * 0.1) ** 2)
    assert result['P(Wet=dry | Rain=no)'] == pytest.approx(0.8 * 0.18 / (0.18 + 0.8 * 0.1) ** 2)
    # P(Rain=yes) = r: f(r) = 0.9 r / (0.9 r + 0.1 (1 - r)), f'(r) = 0.09 / (0.8 r + 0.1) ** 2.
    assert result['P(Rain=yes)'] == pytest.approx(0.09 / (0.8 * 0.2 + 0.1) ** 2)


def test_root_marginal_with_three_states():
    # P(T=a) as a function of P(T=a) is the identity; of P(T=b), with
    # proportional co-variation, P(T=a) = 0.5 (1 - theta) / (1 - 0.3).
    net = BayesNet({'T': {'states': ['a', 'b', 'c'], 'cpt': [0.5, 0.3, 0.2]}})
    result = dict(net.sensitivity('T=a'))
    assert result['P(T=a)'] == pytest.approx(1.0)
    assert result['P(T=b)'] == pytest.approx(-0.5 / 0.7)
    assert result['P(T=c)'] == pytest.approx(-0.5 / 0.8)
    assert [name for name, _ in net.sensitivity('T=a')] == ['P(T=a)', 'P(T=b)', 'P(T=c)']


def test_uniform_covariation_when_entry_is_one():
    # theta = P(T=a) = 1. Moving it down shares 1 - theta equally between b
    # and c, so P(T=b) = (1 - theta) / 2 and its slope is -1/2.
    net = BayesNet({'T': {'states': ['a', 'b', 'c'], 'cpt': [1.0, 0.0, 0.0]}})
    assert dict(net.sensitivity('T=b'))['P(T=a)'] == pytest.approx(-0.5)


def test_irrelevant_and_intervened_parameters_are_left_out():
    net = BayesNet({
        'A': {'values': [[0.6], [0.4]]},
        'B': {'parents': 'A', 'values': [[0.7, 0.2], [0.3, 0.8]]},
        'C': {'parents': 'B', 'values': [[0.9, 0.5], [0.1, 0.5]]},
        'D': {'values': [[0.5], [0.5]]},
    })
    names = [n for n, _ in net.sensitivity('B=1')]
    assert all(n.startswith(('P(A=', 'P(B=')) for n in names) and len(names) == 6
    names = [n for n, _ in net.sensitivity('C=1 | do(B=1)')]
    assert all(n.startswith('P(C=') for n in names) and len(names) == 4


def test_sorted_by_size():
    rng = np.random.default_rng(5)
    specs, names, cards = random_specs(rng, n_min=5, n_max=5)
    values = [abs(v) for _, v in BayesNet(specs).sensitivity(f'{names[-1]}=0')]
    rounded = [round(v, 12) for v in values]
    assert rounded == sorted(rounded, reverse=True)


@pytest.mark.parametrize('text, match', [
    ('Rain | Wet=wet', 'state'),
    ('Rain=maybe', 'not a state'),
    ('Rain=yes | Rain=no', 'also evidence'),
])
def test_argument_errors(text, match):
    net = BayesNet({'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
                    'Wet': {'states': ['dry', 'wet'], 'parents': 'Rain', 'cpt': {'no': {'wet': 0.1}, 'yes': {'wet': 0.9}}}})
    with pytest.raises(ValueError, match=match):
        net.sensitivity(text)


def test_impossible_evidence():
    net = BayesNet({'R': {'values': [[1.0], [0.0]]}, 'W': {'parents': 'R', 'values': [[0.9, 0.1], [0.1, 0.9]]}})
    with pytest.raises(ValueError, match='impossible'):
        net.sensitivity('W=1 | R=1')
