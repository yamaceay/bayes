"""SEMANTICS.md §17: uncertain probabilities and credible intervals."""
import subprocess
import sys

import numpy as np
import pytest
from conftest import brute_query, random_query, random_specs

from bayesq import BayesNet, ImpossibleEvidence


def sampled_interval(specs, order, target, state, evidence, do, level, samples, seed):
    """The spec's sampler, written independently: Dirichlet(n * p) per
    column with a count, answers by brute force, central quantiles."""
    rng = np.random.default_rng(seed)
    answers = []
    for _ in range(samples):
        drawn = {}
        for v in order:
            values = np.array(specs[v]['values'], dtype=float)
            cases = specs[v].get('cases')
            if cases is not None:
                cases = [cases] * values.shape[1] if np.isscalar(cases) else cases
                for j, n in enumerate(cases):
                    if n is None:
                        continue
                    p = values[:, j]
                    if n > 0:
                        column = np.zeros_like(p)
                        column[p > 0] = rng.dirichlet(n * p[p > 0])
                    else:
                        column = rng.dirichlet(np.ones(len(p)))
                    values[:, j] = column
            drawn[v] = {**specs[v], 'values': values}
        answer = brute_query(drawn, [target], evidence, do)
        if answer is not None:
            answers.append(answer[state])
    return tuple(np.quantile(answers, [(1 - level) / 2, (1 + level) / 2]))


def query_text(target, state, evidence, do):
    parts = ([f"do({', '.join(f'{k}={v}' for k, v in do.items())})"] if do else []) + \
        [f'{k}={v}' for k, v in evidence.items()]
    return f'{target}={state}' + (' | ' + ', '.join(parts) if parts else '')


@pytest.mark.parametrize('seed', range(40))
def test_matches_an_independent_sampler(seed):
    rng = np.random.default_rng(170000 + seed)
    specs, names, cards = random_specs(rng, n_min=2, n_max=5)
    for v in specs:
        columns = np.shape(specs[v]['values'])[1]
        kind = rng.integers(3)
        if kind == 1:
            specs[v]['cases'] = int(rng.integers(0, 60))
        elif kind == 2:
            specs[v]['cases'] = [None if rng.random() < 0.3 else float(rng.uniform(0, 50)) for _ in range(columns)]
    net = BayesNet(specs)
    q, ev, rest = random_query(rng, names, cards, max_query=1, max_evidence=2)
    do = {rest[0]: 0} if rest and rng.random() < 0.3 else {}
    state = int(rng.integers(cards[q[0]]))
    if brute_query(specs, q, ev, do or None) is None:
        with pytest.raises(ImpossibleEvidence):
            net.interval(query_text(q[0], state, ev, do), samples=20, seed=seed)
        return
    level = float(rng.choice([0.5, 0.8, 0.9]))
    got = net.interval(query_text(q[0], state, ev, do), level=level, samples=30, seed=seed)
    expected = sampled_interval(specs, net.variables, q[0], state, ev, do or None, level, 30, seed)
    assert got == pytest.approx(expected, abs=1e-12)


def test_one_column_is_a_beta():
    stats = pytest.importorskip('scipy.stats')
    net = BayesNet({'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.3}, 'cases': 40}})
    low, high = net.interval('Rain=yes', level=0.9, samples=40000)
    assert (low, high) == pytest.approx(tuple(stats.beta.ppf([0.05, 0.95], 12, 28)), abs=0.005)
    assert net.P('Rain=yes') == pytest.approx(0.3)                           # the point answer is the mean


def test_fit_records_cases():
    stats = pytest.importorskip('scipy.stats')
    rows = [{'Rain': 'yes', 'Wet': 'wet'}] * 30 + [{'Rain': 'no', 'Wet': 'dry'}] * 60 + \
        [{'Rain': 'no', 'Wet': 'wet'}] * 10
    net = BayesNet({'Rain': [], 'Wet': 'Rain'}).fit(rows, pseudo_count=1)
    assert net.cases == {'Rain': [102.0], 'Wet': [72.0, 32.0]}               # N(u) + k * alpha per column
    low, high = net.interval('Rain=yes', samples=40000)
    assert (low, high) == pytest.approx(tuple(stats.beta.ppf([0.05, 0.95], 31, 71)), abs=0.005)
    plain = BayesNet({'Rain': [], 'Wet': 'Rain'}).fit(rows)
    assert plain.cases == {'Rain': [100.0], 'Wet': [70.0, 30.0]}
    low, high = plain.interval('Wet=wet | Rain=no', samples=40000)
    assert (low, high) == pytest.approx(tuple(stats.beta.ppf([0.05, 0.95], 10, 60)), abs=0.005)


def test_no_cases_means_certain():
    net = BayesNet({'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.3}},
                    'Wet': {'states': ['dry', 'wet'], 'parents': 'Rain', 'cpt': {'no': {'wet': 0.1}, 'yes': {'wet': 0.9}}}})
    p = net.P('Rain=yes | Wet=wet')
    assert net.interval('Rain=yes | Wet=wet') == (pytest.approx(p), pytest.approx(p))
    assert net.cases == {}


def test_zero_cases_is_flat():
    net = BayesNet({'Coin': {'states': ['h', 't'], 'cpt': [0.5, 0.5], 'cases': 0}})
    assert net.interval('Coin=h', level=0.9, samples=40000) == pytest.approx((0.05, 0.95), abs=0.01)


def test_zero_entries_stay_zero():
    net = BayesNet({'A': {'states': ['x', 'y', 'z'], 'cpt': [0.5, 0.5, 0.0], 'cases': 10}})
    assert net.interval('A=z') == (0.0, 0.0)


BN = """Rain: no, yes
Wet: dry, wet
P(Rain=yes) = 0.2 from 40
P(Wet=wet | Rain=no) = 0.1 from 32
P(Wet=wet | Rain=yes) = 0.9
"""


def test_bn_from():
    net = BayesNet.parse_bn(BN)
    assert net.cases == {'Rain': [40.0], 'Wet': [32.0, None]}
    text = net.to_bn()
    assert 'P(Rain | ) ' not in text and 'from 40\n' in text and 'from 32\n' in text
    back = BayesNet.parse_bn(text)
    assert back.cases == net.cases
    half = BayesNet({'A': {'states': [0, 1], 'cpt': [0.5, 0.5], 'cases': 12.5}})
    assert BayesNet.parse_bn(half.to_bn()).cases == {'A': [12.5]}
    whole_column = BayesNet.parse_bn('A: 0, 1, 2\nP(A) = 0.2, 0.3, 0.5 from 8\n')
    assert whole_column.cases == {'A': [8.0]}
    agree = BayesNet.parse_bn('A: 0, 1, 2\nP(A=0) = 0.2 from 8\nP(A=1) = 0.3 from 8\n')
    assert agree.cases == {'A': [8.0]}


@pytest.mark.parametrize('text, match', [
    ('A: 0, 1, 2\nP(A=0) = 0.2 from 8\nP(A=1) = 0.3 from 9\n', 'lines 2, 3'),
    ('A: 0, 1\nP(A=0) = 0.2 from -1\n', 'line 2'),
    ('A: 0, 1\nP(A=0) = 0.2 from\n', 'line 2'),
    ('A: 0, 1\nP(A=0) = 0.2 from 3 4\n', 'line 2'),
])
def test_bn_from_errors(text, match):
    with pytest.raises(ValueError, match=match):
        BayesNet.parse_bn(text)


def test_query_command_prints_the_interval(tmp_path):
    path = tmp_path / 'm.bn'
    path.write_text(BN)
    net = BayesNet.parse_bn(BN)
    result = subprocess.run([sys.executable, '-m', 'bayesq', 'query', str(path), 'Rain=yes | Wet=wet'],
                            capture_output=True, text=True)
    low, high = net.interval('Rain=yes | Wet=wet')
    assert result.returncode == 0
    assert result.stdout.strip() == (f"P(Rain=yes | Wet=wet) = {net.P('Rain=yes | Wet=wet'):.4f} "
                                     f"(90% credible interval {low:.4f} to {high:.4f})")


@pytest.mark.parametrize('call, match', [
    (lambda n: n.interval('Rain=yes', level=0), 'level'),
    (lambda n: n.interval('Rain=yes', level=1), 'level'),
    (lambda n: n.interval('Rain=yes', samples=1), 'samples'),
    (lambda n: n.interval('Rain=yes', samples=2.5), 'samples'),
    (lambda n: n.interval('Rain | Wet=wet'), 'state'),
    (lambda n: n.interval('Rain=yes, Wet=wet'), 'one'),
])
def test_interval_errors(call, match):
    with pytest.raises(ValueError, match=match):
        call(BayesNet.parse_bn(BN))


@pytest.mark.parametrize('cases, match', [
    ([1, 2], 'one per column'),
    (-1, '>= 0'),
    ([-2], '>= 0'),
    ('many', 'number'),
])
def test_cases_errors(cases, match):
    with pytest.raises(ValueError, match=match):
        BayesNet({'W': {'states': [0, 1], 'parents': [], 'cpt': [0.5, 0.5], 'cases': cases}})


def test_cases_need_a_cpt():
    with pytest.raises(ValueError, match='CPT'):
        BayesNet({'W': {'states': [0, 1], 'cases': 3}})
