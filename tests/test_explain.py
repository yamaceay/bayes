"""SEMANTICS.md §9 (explain) and §10 (rank_observations)."""
import itertools
import math

import numpy as np
import pytest
from conftest import brute_query, random_query, random_specs

from bayesq import BayesNet


def logit2(p):
    return math.log2(p / (1 - p))


def shapley_by_permutations(specs, target, state, evidence, do=None):
    """The definition: each item's marginal contribution to log-odds,
    averaged over every order of adding the evidence. Brute-force queries."""
    def v(items):
        return logit2(brute_query(specs, [target], {k: evidence[k] for k in items}, do)[state])

    names = list(evidence)
    totals = dict.fromkeys(names, 0.0)
    orders = list(itertools.permutations(names))
    for order in orders:
        seen = []
        for name in order:
            before = v(seen)
            seen.append(name)
            totals[name] += v(seen) - before
    return {k: t / len(orders) for k, t in totals.items()}


def mutual_information(specs, target, var, evidence, do=None):
    joint = brute_query(specs, [target, var], evidence, do)
    pt, pv = joint.sum(1), joint.sum(0)
    return sum(joint[i, j] * math.log2(joint[i, j] / (pt[i] * pv[j]))
               for i in range(joint.shape[0]) for j in range(joint.shape[1]) if joint[i, j] > 0)


def entropy(p):
    return -sum(x * math.log2(x) for x in p if x > 0)


# §9 explain

@pytest.mark.parametrize('seed', range(120))
def test_explain_matches_permutation_definition(seed):
    rng = np.random.default_rng(50000 + seed)
    specs, names, cards = random_specs(rng, n_min=3, n_max=7)
    net = BayesNet(specs)
    q, ev, rest = random_query(rng, names, cards, max_query=1, max_evidence=4)
    do = {rest[0]: 0} if rest and rng.random() < 0.3 else None
    target, state = q[0], int(rng.integers(cards[q[0]]))
    posterior = brute_query(specs, [target], ev, do)
    if posterior is None or not 0 < posterior[state] < 1:
        with pytest.raises(ValueError):
            net.explain(f'{target}={state}', ev, do=do)
        return
    result = net.explain(f'{target}={state}', ev, do=do)
    expected = shapley_by_permutations(specs, target, state, ev, do)
    assert set(result.contributions) == set(expected)
    for k in expected:
        assert result.contributions[k] == pytest.approx(expected[k], abs=1e-9)
    # Efficiency: the contributions add up to the total change in log-odds.
    prior = brute_query(specs, [target], {}, do)[state]
    assert result.prior == pytest.approx(prior, abs=1e-12)
    assert result.posterior == pytest.approx(posterior[state], abs=1e-12)
    assert result.total_bits == pytest.approx(logit2(posterior[state]) - logit2(prior), abs=1e-9)
    assert sum(result.contributions.values()) == pytest.approx(result.total_bits, abs=1e-9)


def test_explain_does_not_depend_on_evidence_order():
    rng = np.random.default_rng(1)
    specs, names, cards = random_specs(rng, n_min=6, n_max=6)
    net = BayesNet(specs)
    ev = {v: 0 for v in names[1:5]}
    a = net.explain(f'{names[0]}=0', ev).contributions
    b = net.explain(f'{names[0]}=0', dict(reversed(list(ev.items())))).contributions
    for k in a:
        assert a[k] == pytest.approx(b[k], abs=1e-12)


@pytest.mark.parametrize('seed', range(30))
def test_naive_bayes_contributions_are_log_likelihood_ratios(seed):
    rng = np.random.default_rng(51000 + seed)
    n = int(rng.integers(1, 6))
    prior = rng.dirichlet([1, 1])
    spec = {'T': {'values': [[prior[0]], [prior[1]]]}}
    tables = {}
    for i in range(n):
        k = int(rng.integers(2, 4))
        table = rng.dirichlet(np.ones(k), size=2).T  # P(E_i | T), columns T=0, T=1
        tables[f'E{i}'] = table
        spec[f'E{i}'] = {'parents': 'T', 'values': table.tolist()}
    ev = {e: int(rng.integers(t.shape[0])) for e, t in tables.items()}
    result = BayesNet(spec).explain('T=1', ev)
    for e, s in ev.items():
        llr = math.log2(tables[e][s, 1] / tables[e][s, 0])
        assert result.contributions[e] == pytest.approx(llr, abs=1e-9)


def test_null_item_gets_zero():
    net = BayesNet({
        'T': {'values': [[0.3], [0.7]]},
        'E': {'parents': 'T', 'values': [[0.9, 0.2], [0.1, 0.8]]},
        'Coin': {'values': [[0.5], [0.5]]},
    })
    result = net.explain('T=1', {'E': 1, 'Coin': 0})
    assert result.contributions['Coin'] == pytest.approx(0, abs=1e-12)
    assert result.contributions['E'] == pytest.approx(math.log2(0.8 / 0.1))


def test_explaining_away_is_negative():
    # Rain and Sprinkler both wet the grass. Seeing the sprinkler on lowers
    # the belief in rain once the grass is wet: a negative contribution.
    net = BayesNet({
        'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
        'Sprinkler': {'states': ['off', 'on'], 'cpt': {'on': 0.3}},
        'Wet': {'states': ['dry', 'wet'], 'parents': ['Rain', 'Sprinkler'],
                'cpt': {('no', 'off'): {'wet': 0.01}, ('no', 'on'): {'wet': 0.9},
                        ('yes', 'off'): {'wet': 0.9}, ('yes', 'on'): {'wet': 0.99}}},
    })
    result = net.explain('Rain=yes', {'Wet': 'wet', 'Sprinkler': 'on'})
    assert result.contributions['Wet'] > 0 > result.contributions['Sprinkler']
    assert list(result.contributions) == sorted(result.contributions, key=lambda k: -abs(result.contributions[k]))
    text = str(result)
    assert 'Rain=yes' in text and 'Wet=wet' in text and 'Sprinkler=on' in text


def test_explain_no_evidence():
    result = BayesNet({'T': {'values': [[0.3], [0.7]]}}).explain('T=1', {})
    assert result.contributions == {} and result.total_bits == 0


@pytest.mark.parametrize('args, match', [
    (('T=1', {'E': 1, 'T': 0}), 'also evidence'),
    (('T', {'E': 1}), 'state'),
    (('T=1, E=0', {}), 'one'),
    (('Q=1', {'E': 1}), 'unknown variable'),
])
def test_explain_argument_errors(args, match):
    net = BayesNet({'T': {'values': [[0.3], [0.7]]}, 'E': {'parents': 'T', 'values': [[0.9, 0.2], [0.1, 0.8]]}})
    with pytest.raises(ValueError, match=match):
        net.explain(*args)


def test_explain_certain_belief():
    net = BayesNet({'T': {'values': [[0.3], [0.7]]}, 'E': {'parents': 'T', 'values': [[1.0, 0.0], [0.0, 1.0]]}})
    with pytest.raises(ValueError, match='certain'):
        net.explain('T=1', {'E': 1})


def test_explain_too_much_evidence():
    spec = {'T': {'values': [[0.5], [0.5]]}}
    spec.update({f'E{i}': {'parents': 'T', 'values': [[0.6, 0.4], [0.4, 0.6]]} for i in range(13)})
    with pytest.raises(ValueError, match='12'):
        BayesNet(spec).explain('T=1', {f'E{i}': 1 for i in range(13)})


# §10 rank_observations

@pytest.mark.parametrize('seed', range(120))
def test_information_gain_matches_brute_force(seed):
    rng = np.random.default_rng(52000 + seed)
    specs, names, cards = random_specs(rng, n_min=3, n_max=7)
    net = BayesNet(specs)
    q, ev, rest = random_query(rng, names, cards, max_query=1, max_evidence=2)
    do = {rest[-1]: 0} if len(rest) > 1 and rng.random() < 0.3 else {}
    if brute_query(specs, q, ev, do) is None:
        return
    target = q[0]
    ranking = net.rank_observations(target, ev, do=do or None)
    candidates = [v for v in names if v != target and v not in ev and v not in do]
    assert sorted(v for v, _ in ranking) == sorted(candidates)
    h = entropy(brute_query(specs, [target], ev, do))
    for v, bits in ranking:
        assert bits == pytest.approx(mutual_information(specs, target, v, ev, do), abs=1e-9)
        assert -1e-12 <= bits <= h + 1e-9
        if net.d_separated(target, v, given=list(ev)) and not do:
            assert bits == pytest.approx(0, abs=1e-12)
    gains = [round(b, 12) for _, b in ranking]
    assert gains == sorted(gains, reverse=True)


def test_ranking_ties_in_definition_order():
    net = BayesNet({
        'T': {'values': [[0.5], [0.5]]},
        'A': {'parents': 'T', 'values': [[0.9, 0.1], [0.1, 0.9]]},
        'B': {'parents': 'T', 'values': [[0.9, 0.1], [0.1, 0.9]]},
        'C': {'values': [[0.5], [0.5]]},
    })
    ranking = net.rank_observations('T')
    assert [v for v, _ in ranking] == ['A', 'B', 'C']
    assert ranking[0][1] == pytest.approx(1 - entropy([0.9, 0.1]))
    assert ranking[2][1] == pytest.approx(0, abs=1e-12)


def test_ranking_candidates_and_errors():
    net = BayesNet({'T': {'values': [[0.5], [0.5]]}, 'A': {'parents': 'T', 'values': [[0.9, 0.1], [0.1, 0.9]]},
                    'B': {'parents': 'T', 'values': [[0.6, 0.4], [0.4, 0.6]]}})
    assert [v for v, _ in net.rank_observations('T', candidates=['B'])] == ['B']
    with pytest.raises(ValueError, match='also evidence'):
        net.rank_observations('T', {'T': 0})
    with pytest.raises(ValueError, match='candidate'):
        net.rank_observations('T', {'A': 0}, candidates=['A'])
    with pytest.raises(ValueError, match='candidate'):
        net.rank_observations('T', candidates=['T'])
