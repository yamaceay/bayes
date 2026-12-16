"""SEMANTICS.md §9 (explain) and §10 (rank_observations)."""
import itertools
import math

import numpy as np
import pytest
from conftest import brute_query, random_query, random_specs

from bayesq import BayesNet, ImpossibleEvidence


def logit2(p):
    return math.log2(p / (1 - p))


def shapley_by_permutations(specs, target, state, evidence, do=None, scale=logit2):
    """The definition: each item's marginal contribution to log-odds (or to
    another scale), averaged over every order of adding the evidence."""
    def v(items):
        return scale(brute_query(specs, [target], {k: evidence[k] for k in items}, do)[state])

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
    if posterior is None:
        with pytest.raises(ImpossibleEvidence):
            net.explain(f'{target}={state}', ev, do=do)
        return
    result = net.explain(f'{target}={state}', ev, do=do)
    assert result.stderr is None
    if not 0 < posterior[state] < 1:          # a sure belief: the same formula in probability
        expected = shapley_by_permutations(specs, target, state, ev, do, scale=lambda p: p)
        assert result.unit == 'probability'
        assert result.total_bits == (math.inf if posterior[state] == 1 else -math.inf)
        for k in expected:
            assert result.contributions[k] == pytest.approx(expected[k], abs=1e-9)
        assert sum(result.contributions.values()) == pytest.approx(result.total, abs=1e-9)
        assert result.total == pytest.approx(posterior[state] - brute_query(specs, [target], {}, do)[state])
        return
    assert result.unit == 'bits'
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
    assert result.total == result.total_bits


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


def test_explain_sure_belief_by_hand():
    # T: P(1)=0.7; E copies T exactly; F is noise. Seeing E=1 makes T=1 certain.
    # In probability: v({})=0.7, v({E})=1, v({F})=0.7, v({E,F})=1, so E gets 0.3 and F 0.
    net = BayesNet({'T': {'values': [[0.3], [0.7]]}, 'E': {'parents': 'T', 'values': [[1.0, 0.0], [0.0, 1.0]]},
                    'F': {'values': [[0.5], [0.5]]}})
    result = net.explain('T=1', {'E': 1, 'F': 0})
    assert result.unit == 'probability' and result.total_bits == math.inf
    assert result.contributions == pytest.approx({'E': 0.3, 'F': 0.0})
    assert 'percentage points' in str(result)
    assert net.explain('T=0', {'E': 1}).total_bits == -math.inf


def sampled_shapley(net, target, evidence, samples, seed, do=None):
    """An independent sampler following the spec: orders over the items in
    definition order, one default_rng(seed).permutation(n) per sample."""
    var, state = target.split('=')
    state = int(state) if state.isdigit() else state
    items = [v for v in net.variables if v in evidence]
    p = lambda S: net.P_given(var, state, {k: evidence[k] for k in S}, do)
    v = lambda S: logit2(p(S))
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in items}
    for _ in range(samples):
        order = [items[i] for i in rng.permutation(len(items))]
        seen = []
        for k in order:
            before = v(seen)
            seen.append(k)
            draws[k].append(v(seen) - before)
    mean = {k: float(np.mean(d)) for k, d in draws.items()}
    stderr = {k: float(np.std(d, ddof=1) / math.sqrt(samples)) if samples > 1 else 0.0 for k, d in draws.items()}
    return mean, stderr


def naive_bayes(n, rng):
    spec = {'T': {'values': [[0.5], [0.5]]}}
    for i in range(n):
        a, b = rng.uniform(0.1, 0.9, size=2)
        spec[f'E{i}'] = {'parents': 'T', 'values': [[a, b], [1 - a, 1 - b]]}
    return spec


def chain_with_side_effects(n, rng):
    """T -> H -> each E_i, so contributions interact (not additive)."""
    spec = {'T': {'values': [[0.4], [0.6]]}, 'H': {'parents': 'T', 'values': [[0.8, 0.3], [0.2, 0.7]]}}
    for i in range(n):
        a, b = rng.uniform(0.1, 0.9, size=2)
        spec[f'E{i}'] = {'parents': 'H', 'values': [[a, b], [1 - a, 1 - b]]}
    return spec


@pytest.fixture(autouse=True)
def _p_given(monkeypatch):
    def P_given(self, var, state, evidence, do=None):
        return self.predict_proba(var, evidence, do=do)[state]
    monkeypatch.setattr(BayesNet, 'P_given', P_given, raising=False)


@pytest.mark.parametrize('seed', range(6))
def test_sampling_matches_an_independent_sampler(seed):
    rng = np.random.default_rng(seed)
    net = BayesNet(chain_with_side_effects(5, rng))
    evidence = {f'E{i}': int(rng.integers(2)) for i in reversed(range(5))}   # given out of order
    result = net.explain('T=1', evidence, samples=7, seed=seed)
    mean, stderr = sampled_shapley(net, 'T=1', evidence, 7, seed)
    assert result.contributions == pytest.approx(mean, abs=1e-12)
    assert result.stderr == pytest.approx(stderr, abs=1e-12)
    assert sum(result.contributions.values()) == pytest.approx(result.total_bits, abs=1e-9)   # exact efficiency
    again = net.explain('T=1', dict(reversed(list(evidence.items()))), samples=7, seed=seed)
    assert again.contributions == result.contributions                        # order-free


def test_one_sample_has_zero_stderr():
    net = BayesNet(chain_with_side_effects(3, np.random.default_rng(0)))
    result = net.explain('T=1', {'E0': 1, 'E1': 0, 'E2': 1}, samples=1)
    assert set(result.stderr.values()) == {0.0}


def test_sampling_converges_to_exact():
    rng = np.random.default_rng(3)
    net = BayesNet(chain_with_side_effects(6, rng))
    evidence = {f'E{i}': int(rng.integers(2)) for i in range(6)}
    exact = net.explain('T=1', evidence).contributions
    sampled = net.explain('T=1', evidence, samples=2000, seed=1)
    for k in exact:
        assert abs(sampled.contributions[k] - exact[k]) < 5 * sampled.stderr[k] + 1e-12


def test_more_than_12_items_is_sampled():
    rng = np.random.default_rng(4)
    net = BayesNet(naive_bayes(16, rng))
    evidence = {f'E{i}': int(rng.integers(2)) for i in range(16)}
    result = net.explain('T=1', evidence, samples=20)
    # Naive Bayes: every order gives each item its log-likelihood ratio, so sampling is exact here.
    for i in range(16):
        cpt = net.values(f'E{i}')
        llr = math.log2(cpt[evidence[f'E{i}'], 1] / cpt[evidence[f'E{i}'], 0])
        assert result.contributions[f'E{i}'] == pytest.approx(llr, abs=1e-9)
        assert result.stderr[f'E{i}'] == pytest.approx(0, abs=1e-9)
    interacting = BayesNet(chain_with_side_effects(13, rng))
    evidence = {f'E{i}': int(rng.integers(2)) for i in range(13)}
    default = interacting.explain('T=1', evidence)                           # 13 items: sampled, 200 orders
    assert default.contributions == interacting.explain('T=1', evidence, samples=200, seed=0).contributions
    assert default.contributions != interacting.explain('T=1', evidence, samples=199, seed=0).contributions


def test_12_items_are_exact():
    net = BayesNet(chain_with_side_effects(12, np.random.default_rng(5)))
    assert net.explain('T=1', {f'E{i}': i % 2 for i in range(12)}).stderr is None


@pytest.mark.parametrize('samples', [0, -1, 1.5, True])
def test_bad_samples(samples):
    net = BayesNet(naive_bayes(2, np.random.default_rng(0)))
    with pytest.raises(ValueError, match='samples'):
        net.explain('T=1', {'E0': 1}, samples=samples)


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
