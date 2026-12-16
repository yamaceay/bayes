"""SEMANTICS.md §15: dynamic Bayesian networks and hidden Markov models."""
import itertools

import numpy as np
import pytest
from conftest import brute_query

from bayesq import BayesNet, DynamicBayesNet


# The umbrella world (Russell & Norvig, Artificial Intelligence: A Modern
# Approach, ch. 14): P(R0)=0.5, P(R_t | R_t-1) = 0.7 / 0.3, P(U | R) = 0.9 / 0.2.

def umbrella():
    return DynamicBayesNet(
        transition={
            'Rain': {'states': ['no', 'yes'], 'parents': 'Rain[t-1]',
                     'cpt': {'no': {'yes': 0.3}, 'yes': {'yes': 0.7}}},
            'Umbrella': {'states': ['no', 'yes'], 'parents': 'Rain',
                         'cpt': {'no': {'yes': 0.2}, 'yes': {'yes': 0.9}}},
        },
        initial={'Rain': {'cpt': {'yes': 0.5}}},
    )


DAYS = [{}, {'Umbrella': 'yes'}, {'Umbrella': 'yes'}]   # day 0 has no observation, as in the book


def test_umbrella_world_textbook_numbers():
    dbn = umbrella()
    filtered = dbn.filter('Rain', DAYS)
    assert filtered[0]['yes'] == pytest.approx(0.5)
    assert filtered[1]['yes'] == pytest.approx(0.818, abs=5e-4)    # the book's P(R1 | u1)
    assert filtered[2]['yes'] == pytest.approx(0.883, abs=5e-4)    # P(R2 | u1, u2)
    smoothed = dbn.smooth('Rain', DAYS)
    assert smoothed[1]['yes'] == pytest.approx(0.883, abs=5e-4)    # P(R1 | u1, u2)
    assert smoothed[2]['yes'] == pytest.approx(filtered[2]['yes'])
    assert filtered[0].variables == ['Rain']


def test_unroll_matches_a_hand_built_network():
    net = umbrella().unroll(3)
    hand = BayesNet({
        'Rain[0]': {'states': ['no', 'yes'], 'cpt': {'yes': 0.5}},
        'Umbrella[0]': {'states': ['no', 'yes'], 'parents': 'Rain[0]', 'cpt': {'no': {'yes': 0.2}, 'yes': {'yes': 0.9}}},
        'Rain[1]': {'states': ['no', 'yes'], 'parents': 'Rain[0]', 'cpt': {'no': {'yes': 0.3}, 'yes': {'yes': 0.7}}},
        'Umbrella[1]': {'states': ['no', 'yes'], 'parents': 'Rain[1]', 'cpt': {'no': {'yes': 0.2}, 'yes': {'yes': 0.9}}},
        'Rain[2]': {'states': ['no', 'yes'], 'parents': 'Rain[1]', 'cpt': {'no': {'yes': 0.3}, 'yes': {'yes': 0.7}}},
        'Umbrella[2]': {'states': ['no', 'yes'], 'parents': 'Rain[2]', 'cpt': {'no': {'yes': 0.2}, 'yes': {'yes': 0.9}}},
    })
    assert net.variables == hand.variables and net.parents == hand.parents and net.states == hand.states
    for v in net.variables:
        np.testing.assert_allclose(net.values(v), hand.values(v), atol=0)
    assert net.P('Rain[2]=yes | Umbrella[1]=yes') == pytest.approx(hand.P('Rain[2]=yes | Umbrella[1]=yes'))


# Random DBNs, unrolled independently by the test.

def random_dbn(rng):
    """A random DBN as (transition, initial, cards, order): transition specs
    use 'values' and parents among 'X' (same step) and 'X[t-1]'."""
    n = int(rng.integers(2, 4))
    names = [f'V{i}' for i in range(n)]
    cards = {v: int(rng.integers(2, 4)) for v in names}
    transition, initial = {}, {}
    for i, v in enumerate(names):
        same = [u for u in names[:i] if rng.random() < 0.5]
        prev = [u for u in names if rng.random() < 0.4]
        parents = same + [f'{u}[t-1]' for u in prev]
        rng.shuffle(parents)
        ncols = int(np.prod([cards[p.split('[')[0]] for p in parents])) if parents else 1
        transition[v] = {'parents': parents, 'values': rng.dirichlet(np.ones(cards[v]), size=ncols).T.tolist()}
        if prev or rng.random() < 0.3:
            ip = [u for u in names[:i] if rng.random() < 0.5]
            ncols = int(np.prod([cards[p] for p in ip])) if ip else 1
            initial[v] = {'parents': ip, 'values': rng.dirichlet(np.ones(cards[v]), size=ncols).T.tolist()}
    return transition, initial, cards, names


def unroll_by_hand(transition, initial, T):
    specs = {}
    for t in range(T):
        for v, s in transition.items():
            if t == 0 and v in initial:
                spec = initial[v]
                parents = [f'{p}[0]' for p in spec['parents']]
            else:
                spec = s
                parents = [f'{p[:-5]}[{t - 1}]' if p.endswith('[t-1]') else f'{p}[{t}]' for p in s['parents']]
            specs[f'{v}[{t}]'] = {'parents': parents, 'values': spec['values']}
    return specs


@pytest.mark.parametrize('seed', range(60))
def test_random_dbns_against_brute_force(seed):
    rng = np.random.default_rng(95000 + seed)
    transition, initial, cards, names = random_dbn(rng)
    dbn = DynamicBayesNet(transition, initial)
    T = int(rng.integers(1, 4))
    specs = unroll_by_hand(transition, initial, T)
    net = dbn.unroll(T)
    assert net.variables == list(specs)
    for v, s in specs.items():
        assert net.parents[v] == s['parents']
        np.testing.assert_allclose(net.values(v), s['values'], atol=1e-12)

    target = str(rng.choice(names))
    others = [v for v in names if v != target]
    observations = [{u: int(rng.integers(cards[u])) for u in others if rng.random() < 0.5} for _ in range(T)]
    evidence = {f'{u}[{t}]': x for t, obs in enumerate(observations) for u, x in obs.items()}
    if brute_query(specs, [f'{target}[{T - 1}]'], evidence, {}) is None:
        return
    filtered = dbn.filter(target, observations)
    smoothed = dbn.smooth(target, observations)
    for t in range(T):
        upto = {k: x for k, x in evidence.items() if int(k.split('[')[1][:-1]) <= t}
        np.testing.assert_allclose(filtered[t].values, brute_query(specs, [f'{target}[{t}]'], upto, {}), atol=1e-10)
        np.testing.assert_allclose(smoothed[t].values, brute_query(specs, [f'{target}[{t}]'], evidence, {}), atol=1e-10)

    seq = [f'{target}[{t}]' for t in range(T)]
    joint = brute_query(specs, seq, evidence, {})
    best = np.unravel_index(np.argmax(joint), joint.shape)   # first maximum in state order
    assert dbn.most_likely(target, observations) == [int(x) for x in best]

    steps = int(rng.integers(1, 3))
    longer = unroll_by_hand(transition, initial, T + steps)
    for k, dist in enumerate(dbn.forecast(target, observations, steps), start=1):
        np.testing.assert_allclose(dist.values, brute_query(longer, [f'{target}[{T - 1 + k}]'], evidence, {}), atol=1e-10)


# Hidden Markov models, against an independent forward-backward and Viterbi.

def forward_backward(start, A, B, obs):
    """Filtered and smoothed state probabilities; obs[t] is None when unseen."""
    T, n = len(obs), len(start)
    lik = [np.ones(n) if o is None else B[:, o] for o in obs]
    alpha = np.zeros((T, n))
    alpha[0] = start * lik[0]
    alpha[0] /= alpha[0].sum()
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ A) * lik[t]
        alpha[t] /= alpha[t].sum()
    beta = np.ones((T, n))
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (lik[t + 1] * beta[t + 1])
        beta[t] /= beta[t].sum()
    gamma = alpha * beta
    return alpha, gamma / gamma.sum(axis=1, keepdims=True)


def viterbi_brute(start, A, B, obs):
    n, best, arg = len(start), -1.0, None
    for seq in itertools.product(range(n), repeat=len(obs)):
        p = start[seq[0]]
        for t in range(1, len(seq)):
            p *= A[seq[t - 1], seq[t]]
        for t, o in enumerate(obs):
            if o is not None:
                p *= B[seq[t], o]
        if p > best + 1e-15:
            best, arg = p, list(seq)
    return arg


@pytest.mark.parametrize('seed', range(40))
def test_hmm_against_forward_backward(seed):
    rng = np.random.default_rng(97000 + seed)
    n, m, T = int(rng.integers(2, 4)), int(rng.integers(2, 4)), int(rng.integers(1, 6))
    start = rng.dirichlet(np.ones(n))
    A = rng.dirichlet(np.ones(n), size=n)
    B = rng.dirichlet(np.ones(m), size=n)
    obs = [None if rng.random() < 0.2 else int(rng.integers(m)) for _ in range(T)]
    dbn = DynamicBayesNet.hmm(start.tolist(), A.tolist(), B.tolist())
    observations = [{} if o is None else {'Observed': o} for o in obs]
    alpha, gamma = forward_backward(start, A, B, obs)
    np.testing.assert_allclose([d.values for d in dbn.filter('Hidden', observations)], alpha, atol=1e-10)
    np.testing.assert_allclose([d.values for d in dbn.smooth('Hidden', observations)], gamma, atol=1e-10)
    assert dbn.most_likely('Hidden', observations) == viterbi_brute(start, A, B, obs)
    belief = alpha[-1]
    for k, dist in enumerate(dbn.forecast('Hidden', observations, 3), start=1):
        np.testing.assert_allclose(dist.values, belief @ np.linalg.matrix_power(A, k), atol=1e-10)
    np.testing.assert_allclose(dbn.forecast('Observed', observations, 1)[0].values, belief @ A @ B, atol=1e-10)


def test_hmm_named_states_and_names():
    dbn = DynamicBayesNet.hmm([0.6, 0.4], [[0.7, 0.3], [0.4, 0.6]], [[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]],
                              hidden_states=['rainy', 'sunny'], observed_states=['walk', 'shop', 'clean'],
                              hidden='Weather', observed='Activity')
    net = dbn.unroll(2)
    assert net.variables == ['Weather[0]', 'Activity[0]', 'Weather[1]', 'Activity[1]']
    assert net.states['Weather[1]'] == ['rainy', 'sunny']
    # Bayes' rule at step 0: P(rainy | walk) = 0.6*0.5 / (0.6*0.5 + 0.4*0.1).
    p = 0.6 * 0.5 / (0.6 * 0.5 + 0.4 * 0.1)
    assert dbn.filter('Weather', [{'Activity': 'walk'}])[0]['rainy'] == pytest.approx(p)


# Learning from sequences.

def test_fit_counts():
    dbn = DynamicBayesNet({'Rain': {'parents': 'Rain[t-1]'}, 'Umbrella': 'Rain'}, initial={'Rain': []})
    seqs = [
        [{'Rain': 'yes', 'Umbrella': 'yes'}, {'Rain': 'yes', 'Umbrella': 'no'}, {'Rain': 'no', 'Umbrella': 'no'}],
        [{'Rain': 'no', 'Umbrella': 'no'}, {'Rain': 'no', 'Umbrella': 'yes'}],
    ]
    assert dbn.fit(seqs) is dbn
    net = dbn.unroll(2)
    assert net.states['Rain[0]'] == ['no', 'yes']
    # Initial Rain from step 0 of each sequence: yes, no.
    assert net.P('Rain[0]=yes') == pytest.approx(1 / 2)
    # Transitions (t >= 1): yes->yes, yes->no, no->no.  P(yes | yes) = 1/2, P(yes | no) = 0.
    assert net.P('Rain[1]=yes | Rain[0]=yes') == pytest.approx(1 / 2)
    assert net.P('Rain[1]=yes | Rain[0]=no') == pytest.approx(0.0)
    # Umbrella has no initial spec: pooled over all 5 rows. Rain=yes: (yes, no); Rain=no: (no, no, yes).
    assert net.P('Umbrella[0]=yes | Rain[0]=yes') == pytest.approx(1 / 2)
    assert net.P('Umbrella[1]=yes | Rain[1]=no') == pytest.approx(1 / 3)
    dbn.fit(seqs, pseudo_count=1)
    assert dbn.unroll(2).P('Rain[1]=yes | Rain[0]=no') == pytest.approx(1 / 3)   # one transition from no: (0+1) / (1+2)


def test_fit_round_trip_recovers_parameters():
    rng = np.random.default_rng(3)
    start, A, B = np.array([0.3, 0.7]), np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([[0.7, 0.3], [0.1, 0.9]])
    seqs = []
    for _ in range(300):
        h, seq = rng.choice(2, p=start), []
        for t in range(20):
            if t:
                h = rng.choice(2, p=A[h])
            seq.append({'Hidden': int(h), 'Observed': int(rng.choice(2, p=B[h]))})
        seqs.append(seq)
    dbn = DynamicBayesNet({'Hidden': {'parents': 'Hidden[t-1]'}, 'Observed': 'Hidden'}, initial={'Hidden': []}).fit(seqs)
    net = dbn.unroll(2)
    np.testing.assert_allclose(net.values('Hidden[1]').T, A, atol=0.03)
    np.testing.assert_allclose(net.values('Observed[1]').T, B, atol=0.03)


@pytest.mark.parametrize('make, match', [
    (lambda: DynamicBayesNet({'R': {'parents': 'R[t-1]', 'cpt': [[0.5, 0.5], [0.5, 0.5]]}}), 'initial'),
    (lambda: DynamicBayesNet({'R': {'parents': 'R[t-2]'}}, {'R': []}), 't-1'),
    (lambda: DynamicBayesNet({'R': {'parents': 'S[t-1]'}}, {'R': []}), 'not defined'),
    (lambda: DynamicBayesNet({'R[x]': []}), r'\['),
    (lambda: DynamicBayesNet({'R': []}, {'S': []}), 'transition'),
    (lambda: DynamicBayesNet({'R': {'states': ['a', 'b']}}, {'R': {'states': ['b', 'a']}}), 'states'),
    (lambda: DynamicBayesNet({'R': {'parents': 'R[t-1]'}}, {'R': ['R[t-1]']}), 'same step'),
    (lambda: DynamicBayesNet({'A': 'B', 'B': 'A'}), 'cycle'),
])
def test_construction_errors(make, match):
    with pytest.raises(ValueError, match=match):
        make()


def test_query_errors():
    dbn = umbrella()
    with pytest.raises(ValueError, match='at least one step'):
        dbn.filter('Rain', [])
    with pytest.raises(ValueError, match='unknown variable'):
        dbn.filter('Snow', DAYS)
    with pytest.raises(ValueError, match='not a state'):
        dbn.smooth('Rain', [{'Umbrella': 'maybe'}])
    with pytest.raises(ValueError, match='evidence'):
        dbn.smooth('Rain', [{'Rain': 'yes'}])
    with pytest.raises(ValueError, match='T >= 1'):
        dbn.unroll(0)
    impossible = DynamicBayesNet({'R': {'parents': 'R[t-1]', 'values': [[1.0, 1.0], [0.0, 0.0]]}, 'U': {'parents': 'R', 'values': [[1.0, 0.0], [0.0, 1.0]]}},
                                 {'R': {'values': [[1.0], [0.0]]}})
    with pytest.raises(ValueError, match='impossible'):
        impossible.filter('R', [{}, {'U': 1}])
    assert impossible.filter('R', [{'U': None}, {}])[1].values.tolist() == [1.0, 0.0]   # None is ignored


def test_unrolled_network_supports_everything():
    net = umbrella().unroll(3)
    assert net.d_separated('Rain[0]', 'Rain[2]', given='Rain[1]')
    assert net.active_path('Umbrella[0]', 'Umbrella[2]') == ['Umbrella[0]', 'Rain[0]', 'Rain[1]', 'Rain[2]', 'Umbrella[2]']
    assert net.P('Rain[2]=yes | do(Rain[1]=yes)') == pytest.approx(0.7)
    assert set(net.explain('Rain[1]=yes', {'Umbrella[0]': 'yes', 'Umbrella[1]': 'yes'}).contributions) == {'Umbrella[0]', 'Umbrella[1]'}
    BayesNet.parse_bn(net.to_bn())   # names with [ ] survive the text format
