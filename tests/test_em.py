"""SEMANTICS.md §8: learning with missing values and hidden variables (EM)."""
import math
import warnings

import numpy as np
import pytest
from conftest import brute_joint, random_specs

from bayesq import BayesNet


def sample(rng, specs, n):
    joint, names = brute_joint(specs)
    flat = joint.ravel() / joint.sum()
    picks = rng.choice(len(flat), size=n, p=flat)
    return [dict(zip(names, map(int, np.unravel_index(i, joint.shape)))) for i in picks]


def em_by_brute_force(specs, rows, iterations, alpha=0.0):
    """EM with the E-step done on the full brute-force joint."""
    specs = {v: {**s, 'values': np.asarray(s['values'], dtype=float)} for v, s in specs.items()}
    for _ in range(iterations):
        joint, names = brute_joint(specs)
        axis = {n: i for i, n in enumerate(names)}
        counts = {v: np.zeros(joint.shape) for v in specs}
        posterior_sum = np.zeros(joint.shape)
        for row in rows:
            mask = np.ones(joint.shape, dtype=bool)
            for v, x in row.items():
                if x is None:
                    continue
                index = [slice(None)] * joint.ndim
                index[axis[v]] = np.arange(joint.shape[axis[v]]) != x
                mask[tuple(index)] = False
            post = np.where(mask, joint, 0.0)
            posterior_sum += post / post.sum()
        new = {}
        for v, s in specs.items():
            family = [v, *s['parents']]
            other = tuple(axis[n] for n in names if n not in family)
            c = posterior_sum.sum(axis=other)
            kept = [n for n in names if n in family]
            c = np.transpose(c, [kept.index(f) for f in family]).reshape(len(s['values']), -1)
            k = c.shape[0]
            totals = c.sum(axis=0) + k * alpha
            with np.errstate(invalid='ignore', divide='ignore'):
                values = np.where(totals > 0, (c + alpha) / totals, 1.0 / k)
            new[v] = {**s, 'values': values}
        specs = new
    return specs


def brute_log_likelihood(specs, rows):
    joint, names = brute_joint(specs)
    total = 0.0
    for row in rows:
        index = tuple(row[n] if row.get(n) is not None else slice(None) for n in names)
        total += math.log(joint[index].sum())
    return total


def with_states(specs):
    return {v: {**s, 'states': list(range(len(s['values'])))} for v, s in specs.items()}


def hide(rng, rows, names, p_missing, hidden=()):
    out = []
    for row in rows:
        new = {}
        for v in names:
            if v in hidden:
                continue
            new[v] = None if rng.random() < p_missing else row[v]
        out.append(new)
    return out


def fit_quietly(net, rows, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return net.fit(rows, **kwargs)


@pytest.mark.parametrize('seed', range(40))
def test_every_iteration_matches_brute_force_em(seed):
    rng = np.random.default_rng(99000 + seed)
    specs, names, cards = random_specs(rng, n_min=2, n_max=4, zero_prob=0.0)
    specs = with_states(specs)
    hidden = [str(rng.choice(names))] if rng.random() < 0.4 else []
    rows = hide(rng, sample(rng, specs, 30), names, p_missing=0.3, hidden=hidden)
    start = {v: {**s, 'values': rng.dirichlet(np.ones(len(s['values'])), size=np.shape(s['values'])[1]).T.tolist()}
             for v, s in specs.items()}   # a different starting point, same shapes
    alpha = float(rng.choice([0.0, 0.5]))
    iterations = int(rng.integers(1, 6))
    net = fit_quietly(BayesNet(start), rows, pseudo_count=alpha, max_iter=iterations, tol=0)
    expected = em_by_brute_force(start, rows, iterations, alpha)
    for v in specs:
        np.testing.assert_allclose(net.values(v), expected[v]['values'], atol=1e-10, err_msg=v)


@pytest.mark.parametrize('seed', range(20))
def test_log_likelihood_matches_brute_force_and_never_decreases(seed):
    rng = np.random.default_rng(99500 + seed)
    specs, names, cards = random_specs(rng, n_min=2, n_max=4, zero_prob=0.0)
    specs = with_states(specs)
    rows = hide(rng, sample(rng, specs, 25), names, p_missing=0.35, hidden=[names[0]])
    net = BayesNet(specs)
    assert net.log_likelihood(rows) == pytest.approx(brute_log_likelihood(specs, rows))
    previous = -math.inf
    for k in range(1, 8):
        fitted = fit_quietly(BayesNet(specs), rows, max_iter=k, tol=0)
        ll = fitted.log_likelihood(rows)
        assert ll >= previous - 1e-9
        previous = ll


def test_random_start_follows_the_seed():
    # No CPTs given: the start is drawn from default_rng(seed), Dirichlet(1)
    # per column, in definition order then column order.
    structure = {'H': {'states': [0, 1], 'parents': []}, 'A': {'states': [0, 1], 'parents': ['H']},
                 'B': {'states': [0, 1, 2], 'parents': ['H']}}
    rows = [{'A': 0, 'B': 2}, {'A': 1, 'B': 0}, {'A': 1, 'B': 1}, {'A': 0, 'B': 2}, {'A': None, 'B': 1}]
    draw = np.random.default_rng(7)
    start = {}
    for v, s in structure.items():
        k = len(s['states'])
        columns = 2 if s['parents'] else 1
        start[v] = {**s, 'values': np.array([draw.dirichlet(np.ones(k)) for _ in range(columns)]).T}
    net = fit_quietly(BayesNet({v: {'states': s['states'], 'parents': s['parents']} for v, s in structure.items()}),
                      rows, max_iter=3, tol=0, seed=7)
    expected = em_by_brute_force(start, rows, 3)
    for v in structure:
        np.testing.assert_allclose(net.values(v), expected[v]['values'], atol=1e-10)
    again = fit_quietly(BayesNet({v: {'states': s['states'], 'parents': s['parents']} for v, s in structure.items()}),
                        rows, max_iter=3, tol=0, seed=7)
    assert all(np.array_equal(net.values(v), again.values(v)) for v in structure)


def test_hand_worked_iteration_and_fixed_point():
    # X alone; rows yes, no, missing; start P(yes)=0.2.
    # Iteration 1: expected counts yes = 1 + 0.2, no = 1 + 0.8, so P(yes) = 1.2/3 = 0.4.
    # Fixed point: p = (1 + p)/3, so p = 1/2.
    rows = [{'X': 'yes'}, {'X': 'no'}, {'X': None}]
    start = {'X': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}}}
    assert fit_quietly(BayesNet(start), rows, max_iter=1).P('X=yes') == pytest.approx(0.4)
    assert BayesNet(start).fit(rows, tol=1e-12).P('X=yes') == pytest.approx(0.5, abs=1e-9)

    # X -> Y; rows (yes, yes), (?, yes), (no, no); start P(X=yes)=0.5,
    # P(Y=yes | X=yes)=0.8, P(Y=yes | X=no)=0.2.
    # E-step: P(X=yes | Y=yes) = 0.4 / (0.4 + 0.1) = 0.8.
    # M-step: P(X=yes) = 1.8/3; P(Y=yes | X=yes) = 1.8/1.8; P(Y=yes | X=no) = 0.2/1.2.
    net = BayesNet({'X': {'states': ['no', 'yes'], 'cpt': {'yes': 0.5}},
                    'Y': {'states': ['no', 'yes'], 'parents': 'X', 'cpt': {'no': {'yes': 0.2}, 'yes': {'yes': 0.8}}}})
    fit_quietly(net, [{'X': 'yes', 'Y': 'yes'}, {'Y': 'yes'}, {'X': 'no', 'Y': 'no'}], max_iter=1)
    assert net.P('X=yes') == pytest.approx(0.6)
    assert net.P('Y=yes | X=yes') == pytest.approx(1.0)
    assert net.P('Y=yes | X=no') == pytest.approx(1 / 6)


def test_complete_data_is_plain_counting():
    rows = [{'A': 'x', 'B': 'u'}, {'A': 'y', 'B': 'u'}, {'A': 'x', 'B': 'v'}]
    counted = BayesNet({'A': [], 'B': 'A'}).fit(rows)
    assert counted.P('B=u | A=x') == pytest.approx(0.5)
    with warnings.catch_warnings():
        warnings.simplefilter('error')   # no EM, so no convergence warning even with max_iter=1
        BayesNet({'A': [], 'B': 'A'}).fit(rows, max_iter=1)


def test_recovers_a_hidden_class():
    rng = np.random.default_rng(11)
    truth = {'Class': {'states': [0, 1], 'parents': [], 'values': [[0.4], [0.6]]},
             'A': {'parents': ['Class'], 'values': [[0.9, 0.2], [0.1, 0.8]]},
             'B': {'parents': ['Class'], 'values': [[0.85, 0.1], [0.15, 0.9]]},
             'C': {'parents': ['Class'], 'values': [[0.2, 0.7], [0.8, 0.3]]}}
    rows = [{k: v for k, v in r.items() if k != 'Class'} for r in sample(rng, truth, 4000)]
    net = BayesNet({'Class': {'states': [0, 1]}, 'A': 'Class', 'B': 'Class', 'C': 'Class'}).fit(rows)
    flip = net.values('A')[0, 0] < 0.5          # hidden labels are arbitrary: match them up
    order = [1, 0] if flip else [0, 1]
    np.testing.assert_allclose(net.values('Class')[order, 0], [0.4, 0.6], atol=0.05)
    for v in 'ABC':
        np.testing.assert_allclose(net.values(v)[:, order], truth[v]['values'], atol=0.05)


def test_recovers_parameters_from_data_missing_at_random():
    rng = np.random.default_rng(12)
    truth = {'X': {'parents': [], 'values': [[0.3], [0.7]]},
             'Y': {'parents': ['X'], 'values': [[0.8, 0.25], [0.2, 0.75]]}}
    rows = hide(rng, sample(rng, truth, 5000), ['X', 'Y'], p_missing=0.3)
    net = BayesNet({'X': {'states': [0, 1]}, 'Y': {'states': [0, 1], 'parents': 'X'}}).fit(rows)
    np.testing.assert_allclose(net.values('X'), truth['X']['values'], atol=0.03)
    np.testing.assert_allclose(net.values('Y'), truth['Y']['values'], atol=0.03)


def test_warns_when_not_converged():
    rows = [{'X': 'yes'}, {'X': 'no'}, {'X': None}]
    with pytest.warns(UserWarning, match='converge'):
        BayesNet({'X': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}}}).fit(rows, max_iter=2)


@pytest.mark.parametrize('spec, rows, kwargs, match', [
    ({'A': [], 'B': 'A'}, [{'A': 'x'}], {}, "states"),
    ({'A': [], 'B': 'A'}, [{'A': 'x', 'B': None}], {}, "states"),
    ({'A': {'states': ['x', 'y'], 'cpt': [1.0, 0.0]}, 'B': {'states': [0, 1], 'parents': 'A'}},
     [{'A': 'y', 'B': 0}, {'B': 1}], {}, "row 0"),
    ({'A': {'states': ['x', 'y']}}, [{'A': None}], {'max_iter': 0}, "max_iter"),
    ({'A': {'states': ['x', 'y']}}, [{'A': None}], {'tol': -1}, "tol"),
])
def test_errors(spec, rows, kwargs, match):
    with pytest.raises(ValueError, match=match):
        BayesNet(spec).fit(rows, **kwargs)


def test_log_likelihood_of_impossible_row():
    net = BayesNet({'A': {'states': ['x', 'y'], 'cpt': [1.0, 0.0]}})
    assert net.log_likelihood([{'A': 'y'}]) == -math.inf
    assert net.log_likelihood([{'A': 'x'}, {}]) == 0.0


def test_no_warning_when_converged():
    rows = [{'X': 'yes'}, {'X': 'no'}, {'X': None}]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        BayesNet({'X': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}}}).fit(rows)
