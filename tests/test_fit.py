"""SEMANTICS.md §8: learning CPTs from data."""
import warnings

import numpy as np
import pytest
from conftest import oracle, random_specs

from bayesq import BayesNet

ROWS = [
    {'A': 'x', 'B': 'lo'},
    {'A': 'x', 'B': 'hi'},
    {'A': 'y', 'B': 'hi'},
    {'A': 'y', 'B': 'hi'},
    {'A': 'y', 'B': 'lo'},
]


def test_counts_by_hand():
    net = BayesNet({'A': [], 'B': 'A'}).fit(ROWS)
    assert net.states == {'A': ['x', 'y'], 'B': ['hi', 'lo']}  # sorted
    assert net.P('A=y') == pytest.approx(3 / 5)
    assert net.P('B=hi | A=x') == pytest.approx(1 / 2)
    assert net.P('B=hi | A=y') == pytest.approx(2 / 3)


def test_pseudo_count_by_hand():
    net = BayesNet({'A': [], 'B': 'A'}).fit(ROWS, pseudo_count=1)
    assert net.P('A=y') == pytest.approx((3 + 1) / (5 + 2))
    assert net.P('B=hi | A=y') == pytest.approx((2 + 1) / (3 + 2))


@pytest.mark.filterwarnings('ignore:.*never appear in the data')
def test_unseen_parent_combination_is_uniform():
    net = BayesNet({'A': {'states': ['x', 'y', 'z']}, 'B': {'parents': 'A', 'states': ['hi', 'lo', 'mid']}})
    net.fit(ROWS)
    np.testing.assert_allclose(net.values('B')[:, 2], [1 / 3] * 3)
    assert net.P('A=z') == 0.0


def test_declared_states_keep_their_order_and_reject_others():
    net = BayesNet({'A': {'states': ['y', 'x']}, 'B': {'parents': 'A', 'states': ['lo', 'hi']}}).fit(ROWS)
    assert net.states['A'] == ['y', 'x']
    np.testing.assert_allclose(net.values('A')[:, 0], [3 / 5, 2 / 5])
    with pytest.raises(ValueError, match="'z' is not a state of A"):
        BayesNet({'A': {'states': ['x', 'y']}}).fit([{'A': 'z'}])


def test_int_states_sort_numerically():
    net = BayesNet({'C': []}).fit([{'C': 10}, {'C': 2}, {'C': np.int64(2)}])
    assert net.states['C'] == [2, 10]
    assert net.P('C=2') == pytest.approx(2 / 3)


def test_fit_returns_net_and_replaces_given_cpts():
    net = BayesNet({'A': {'states': ['x', 'y'], 'cpt': [0.5, 0.5]}})
    assert net.fit([{'A': 'x'}]) is net
    assert net.P('A=x') == 1.0


def test_dataframe_and_extra_columns():
    df = oracle().pd.DataFrame(ROWS).assign(Unused=range(5))
    assert BayesNet({'A': [], 'B': 'A'}).fit(df).P('B=hi | A=y') == pytest.approx(2 / 3)


@pytest.mark.parametrize('rows, match', [
    ([], 'no rows'),
    ([{'A': 'x'}], "states"),                       # B is never observed: hidden, needs states
    ([{'A': 'x', 'B': None}], "states"),
    ([{'A': 'x', 'B': float('nan')}], "states"),
    ([{'A': 'x', 'B': 1}, {'A': 'x', 'B': 'one'}], 'mixes'),
    ([{'A': 'x', 'B': 1.5}], 'str or an int'),
    ([{'A': 'x', 'B': True}], 'str or an int'),
])
def test_bad_data(rows, match):
    with pytest.raises(ValueError, match=match):
        BayesNet({'A': [], 'B': 'A'}).fit(rows)


def test_negative_pseudo_count():
    with pytest.raises(ValueError, match='pseudo_count'):
        BayesNet({'A': []}).fit([{'A': 1}], pseudo_count=-1)


# Against pgmpy, on data sampled from random networks.

def sample(rng, specs, names, n):
    cards = {v: len(s['values']) for v, s in specs.items()}
    rows = []
    for _ in range(n):
        row = {}
        for v in names:  # topological order
            parents = specs[v]['parents']
            col = 0
            for p in parents:
                col = col * cards[p] + row[p]
            probs = np.asarray(specs[v]['values'])[:, col]
            row[v] = int(rng.choice(cards[v], p=probs / probs.sum()))
        rows.append(row)
    return rows


@pytest.mark.filterwarnings('ignore:.*never appear in the data')
@pytest.mark.parametrize('seed', range(40))
@pytest.mark.parametrize('alpha', [0, 1, 0.5])
def test_matches_pgmpy(seed, alpha):
    o = oracle()
    pd, DiscreteBayesianNetwork = o.pd, o.DiscreteBayesianNetwork
    MaximumLikelihoodEstimator, BayesianEstimator = o.MaximumLikelihoodEstimator, o.BayesianEstimator
    rng = np.random.default_rng(40000 + seed)
    specs, names, cards = random_specs(rng, n_min=2, n_max=5)
    rows = sample(rng, specs, names, int(rng.integers(5, 60)))
    states = {v: list(range(cards[v])) for v in names}
    ours = BayesNet({v: {'parents': s['parents'], 'states': states[v]} for v, s in specs.items()})
    ours.fit(rows, pseudo_count=alpha)
    model = DiscreteBayesianNetwork([(p, v) for v, s in specs.items() for p in s['parents']])
    model.add_nodes_from(names)
    df = pd.DataFrame(rows)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for v in names:
            if alpha == 0:
                cpd = MaximumLikelihoodEstimator(model, df, state_names=states).estimate_cpd(v)
            else:
                est = BayesianEstimator(model, df, state_names=states)
                cols = int(np.prod([cards[p] for p in specs[v]['parents']])) if specs[v]['parents'] else 1
                cpd = est.estimate_cpd(v, prior_type='dirichlet', pseudo_counts=np.full((cards[v], cols), alpha))
            assert ours.parents[v] == list(cpd.variables[1:])
            np.testing.assert_allclose(ours.values(v), cpd.get_values(), atol=1e-12)


@pytest.mark.filterwarnings('ignore:.*never appear in the data')
@pytest.mark.parametrize('seed', range(20))
def test_inferred_states_match_pgmpy(seed):
    o = oracle()
    pd, DiscreteBayesianNetwork, MaximumLikelihoodEstimator = o.pd, o.DiscreteBayesianNetwork, o.MaximumLikelihoodEstimator
    rng = np.random.default_rng(41000 + seed)
    specs, names, _ = random_specs(rng, n_min=2, n_max=4)
    words = ['pear', 'apple', 'fig', 'kiwi', 'date']
    rows = [{v: words[x] for v, x in r.items()} for r in sample(rng, specs, names, 40)]
    ours = BayesNet({v: s['parents'] for v, s in specs.items()}).fit(rows)
    model = DiscreteBayesianNetwork([(p, v) for v, s in specs.items() for p in s['parents']])
    model.add_nodes_from(names)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for v in names:
            cpd = MaximumLikelihoodEstimator(model, pd.DataFrame(rows)).estimate_cpd(v)
            assert ours.states[v] == list(cpd.state_names[v])
            np.testing.assert_allclose(ours.values(v), cpd.get_values(), atol=1e-12)


def test_warns_about_parent_combinations_never_seen():
    import warnings
    rows = [{'A': 'x', 'B': 'u', 'C': 0}, {'A': 'x', 'B': 'v', 'C': 1}, {'A': 'y', 'B': 'u', 'C': 0}]
    structure = {'A': {'states': ['x', 'y', 'z']}, 'B': 'A', 'C': ['A', 'B']}
    with pytest.warns(UserWarning) as caught:
        BayesNet(structure).fit(rows)
    messages = [str(w.message) for w in caught]
    assert len(messages) == 2
    assert "'B'" in messages[0] and '1 of 3' in messages[0] and 'A=z' in messages[0]
    assert "'C'" in messages[1] and '3 of 6' in messages[1] and 'A=x, B=u' not in messages[1]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        BayesNet(structure).fit(rows, pseudo_count=1)                        # the prior decides: no warning
        BayesNet({'A': [], 'B': 'A'}).fit([{'A': 'x', 'B': 'u'}, {'A': 'y', 'B': 'v'}])   # everything seen
