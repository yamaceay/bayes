"""SEMANTICS.md §2: the same inputs give the same outputs as pgmpy.

pgmpy is a test-only dependency: it is the reference implementation the
engine replaced, so results, attributes and printed tables must match it.
"""
import warnings

import numpy as np
import pytest
from conftest import random_query, random_specs

from bayesq import BayesModel

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    from pgmpy.models import DiscreteBayesianNetwork
    from pgmpy.utils import get_example_model


def to_pgmpy(specs):
    cards = {s['variable']: len(s['values']) for s in specs}
    edges = [(p, s['variable']) for s in specs for p in s.get('evidences', [])]
    model = DiscreteBayesianNetwork(edges)
    model.add_nodes_from(cards)
    for s in specs:
        parents = s.get('evidences', [])
        model.add_cpds(TabularCPD(s['variable'], cards[s['variable']], s['values'],
                                  evidence=parents or None,
                                  evidence_card=[cards[p] for p in parents] or None))
    return VariableElimination(model)


def from_pgmpy(model):
    """A bnlearn model as bayesq specs; states become their indices."""
    specs = []
    for cpd in model.get_cpds():
        spec = {'variable': cpd.variable, 'values': cpd.get_values().tolist()}
        if len(cpd.variables) > 1:
            spec['evidences'] = list(cpd.variables[1:])
        specs.append(spec)
    return specs


def pgmpy_query(engine, q, ev):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return engine.query(q, evidence=ev or None, show_progress=False)


@pytest.mark.parametrize('seed', range(150))
def test_random_networks_match_pgmpy(seed):
    rng = np.random.default_rng(5000 + seed)
    specs, names, cards = random_specs(rng)
    ours, theirs = BayesModel.given(specs), to_pgmpy(specs)
    for _ in range(4):
        q, ev, _ = random_query(rng, names, cards)
        a = ours.when(q, ev).then().cpd
        b = pgmpy_query(theirs, q, ev)
        assert a.variables == list(b.variables)
        assert list(a.cardinality) == list(b.cardinality)
        assert a.state_names == {v: list(s) for v, s in b.state_names.items()}
        np.testing.assert_allclose(a.values, b.values, atol=1e-10)
        assert str(a) == str(b)


@pytest.mark.parametrize('name', ['asia', 'cancer', 'earthquake', 'sachs', 'survey',
                                  'alarm', 'child', 'insurance'])
def test_bnlearn_networks_match_pgmpy(name):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        reference = get_example_model(name)
    specs = from_pgmpy(reference)
    cards = {s['variable']: len(s['values']) for s in specs}
    names = sorted(cards)
    ours, theirs = BayesModel.given(specs), to_pgmpy(specs)
    rng = np.random.default_rng(len(name))
    checked = 0
    while checked < 15:
        q, ev, _ = random_query(rng, names, cards, max_query=2, max_evidence=4)
        b = pgmpy_query(theirs, q, ev)
        if not np.isfinite(b.values).all() or b.values.sum() == 0:
            continue
        try:
            a = ours.when(q, ev).then().cpd
        except ValueError:
            continue  # impossible evidence: pgmpy 1.x answers anyway (see SEMANTICS.md §2)
        np.testing.assert_allclose(a.values, b.values, atol=1e-9)
        assert str(a) == str(b)
        checked += 1


def test_examples_print_like_pgmpy():
    specs = [
        {'variable': 'C', 'values': [[0.5], [0.5]]},
        {'variable': 'S', 'values': [[0.5, 0.9], [0.5, 0.1]], 'evidences': ['C']},
        {'variable': 'R', 'values': [[0.8, 0.2], [0.2, 0.8]], 'evidences': ['C']},
        {'variable': 'W', 'values': [[1.0, 0.1, 0.1, 0.01], [0.0, 0.9, 0.9, 0.99]],
         'evidences': ['S', 'R']},
    ]
    ours, theirs = BayesModel.given(specs), to_pgmpy(specs)
    for q, ev in [(['S', 'C'], {'W': 1}), (['S'], {'W': 1, 'R': 1}), (['W'], {})]:
        assert str(ours.when(q, ev).then().cpd) == str(pgmpy_query(theirs, q, ev))


def test_tolerance_matches_pgmpy():
    specs = [{'variable': 'A', 'values': [[0.4], [0.595]]}]
    np.testing.assert_allclose(BayesModel.given(specs).when('A').then().cpd.values,
                               pgmpy_query(to_pgmpy(specs), ['A'], {}).values)
