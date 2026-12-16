"""Regression tests: one per bug in the original review, plus known-good answers."""
import subprocess
import sys

import pytest

from bayesq import BayesNet

SPRINKLER = {
    'Rain': {'values': [[0.8], [0.2]]},
    'Sprinkler': {'parents': ['Rain'], 'values': [[0.99, 0.6], [0.01, 0.4]]},
    'GrassWet': {'parents': ['Rain', 'Sprinkler'], 'values': [[0.9, 0.1, 0.1, 0.01], [0.1, 0.9, 0.9, 0.99]]},
}


@pytest.fixture
def net():
    return BayesNet(SPRINKLER)


# Known-good answers, checked by hand.

def test_grass_wet_given_rain(net):
    assert net.predict_proba('GrassWet', {'Rain': 1})[1] == pytest.approx(0.936)


def test_rain_given_grass_wet(net):
    assert net.predict_proba('Rain', {'GrassWet': 1})[1] == pytest.approx(0.6842, abs=1e-4)


def test_alarm_evidential_reasoning():
    net = BayesNet({
        'B': {'values': [[0.99], [0.01]]},
        'E': {'values': [[0.999999], [0.000001]]},
        'R': {'parents': 'E', 'values': [[1, 0], [0, 1]]},
        'A': {'parents': ['B', 'E'], 'values': [[0.999, 0.59, 0.05, 0.02], [0.001, 0.41, 0.95, 0.98]]},
    })
    assert net.P('A=1 | R=1') == pytest.approx(0.4157, abs=1e-4)


def test_query_without_evidence(net):
    assert net.predict_proba('Rain')[1] == pytest.approx(0.2)


def test_repr_uses_bayes_notation(net):
    assert 'P(GrassWet | Rain=1)' in repr(net.predict_proba('GrassWet', {'Rain': 1}))


# Bug 2 (results shared one object) and bug 7 (then() without when()):
# queries are now single stateless calls.

def test_results_are_independent(net):
    a = net.predict_proba('GrassWet', {'Rain': 1})
    b = net.predict_proba('Rain', {'GrassWet': 1})
    assert a is not b
    assert a.variables == ['GrassWet']
    assert a[1] == pytest.approx(0.936)


# Bug 3: the README example had a row-major CPT.

def test_columns_not_summing_to_one_explained():
    with pytest.raises(ValueError, match='column'):
        BayesNet({'Rain': {'values': [[0.8], [0.2]]},
                  'Sprinkler': {'parents': 'Rain', 'values': [[0.99, 0.01], [0.6, 0.4]]}})


# Bug 4: order of definitions mattered.

def test_any_definition_order():
    net = BayesNet(dict(reversed(list(SPRINKLER.items()))))
    assert net.P('GrassWet=1 | Rain=1') == pytest.approx(0.936)


def test_undefined_parent():
    with pytest.raises(ValueError, match="'Cloudy', which is not defined"):
        BayesNet({'Rain': {'parents': ['Cloudy'], 'values': [[0.5, 0.5], [0.5, 0.5]]}})


# Bug 5: a node with no edges was dropped.

def test_isolated_node():
    assert BayesNet({'X': {'values': [[0.3], [0.7]]}}).P('X=1') == pytest.approx(0.7)


def test_isolated_node_beside_network():
    net = BayesNet({**SPRINKLER, 'Coin': {'values': [[0.5], [0.5]]}})
    assert net.P('Coin=1 | GrassWet=1') == pytest.approx(0.5)


# Bug 6: evidence as a list crashed with KeyError: None.

def test_evidence_without_values_rejected(net):
    with pytest.raises(TypeError, match='observed state'):
        net.predict_proba('GrassWet', 'Rain')


# Bug 8: typos gave library errors.

def test_unknown_query_variable(net):
    with pytest.raises(ValueError, match="unknown variable 'Grasswet'"):
        net.predict_proba('Grasswet')


def test_unknown_evidence_variable(net):
    with pytest.raises(ValueError, match="unknown variable 'rain'"):
        net.predict_proba('GrassWet', {'rain': 1})


def test_unknown_spec_key():
    with pytest.raises(ValueError, match="unknown key 'evidences'"):
        BayesNet({'A': {'values': [[1.0]]}, 'B': {'evidences': ['A'], 'values': [[1.0]]}})


# Bug 9: cycles were not reported as cycles.

def test_cycle_reported():
    with pytest.raises(ValueError, match='cycle: A -> B -> A|cycle: B -> A -> B'):
        BayesNet({'A': {'parents': 'B', 'values': [[0.5, 0.5], [0.5, 0.5]]},
                  'B': {'parents': 'A', 'values': [[0.5, 0.5], [0.5, 0.5]]}})


def test_self_loop_reported():
    with pytest.raises(ValueError, match='cycle: A -> A'):
        BayesNet({'A': {'parents': 'A', 'values': [[0.5, 0.5], [0.5, 0.5]]}})


# Bug 10: impossible evidence gave NaN (and on pgmpy 1.x, a wrong answer).

def test_impossible_evidence():
    net = BayesNet({'R': {'values': [[1.0], [0.0]]},
                    'W': {'parents': 'R', 'values': [[0.9, 0.1], [0.1, 0.9]]}})
    with pytest.raises(ValueError, match='impossible'):
        net.predict_proba('W', {'R': 1})


# Bug 11: out-of-range states.

def test_out_of_range_state(net):
    with pytest.raises(ValueError, match=r'Rain=5 is not a state of Rain; its states are \[0, 1\]'):
        net.predict_proba('GrassWet', {'Rain': 5})


# Other argument checks.

def test_query_variable_also_evidence(net):
    with pytest.raises(ValueError, match='also evidence'):
        net.predict_proba('Rain', {'Rain': 1})


def test_empty_query(net):
    with pytest.raises(ValueError, match='at least one'):
        net.predict_proba([])


def test_query_twice(net):
    with pytest.raises(ValueError, match='twice'):
        net.predict_proba(['Rain', 'Rain'])


def test_none_evidence_is_unobserved(net):
    assert net.predict_proba('Rain', {'GrassWet': None}).values.tolist() == \
        net.predict_proba('Rain').values.tolist()
    assert net.predict_proba('Rain', {'GrassWet': float('nan')})[1] == pytest.approx(0.2)


def test_query_before_cpts_are_known():
    net = BayesNet({'A': [], 'B': 'A'})
    with pytest.raises(ValueError, match='fit'):
        net.predict_proba('B')


# Importing the library must not change the host program's warning filters.

def test_import_leaves_warning_filters_alone():
    code = ("import warnings, numpy; before = list(warnings.filters); import bayesq; "
            "assert warnings.filters == before")
    subprocess.run([sys.executable, '-c', code], check=True)
