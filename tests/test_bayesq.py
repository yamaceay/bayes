"""Regression tests: one per bug in the review, plus the known-good answers."""
import subprocess
import sys

import pytest

from bayesq import BayesModel

SPRINKLER = [
    {'variable': 'Rain', 'values': [[0.8], [0.2]]},
    {'variable': 'Sprinkler', 'values': [[0.99, 0.6], [0.01, 0.4]], 'evidences': ['Rain']},
    {'variable': 'GrassWet', 'values': [[0.9, 0.1, 0.1, 0.01], [0.1, 0.9, 0.9, 0.99]],
     'evidences': ['Rain', 'Sprinkler']},
]


@pytest.fixture
def model():
    return BayesModel.given(SPRINKLER)


def p(result, state):
    return result.cpd.get_value(**{result.variables[0]: state})


# Known-good answers, checked by hand.

def test_grass_wet_given_rain(model):
    assert p(model.when(['GrassWet'], {'Rain': 1}).then(), 1) == pytest.approx(0.936)


def test_rain_given_grass_wet(model):
    assert p(model.when(['Rain'], {'GrassWet': 1}).then(), 1) == pytest.approx(0.6842, abs=1e-4)


def test_alarm_evidential_reasoning():
    m = BayesModel.given([
        {'variable': 'B', 'values': [[0.99], [0.01]]},
        {'variable': 'E', 'values': [[0.999999], [0.000001]]},
        {'variable': 'R', 'values': [[1, 0], [0, 1]], 'evidences': ['E']},
        {'variable': 'A', 'values': [[0.999, 0.59, 0.05, 0.02], [0.001, 0.41, 0.95, 0.98]],
         'evidences': ['B', 'E']},
    ])
    assert p(m.when(['A'], {'R': 1}).then(), 1) == pytest.approx(0.4157, abs=1e-4)


def test_query_without_evidence(model):
    assert p(model.when('Rain').then(), 1) == pytest.approx(0.2)


def test_str_uses_bayes_notation(model):
    assert str(model.when(['GrassWet'], {'Rain': 1}).then()).startswith('P(GrassWet | Rain=1)')


# Bug 2: every result was the same object.

def test_results_are_independent(model):
    a = model.when(['GrassWet'], {'Rain': 1}).then()
    b = model.when(['Rain'], {'GrassWet': 1}).then()
    assert a is not b
    assert a.variables == ['GrassWet'] and a.evidences == {'Rain': 1}
    assert p(a, 1) == pytest.approx(0.936)


def test_query_can_be_reused(model):
    q = model.when(['GrassWet'], {'Rain': 1})
    model.when(['Rain']).then()
    assert p(q.then(), 1) == pytest.approx(0.936)


# Bug 3: the README example had a row-major CPT. Its fixed form must build.

def test_readme_example_builds():
    m = BayesModel.given([
        {'variable': 'Rain', 'values': [[0.8], [0.2]]},
        {'variable': 'Sprinkler', 'values': [[0.99, 0.6], [0.01, 0.4]], 'evidences': ['Rain']},
        {'variable': 'GrassWet', 'values': [[0.9, 0.1, 0.1, 0.01], [0.1, 0.9, 0.9, 0.99]],
         'evidences': ['Rain', 'Sprinkler']},
    ])
    assert p(m.when(['GrassWet'], {'Rain': 1}).then(), 1) == pytest.approx(0.936)


def test_columns_not_summing_to_one_explained():
    with pytest.raises(ValueError, match='column'):
        BayesModel.given([
            {'variable': 'Rain', 'values': [[0.8], [0.2]]},
            {'variable': 'Sprinkler', 'values': [[0.99, 0.01], [0.6, 0.4]], 'evidences': ['Rain']},
        ])


# Bug 4: order of definitions mattered.

def test_any_definition_order():
    m = BayesModel.given(list(reversed(SPRINKLER)))
    assert p(m.when(['GrassWet'], {'Rain': 1}).then(), 1) == pytest.approx(0.936)


def test_undefined_parent():
    with pytest.raises(ValueError, match="'Cloudy', which is not defined"):
        BayesModel.given([{'variable': 'Rain', 'values': [[0.5, 0.5], [0.5, 0.5]],
                           'evidences': ['Cloudy']}])


def test_duplicate_variable():
    with pytest.raises(ValueError, match='defined twice'):
        BayesModel.given([SPRINKLER[0], SPRINKLER[0]])


# Bug 5: a node with no edges was dropped.

def test_isolated_node():
    m = BayesModel.given([{'variable': 'X', 'values': [[0.3], [0.7]]}])
    assert p(m.when('X').then(), 1) == pytest.approx(0.7)


def test_isolated_node_beside_network():
    m = BayesModel.given([*SPRINKLER, {'variable': 'Coin', 'values': [[0.5], [0.5]]}])
    assert p(m.when(['Coin'], {'GrassWet': 1}).then(), 1) == pytest.approx(0.5)


# Bug 6: evidence as a list crashed with KeyError: None.

def test_evidence_without_values_rejected(model):
    with pytest.raises(TypeError, match='observed state'):
        model.when(['GrassWet'], ['Rain'])


# Bug 7: then() without when() returned a meaningless result.

def test_then_without_when(model):
    with pytest.raises(TypeError, match='when'):
        model.then()


def test_then_without_when_after_a_query(model):
    model.when(['Rain']).then()
    with pytest.raises(TypeError, match='when'):
        model.then()


# Bug 8: typos gave library errors.

def test_unknown_query_variable(model):
    with pytest.raises(ValueError, match="unknown variable 'Grasswet'"):
        model.when(['Grasswet'])


def test_unknown_evidence_variable(model):
    with pytest.raises(ValueError, match="unknown variable 'rain'"):
        model.when(['GrassWet'], {'rain': 1})


# Bug 9: cycles were not reported as cycles.

def test_cycle_reported():
    with pytest.raises(ValueError, match='cycle: A -> B -> A|cycle: B -> A -> B'):
        BayesModel.given([
            {'variable': 'A', 'values': [[0.5, 0.5], [0.5, 0.5]], 'evidences': ['B']},
            {'variable': 'B', 'values': [[0.5, 0.5], [0.5, 0.5]], 'evidences': ['A']},
        ])


def test_self_loop_reported():
    with pytest.raises(ValueError, match='cycle: A -> A'):
        BayesModel.given([{'variable': 'A', 'values': [[0.5, 0.5], [0.5, 0.5]],
                           'evidences': ['A']}])


# Bug 10: impossible evidence gave NaN (and on pgmpy 1.x, a wrong answer).

def test_impossible_evidence():
    m = BayesModel.given([
        {'variable': 'R', 'values': [[1.0], [0.0]]},
        {'variable': 'W', 'values': [[0.9, 0.1], [0.1, 0.9]], 'evidences': ['R']},
    ])
    with pytest.raises(ValueError, match='impossible'):
        m.when(['W'], {'R': 1}).then()


# Bug 11: out-of-range states.

def test_out_of_range_state(model):
    with pytest.raises(ValueError, match=r'Rain=5 is not a state of Rain; its states are \[0, 1\]'):
        model.when(['GrassWet'], {'Rain': 5})


# Other checks on when().

def test_query_variable_also_evidence(model):
    with pytest.raises(ValueError, match='also evidence'):
        model.when(['Rain'], {'Rain': 1})


def test_empty_query(model):
    with pytest.raises(ValueError, match='at least one'):
        model.when([])


# Importing the library must not change the host program's warning filters.

def test_import_leaves_warning_filters_alone():
    code = ("import warnings, numpy; before = list(warnings.filters); import bayesq; "
            "assert warnings.filters == before")
    subprocess.run([sys.executable, '-c', code], check=True)
