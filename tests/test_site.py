"""The website's example models and the playground's Python bridge."""
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest
from conftest import oracle

from bayesq import BayesNet

ROOT = pathlib.Path(__file__).parent.parent
MODELS = ROOT / 'site' / 'models'
sys.path.insert(0, str(ROOT / 'site'))
import playground  # noqa: E402


def model(name):
    return BayesNet.read_bn(MODELS / f'{name}.bn')


def example(filename):
    spec = importlib.util.spec_from_file_location('example', ROOT / 'examples' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.net


def same(a, b, atol=1e-9):
    assert a.variables == b.variables and a.states == b.states and a.parents == b.parents
    for v in a.variables:
        np.testing.assert_allclose(a.values(v), b.values(v), atol=atol, rtol=0)


@pytest.mark.parametrize('path', sorted(MODELS.glob('*.bn')), ids=lambda p: p.name)
def test_every_model_reads(path):
    BayesNet.read_bn(path)


def test_sprinkler_is_the_example():
    assert (MODELS / 'sprinkler.bn').read_text() == (ROOT / 'examples' / 'sprinkler.bn').read_text()


def test_flaky_ci_is_the_example():
    same(model('flaky_ci'), example('05_flaky_ci.py'))


def test_asia_is_the_published_network():
    path = next(p for p in oracle().bundled_bif if 'asia' in str(p))
    reference = BayesNet.read_bif(path)
    ours = model('asia')
    assert sorted(ours.variables) == sorted(reference.variables)
    for v in ours.variables:
        assert ours.states[v] == reference.states[v] and ours.parents[v] == reference.parents[v]
        np.testing.assert_allclose(ours.values(v), reference.values(v), atol=0)


def test_monty_hall_switching_wins_two_in_three():
    net = model('monty_hall')
    assert net.P('Prize=C | Pick=A, Opens=B') == pytest.approx(2 / 3)
    assert net.P('Prize=A | Pick=A, Opens=B') == pytest.approx(1 / 3)


def test_kidney_stones_is_simpsons_paradox():
    net = model('kidney_stones')
    assert net.P('Recovered=yes | Treatment=B') > net.P('Recovered=yes | Treatment=A')
    assert net.P('Recovered=yes | do(Treatment=A)') > net.P('Recovered=yes | do(Treatment=B)')
    # The counts: 273 of 350 recovered with A, 289 of 350 with B.
    assert net.P('Recovered=yes | Treatment=A') == pytest.approx(273 / 350)
    assert net.P('Recovered=yes | Treatment=B') == pytest.approx(289 / 350)


def test_medical_test_base_rate():
    net = model('medical_test')
    # Bayes' rule by hand: 0.01 * 0.9 / (0.01 * 0.9 + 0.99 * 0.09).
    assert net.P('Disease=yes | Test=positive') == pytest.approx(0.009 / (0.009 + 0.0891))


# The bridge

def call(fn, *args):
    return json.loads(fn(*[json.dumps(a) for a in args]))


@pytest.fixture
def sprinkler():
    return call(playground.load, (MODELS / 'sprinkler.bn').read_text())['ok']


def test_load_describes_the_network(sprinkler):
    assert sprinkler == {'variables': ['Rain', 'Sprinkler', 'GrassWet'],
                         'states': {'Rain': ['no', 'yes'], 'Sprinkler': ['off', 'on'], 'GrassWet': ['dry', 'wet']},
                         'parents': {'Rain': [], 'Sprinkler': ['Rain'], 'GrassWet': ['Rain', 'Sprinkler']}}


def test_load_error_has_the_line():
    assert call(playground.load, 'Rain: no, yes\nP(Rain=yes) = 2\n')['error'].startswith('line 2')


def test_beliefs_match_the_library(sprinkler):
    net = model('sprinkler')
    got = call(playground.beliefs, {'GrassWet': 1}, {})['ok']
    assert got['GrassWet'] == [0.0, 1.0]
    np.testing.assert_allclose(got['Rain'], net.predict_proba('Rain', {'GrassWet': 'wet'}).values)
    got = call(playground.beliefs, {}, {'Sprinkler': 1})['ok']
    assert got['Sprinkler'] == [0.0, 1.0]
    np.testing.assert_allclose(got['GrassWet'], net.predict_proba('GrassWet', do={'Sprinkler': 'on'}).values)
    np.testing.assert_allclose(got['Rain'], net.predict_proba('Rain').values)  # doing doesn't move the cause


def test_beliefs_impossible_evidence(sprinkler):
    assert 'impossible' in call(playground.beliefs, {'Rain': 0, 'Sprinkler': 0, 'GrassWet': 1}, {})['error']


def test_int_states_by_index():
    call(playground.load, 'Dice: 1, 2, 3\nEven: no, yes\nP(Dice) = 0.5, 0.3, 0.2\n'
         'P(Even=yes | Dice=1) = 0\nP(Even=yes | Dice=2) = 1\nP(Even=yes | Dice=3) = 0\n')
    got = call(playground.beliefs, {'Even': 1}, {})['ok']
    assert got['Dice'] == pytest.approx([0, 1, 0])
    assert call(playground.beliefs, {'Dice': 3}, {})['error']


def test_explain_rank_sensitivity_path_ask(sprinkler):
    net = model('sprinkler')
    ex = call(playground.explain, 'Rain', 1, {'GrassWet': 1, 'Sprinkler': 1}, {})['ok']
    ref = net.explain('Rain=yes', {'GrassWet': 'wet', 'Sprinkler': 'on'})
    assert ex['posterior'] == pytest.approx(ref.posterior) and ex['total'] == pytest.approx(ref.total_bits) and ex['unit'] == 'bits'
    assert dict(ex['contributions']) == pytest.approx({f'{k}={v}': b for k, b, v in
                                                       [(k, b, {'GrassWet': 'wet', 'Sprinkler': 'on'}[k])
                                                        for k, b in ref.contributions.items()]})
    assert call(playground.rank, 'Rain', {'GrassWet': 1}, {})['ok'] == \
        [[v, pytest.approx(b)] for v, b in net.rank_observations('Rain', {'GrassWet': 'wet'})]
    sens = call(playground.sensitivity, 'Rain', 1, {'GrassWet': 1}, {})['ok']
    assert sens == [[n, pytest.approx(v)] for n, v in net.sensitivity('Rain=yes | GrassWet=wet')[:playground.TOP_PARAMETERS]]
    assert call(playground.sensitivity, 'Rain', 1, {}, {'Sprinkler': 1})['ok'] == \
        [[n, pytest.approx(v)] for n, v in net.sensitivity('Rain=yes | do(Sprinkler=on)')]
    assert call(playground.active_path, 'Rain', 'Sprinkler', ['GrassWet'])['ok'] == ['Rain', 'Sprinkler']
    assert call(playground.ask, 'Rain=yes | GrassWet=wet')['ok'] == pytest.approx(net.P('Rain=yes | GrassWet=wet'))
    assert call(playground.ask, 'Rain, Sprinkler')['ok'][0][0] == 'no, off'
    # Wet grass with the sprinkler off: rain is certain, so the shares are in probability.
    sure = call(playground.explain, 'Rain', 1, {'GrassWet': 1, 'Sprinkler': 0}, {})['ok']   # P = 1: in probability
    assert sure['unit'] == 'probability' and sum(v for _, v in sure['contributions']) == pytest.approx(sure['total'])


def test_bif_to_bn():
    bif = 'network t { }\nvariable R { type discrete [ 2 ] { no, yes }; }\nprobability ( R ) { table 0.8, 0.2; }\n'
    text = call(playground.bif_to_bn, bif)['ok']
    assert BayesNet.parse_bn(text).P('R=yes') == pytest.approx(0.2)


def test_run(sprinkler):
    assert playground.run('x = 2\nx + 1') == '3\n'
    assert playground.run('print(net.variables)') == "['Rain', 'Sprinkler', 'GrassWet']\n"
    assert playground.run('net.P("Rain=yes")') == '0.2\n'
    out = playground.run('1 / 0')
    assert out.startswith('Traceback') and 'ZeroDivisionError' in out and 'playground.py' not in out


# Every answer stated on site/use-cases.html

def test_use_case_ci():
    net, seen = model('flaky_ci'), {'TestFailed': 'yes'}
    assert round(4 * net.P('CodeBroken=yes | TestFailed=yes')) == 3                # "about 3 times in 4"
    checks = ['PassesOnRetry', 'FailsLocally', 'OtherJobsFailing', 'FlakedBefore', 'DiffTouchesCode']
    ranked = net.rank_observations('CodeBroken', seen, candidates=checks)
    assert [v for v, _ in ranked[:2]] == ['FailsLocally', 'PassesOnRetry']          # "run locally; retrying is almost as good"
    assert ranked[1][1] > 0.9 * ranked[0][1] > ranked[2][1]
    seen = {**seen, 'PassesOnRetry': 'yes', 'FlakedBefore': 'yes'}
    assert net.predict(['CodeBroken', 'FlakyTest', 'RunnerUnhealthy'], seen) == \
        {'CodeBroken': 'no', 'FlakyTest': 'yes', 'RunnerUnhealthy': 'no'}          # "a flaky test, not your code"
    contributions = net.explain('FlakyTest=yes', seen).contributions
    assert max(contributions, key=contributions.get) == 'FlakedBefore'              # "mostly that it has flaked before"
    assert contributions['FlakedBefore'] > sum(v for k, v in contributions.items() if k != 'FlakedBefore')


def test_use_case_medical():
    net = model('medical_test')
    assert net.P('Disease=yes | Test=positive') < 0.1                               # "fewer than 1 in 10"
    assert net.P('Disease=yes | Test=positive, SecondTest=positive') == pytest.approx(0.5, abs=0.01)   # "a coin flip"
    assert net.sensitivity('Disease=yes | Test=positive')[0][0].startswith('P(Disease=')               # "how rare it is"


def test_use_case_simpson():
    net = model('kidney_stones')
    assert round(100 * net.P('Recovered=yes | Treatment=B')) == 83
    assert round(100 * net.P('Recovered=yes | Treatment=A')) == 78
    assert net.P('Recovered=yes | do(Treatment=A)') > net.P('Recovered=yes | do(Treatment=B)')
    assert round(4 * net.P('Size=large | Treatment=A')) == 3                        # "3 in 4 A patients"
    assert round(4 * net.P('Size=large | Treatment=B')) == 1                        # "1 in 4 B patients"


def test_use_case_monty_hall():
    net = model('monty_hall')
    d = net.P('Prize | Pick=A, Opens=B')
    assert d['C'] == pytest.approx(2 / 3) and d['A'] == pytest.approx(1 / 3)        # "C wins 2 times in 3"
    assert net.d_separated('Prize', 'Pick')
    assert net.active_path('Prize', 'Pick', given='Opens') == ['Prize', 'Opens', 'Pick']


def test_use_case_clinic():
    net, seen = model('asia'), {'dysp': 'yes'}
    probs = {v: net.P(f'{v}=yes | dysp=yes') for v in ['bronc', 'lung', 'tub']}
    assert max(probs, key=probs.get) == 'bronc' and probs['bronc'] > 0.5            # "bronchitis"
    assert round(10 * probs['lung']) == 1                                           # "about 1 in 10"
    ranked = net.rank_observations('lung', seen, candidates=['xray', 'smoke'])
    assert ranked[0][0] == 'xray' and ranked[0][1] > 5 * ranked[1][1]               # "the X-ray tells far more"
    top = [name for name, _ in net.sensitivity('lung=yes | dysp=yes')[:3]]
    assert {'P(lung=yes | smoke=yes)', 'P(lung=yes | smoke=no)'} <= set(top)        # "lung-cancer risk of (non-)smokers"


def test_use_case_weather():
    from bayesq import DynamicBayesNet
    dbn = DynamicBayesNet(
        transition={'Rain': {'states': ['no', 'yes'], 'parents': 'Rain[t-1]', 'cpt': {'no': {'yes': 0.3}, 'yes': {'yes': 0.7}}},
                    'Umbrella': {'states': ['no', 'yes'], 'parents': 'Rain', 'cpt': {'no': {'yes': 0.2}, 'yes': {'yes': 0.9}}}},
        initial={'Rain': {'cpt': {'yes': 0.5}}})
    days = [{'Umbrella': 'yes'}, {'Umbrella': 'yes'}]
    assert round(100 * dbn.filter('Rain', days)[-1]['yes']) == 88                   # "very likely: 88%"
    assert round(100 * dbn.forecast('Rain', days, 1)[0]['yes']) == 65               # "probably: 65%"


def test_alarm_has_37_variables():
    path = next(p for p in oracle().bundled_bif if 'alarm' in str(p))
    assert len(BayesNet.read_bif(path).variables) == 37
