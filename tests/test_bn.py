"""SEMANTICS.md §12: the .bn text format."""
import numpy as np
import pytest
from conftest import oracle, random_specs

from bayesq import BayesNet

WATER_BN = """
# The sprinkler network
Rain: no, yes
Sprinkler: off, on
GrassWet: dry, wet

P(Rain=yes) = 0.2
P(Sprinkler=on | Rain=no) = 0.4
P(Sprinkler | Rain=yes) = 0.99, 0.01      # a whole column
P(GrassWet=wet | Rain=no, Sprinkler=off) = 0
P(GrassWet=wet | Rain=no, Sprinkler=on) = 0.9
P(GrassWet=wet | Sprinkler=off, Rain=yes) = 0.8   # conditions in any order
P(GrassWet | Rain=yes, Sprinkler=on) = 1/100, 99/100
"""

WATER_DICT = {
    'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
    'Sprinkler': {'states': ['off', 'on'], 'parents': 'Rain', 'cpt': {'no': {'on': 0.4}, 'yes': {'on': 0.01}}},
    'GrassWet': {'states': ['dry', 'wet'], 'parents': ['Rain', 'Sprinkler'],
                 'cpt': {('no', 'off'): {'wet': 0.0}, ('no', 'on'): {'wet': 0.9},
                         ('yes', 'off'): {'wet': 0.8}, ('yes', 'on'): {'wet': 0.99}}},
}


def same_network(a, b):
    assert a.variables == b.variables
    assert a.states == b.states
    assert a.parents == b.parents
    for v in a.variables:
        assert np.array_equal(a.values(v), b.values(v)), v
    for v in a.variables:  # same state types too
        assert [type(s) for s in a.states[v]] == [type(s) for s in b.states[v]]


def test_hand_written_file_equals_dict():
    a, b = BayesNet.parse_bn(WATER_BN), BayesNet(WATER_DICT)
    assert a.variables == b.variables and a.states == b.states and a.parents == b.parents
    for v in a.variables:
        np.testing.assert_allclose(a.values(v), b.values(v), atol=1e-15)


def test_read_file(tmp_path):
    p = tmp_path / 'water.bn'
    p.write_text(WATER_BN)
    assert BayesNet.read_bn(p).P('Rain=yes | GrassWet=wet') == pytest.approx(BayesNet(WATER_DICT).P('Rain=yes | GrassWet=wet'))
    assert BayesNet.read_bn(str(p)).states == BayesNet(WATER_DICT).states


def test_int_and_quoted_states():
    net = BayesNet.parse_bn('''
Dice: 1, 2, 3
Label: "1", "two words", "a=b"
P(Dice) = 0.5, 0.3, 0.2
P(Label | Dice=1) = 1, 0, 0
P(Label | Dice=2) = 0, 1, 0
P(Label="two words" | Dice=3) = 0
P(Label="a=b" | Dice=3) = 1
''')
    assert net.states == {'Dice': [1, 2, 3], 'Label': ['1', 'two words', 'a=b']}
    assert net.predict_proba('Label', {'Dice': 2})['two words'] == 1.0
    assert net.P('Dice=3') == pytest.approx(0.2)
    assert net.predict_proba('Label', {'Dice': 3}).to_dict() == {'1': 0.0, 'two words': 0.0, 'a=b': 1.0}


def test_quoted_names():
    net = BayesNet.parse_bn('"Grass wet": no, yes\nP("Grass wet"=yes) = 0.3\n')
    assert net.variables == ['Grass wet']
    assert net.predict_proba('Grass wet')['yes'] == pytest.approx(0.3)


@pytest.mark.parametrize('seed', range(60))
def test_round_trip_random_networks(seed):
    rng = np.random.default_rng(70000 + seed)
    specs, names, cards = random_specs(rng)
    for v, s in specs.items():
        choice = rng.integers(3)
        if choice == 1:
            s['states'] = [f's{i}' for i in range(cards[v])]
        elif choice == 2:
            s['states'] = [int(x) for x in rng.choice(100, size=cards[v], replace=False)]
    net = BayesNet(specs)
    same_network(BayesNet.parse_bn(net.to_bn()), net)


def test_round_trip_awkward_tokens():
    net = BayesNet({
        'A b': {'states': ['1', '<5', '>=7.5', 'x,y', '#', 'p(q)'], 'cpt': [0.1, 0.2, 0.3, 0.15, 0.15, 0.1]},
        'C': {'states': [-1, 0, 7], 'parents': 'A b', 'values': np.full((3, 6), 1 / 3).tolist()},
    })
    same_network(BayesNet.parse_bn(net.to_bn()), net)


def test_round_trip_fitted_network():
    rows = [{'Rain': 'no', 'Wet': 'dry'}, {'Rain': 'yes', 'Wet': 'wet'}, {'Rain': 'no', 'Wet': 'wet'}]
    net = BayesNet({'Rain': [], 'Wet': 'Rain'}).fit(rows, pseudo_count=0.5)
    same_network(BayesNet.parse_bn(net.to_bn()), net)


def test_round_trip_bnlearn_networks():
    for path in oracle().bundled_bif:
        net = BayesNet.read_bif(path)
        same_network(BayesNet.parse_bn(net.to_bn()), net)


def test_cannot_write():
    with pytest.raises(ValueError, match='"'):
        BayesNet({'A': {'states': ['say "hi"', 'no'], 'cpt': [0.5, 0.5]}}).to_bn()
    with pytest.raises(ValueError, match='CPT'):
        BayesNet({'A': []}).to_bn()


BASE = """Rain: no, yes
Wet: dry, wet
P(Rain=yes) = 0.2
P(Wet=wet | Rain=no) = 0.1
P(Wet=wet | Rain=yes) = 0.9
"""


@pytest.mark.parametrize('change, match', [
    (('P(Rain=yes) = 0.2', 'P(Rain=yes) = 0.2 0.3'), r'^line 3: '),
    (('Wet: dry, wet', 'Wet: dry, wet\nWet: a, b'), r"^line 3: 'Wet' is declared twice"),
    (('Wet: dry, wet', 'Wet: dry, dry'), r'^line 2: .*twice'),
    (('P(Rain=yes)', 'P(Snow=yes)'), r"^line 3: unknown variable 'Snow'"),
    (('P(Rain=yes)', 'P(Rain=maybe)'), r"^line 3: .*maybe.*not a state"),
    (('P(Wet=wet | Rain=yes) = 0.9', 'P(Wet=wet | Rain=yes, Rain=no) = 0.9'), r'^line 5: .*twice'),
    (('P(Wet=wet | Rain=yes) = 0.9', 'P(Wet=wet) = 0.9'), r'^line 5: .*parents.*line 4'),
    (('P(Rain=yes) = 0.2', 'P(Rain=yes) = 0.2\nP(Rain=yes) = 0.3'), r'^line 4: .*given twice.*line 3'),
    (('P(Rain=yes) = 0.2', 'P(Rain) = 0.8, 0.1, 0.1'), r'^line 3: .*one probability per state'),
    (('P(Rain=yes) = 0.2', 'P(Rain=yes) = 0.2\nP(Rain) = 0.8, 0.2'), r'^lines 3, 4: .*not both'),
    (('P(Rain=yes) = 0.2', 'P(Rain=yes) = 1.2'), r'^line 3: .*more than 1'),
    (('P(Wet=wet | Rain=yes) = 0.9\n', ''), r"^line 4: .*missing.*\('yes',\)"),
    (('P(Rain=yes) = 0.2\n', ''), r"^line 1: no probabilities for 'Rain'"),
    (('P(Wet=wet | Rain=no) = 0.1', 'P(Wet | Rain=no) = 0.1, 0.8'), r'^line 4: .*sum'),
    (('P(Rain=yes) = 0.2', 'P(Rain=yes) = 2/0'), r'^line 3: '),
    (('P(Rain=yes) = 0.2', 'P(Rain=yes) = abc'), r'^line 3: .*number'),
    (('P(Rain=yes) = 0.2', 'P(Rain=yes | Wet=wet) = 0.2\nP(Rain=yes | Wet=dry) = 0.2'), r'cycle'),
    (('P(Rain=yes) = 0.2', 'P(Rain=yes | do(Wet=wet)) = 0.2'), r'^line 3: '),
])
def test_errors_name_the_line(change, match):
    with pytest.raises(ValueError, match=match):
        BayesNet.parse_bn(BASE.replace(*change))
