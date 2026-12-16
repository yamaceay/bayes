"""SEMANTICS.md §7: reading BIF files, against pgmpy's reader."""
import gzip
import pathlib
import warnings

import numpy as np
import pytest
from conftest import oracle

from bayesq import BayesNet

try:
    import pgmpy as _pgmpy  # only to find the bnlearn files it ships with
    BUNDLED = sorted((pathlib.Path(_pgmpy.__file__).parent / 'utils' / 'example_models').glob('*.bif.gz'))
except ImportError:
    BUNDLED = []


def test_all_bundled_networks_found():
    assert len(oracle().bundled_bif) == 24


@pytest.mark.parametrize('path', BUNDLED, ids=lambda p: p.name.split('.')[0])
def test_matches_pgmpy_reader(path):
    BIFReader = oracle().BIFReader
    ours = BayesNet.read_bif(path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        theirs = BIFReader(string=gzip.open(path, 'rt').read()).get_model()
    assert set(ours.variables) == set(theirs.nodes())
    for cpd in theirs.get_cpds():
        v = cpd.variable
        assert ours.states[v] == list(cpd.state_names[v])
        assert ours.parents[v] == list(cpd.variables[1:])
        np.testing.assert_allclose(ours.values(v), cpd.get_values(), atol=0)


def test_asia_query():
    path = next(p for p in oracle().bundled_bif if p.name.startswith('asia'))
    asia = BayesNet.read_bif(path)
    # A small check by hand: P(tub=yes) = 0.01 * 0.05 + 0.99 * 0.01.
    assert asia.P('tub=yes') == pytest.approx(0.01 * 0.05 + 0.99 * 0.01)
    assert asia.P('lung=yes | smoke=yes') == pytest.approx(0.1)


SMALL = """
// a comment
network test { property "made up"; }
variable A { type discrete [ 2 ] { yes, no }; property "ignored"; }
variable B {
  type discrete [ 3 ] { lo, mid, hi };
}
/* a block
   comment */
probability ( A ) { table 0.3, 0.7; }
probability ( B | A ) {
  (yes) 0.1, 0.2, 0.7;
  (no) 0.5, 0.25, 0.25;
}
"""


def test_parse_small():
    m = BayesNet.parse_bif(SMALL)
    assert m.states == {'A': ['yes', 'no'], 'B': ['lo', 'mid', 'hi']}
    assert m.P('B=hi | A=yes') == pytest.approx(0.7)
    assert m.P('A=yes') == pytest.approx(0.3)


def test_read_plain_file(tmp_path):
    p = tmp_path / 'small.bif'
    p.write_text(SMALL)
    assert BayesNet.read_bif(p).P('B=lo | A=no') == pytest.approx(0.5)
    assert BayesNet.read_bif(str(p)).P('B=lo | A=no') == pytest.approx(0.5)


@pytest.mark.parametrize('change, match', [
    (('(no) 0.5, 0.25, 0.25;', ''), r"missing .*\('no',\)"),
    (('(yes) 0.1, 0.2, 0.7;', 'table 0.1, 0.2, 0.7, 0.5, 0.25, 0.25;\n(yes) 0.1, 0.2, 0.7;'), 'table'),
    (('(no) 0.5, 0.25, 0.25;', 'default 0.5, 0.25, 0.25;'), 'default'),
    (('(no) 0.5, 0.25, 0.25;', '(no) 0.5, 0.5;'), 'shape|one probability per state'),
    (('[ 3 ] { lo, mid, hi }', '[ 2 ] { lo, mid, hi }'), 'declares 2 states'),
    (('probability ( A )', 'probability ( C )'), "'C'"),
    (('(yes) 0.1', '(maybe) 0.1'), "unknown parent state"),
    (('table 0.3, 0.7;', 'table 0.3, x;'), 'number'),
])
def test_errors(change, match):
    with pytest.raises(ValueError, match=match):
        BayesNet.parse_bif(SMALL.replace(*change))
