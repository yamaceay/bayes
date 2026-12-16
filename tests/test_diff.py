"""SEMANTICS.md §13: comparing two versions of a network."""
import copy
import itertools
import subprocess
import sys

import numpy as np
import pytest
from conftest import brute_query, random_specs

from bayesq import BayesNet


def perturb(rng, specs):
    """A copy of specs with some CPT columns redrawn."""
    new = copy.deepcopy(specs)
    for v, s in new.items():
        table = np.asarray(s['values'], dtype=float)
        for col in range(table.shape[1]):
            if rng.random() < 0.3:
                table[:, col] = rng.dirichlet(np.ones(table.shape[0]))
        s['values'] = table.tolist()
    return new


@pytest.mark.parametrize('seed', range(40))
def test_default_conclusions_match_brute_force(seed):
    rng = np.random.default_rng(80000 + seed)
    specs, names, cards = random_specs(rng, n_min=2, n_max=5)
    new_specs = perturb(rng, specs)
    threshold = float(rng.choice([0.0, 0.01, 0.05]))
    diff = BayesNet(specs).diff(BayesNet(new_specs), threshold=threshold)
    expected = []
    for v in specs:  # old's order
        old_p, new_p = brute_query(specs, [v], {}, {}), brute_query(new_specs, [v], {}, {})
        for x in range(cards[v]):
            if round(abs(new_p[x] - old_p[x]), 12) > threshold:
                expected.append((f'P({v}={x})', old_p[x], new_p[x]))
    expected.sort(key=lambda e: -round(abs(e[2] - e[1]), 12))
    assert [t for t, _, _ in diff.conclusions] == [t for t, _, _ in expected]
    for (_, o, n), (_, eo, en) in zip(diff.conclusions, expected):
        assert o == pytest.approx(eo) and n == pytest.approx(en)


@pytest.mark.parametrize('seed', range(40))
def test_query_conclusions_match_brute_force(seed):
    rng = np.random.default_rng(81000 + seed)
    specs, names, cards = random_specs(rng, n_min=3, n_max=5, zero_prob=0.15)
    new_specs = perturb(rng, specs)
    target, ev_var = names[-1], names[0]
    query = f'{target} | {ev_var}=0'
    diff = BayesNet(specs).diff(BayesNet(new_specs), queries=[query], threshold=0.0)
    old_p = brute_query(specs, [target], {ev_var: 0}, {})
    new_p = brute_query(new_specs, [target], {ev_var: 0}, {})
    expected = []
    for x in range(cards[target]):
        o = None if old_p is None else old_p[x]
        n = None if new_p is None else new_p[x]
        if (o is None) != (n is None) or (o is not None and round(abs(n - o), 12) > 0):
            expected.append((f'P({target}={x} | {ev_var}=0)', o, n))
    got = {t: (o, n) for t, o, n in diff.conclusions}
    assert sorted(got) == sorted(t for t, _, _ in expected)
    for t, o, n in expected:
        assert got[t][0] == (None if o is None else pytest.approx(o))
        assert got[t][1] == (None if n is None else pytest.approx(n))


WATER = {
    'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
    'Sprinkler': {'states': ['off', 'on'], 'parents': 'Rain', 'cpt': {'no': {'on': 0.4}, 'yes': {'on': 0.01}}},
    'GrassWet': {'states': ['dry', 'wet'], 'parents': ['Rain', 'Sprinkler'],
                 'cpt': {('no', 'off'): {'wet': 0.0}, ('no', 'on'): {'wet': 0.9},
                         ('yes', 'off'): {'wet': 0.8}, ('yes', 'on'): {'wet': 0.99}}},
}


def edited(**changes):
    spec = copy.deepcopy(WATER)
    for name, value in changes.items():
        if value is None:
            del spec[name]
        else:
            spec[name] = value
    return spec


def test_identical_networks():
    diff = BayesNet(WATER).diff(BayesNet(WATER))
    assert not diff and diff.structure == [] and diff.conclusions == []
    assert 'no differences' in str(diff)


def test_changed_entry():
    new = edited(Sprinkler={'states': ['off', 'on'], 'parents': 'Rain', 'cpt': {'no': {'on': 0.5}, 'yes': {'on': 0.01}}})
    diff = BayesNet(WATER).diff(BayesNet(new))
    assert diff.structure == ['~ P(Sprinkler=off | Rain=no): 0.6 -> 0.5', '~ P(Sprinkler=on | Rain=no): 0.4 -> 0.5']
    texts = [t for t, _, _ in diff.conclusions]
    assert texts[:2] == ['P(Sprinkler=off)', 'P(Sprinkler=on)'] or texts[:2] == ['P(Sprinkler=on)', 'P(Sprinkler=off)']
    assert 'P(Rain=yes)' not in texts and bool(diff)


def test_parent_order_alone_is_not_a_change():
    swapped = edited(GrassWet={'states': ['dry', 'wet'], 'parents': ['Sprinkler', 'Rain'],
                               'cpt': {('off', 'no'): {'wet': 0.0}, ('on', 'no'): {'wet': 0.9},
                                       ('off', 'yes'): {'wet': 0.8}, ('on', 'yes'): {'wet': 0.99}}})
    assert not BayesNet(WATER).diff(BayesNet(swapped))


def test_added_removed_states_parents():
    new = edited(
        Rain=None,
        Season={'states': ['dry', 'wet'], 'cpt': [0.5, 0.5]},
        Sprinkler={'states': ['off', 'on', 'broken'], 'cpt': [0.5, 0.4, 0.1]},
        GrassWet={'states': ['dry', 'wet'], 'parents': ['Season', 'Sprinkler'], 'values': np.full((2, 6), 0.5).tolist()},
    )
    old = BayesNet(WATER)
    diff = old.diff(BayesNet(new))
    assert diff.structure == [
        '- Rain',
        '+ Season',
        "~ Sprinkler: states ['off', 'on'] -> ['off', 'on', 'broken']",
        "~ Sprinkler: parents ['Rain'] -> []",
        "~ GrassWet: parents ['Rain', 'Sprinkler'] -> ['Season', 'Sprinkler']",
    ]
    assert [t for t, _, _ in diff.conclusions] == ['P(GrassWet=dry)', 'P(GrassWet=wet)'] or \
        [t for t, _, _ in diff.conclusions] == ['P(GrassWet=wet)', 'P(GrassWet=dry)']


def test_parent_states_changed():
    new = edited(Rain={'states': ['no', 'yes', 'storm'], 'cpt': [0.7, 0.2, 0.1]},
                 Sprinkler={'states': ['off', 'on'], 'parents': 'Rain', 'values': [[0.6, 0.99, 0.99], [0.4, 0.01, 0.01]]},
                 GrassWet={'states': ['dry', 'wet'], 'parents': ['Rain', 'Sprinkler'], 'values': np.full((2, 6), 0.5).tolist()})
    structure = BayesNet(WATER).diff(BayesNet(new)).structure
    assert structure == ["~ Rain: states ['no', 'yes'] -> ['no', 'yes', 'storm']",
                         '~ Sprinkler: CPT not compared (the states of Rain changed)',
                         '~ GrassWet: CPT not compared (the states of Rain changed)']


def test_impossible_on_one_side_is_listed_first():
    new = edited(Rain={'states': ['no', 'yes'], 'cpt': {'yes': 0.0}})
    diff = BayesNet(WATER).diff(BayesNet(new), queries=['Sprinkler | Rain=yes', 'P(GrassWet=wet)'])
    assert diff.conclusions[0][0] in ('P(Sprinkler=off | Rain=yes)', 'P(Sprinkler=on | Rain=yes)')
    assert diff.conclusions[0][2] is None and diff.conclusions[1][2] is None
    assert diff.conclusions[2][0] == 'P(GrassWet=wet)'


def test_query_text_with_do_and_joint():
    new = edited(Rain={'states': ['no', 'yes'], 'cpt': {'yes': 0.5}})
    diff = BayesNet(WATER).diff(BayesNet(new), queries=['Rain, GrassWet | do(Sprinkler=on)'], threshold=0)
    texts = {t for t, _, _ in diff.conclusions}
    assert texts == {f'P(Rain={r}, GrassWet={g} | do(Sprinkler=on))' for r in ('no', 'yes') for g in ('dry', 'wet')}


def test_invalid_query_names_the_network():
    new = edited(Rain=None, Sprinkler={'states': ['off', 'on'], 'cpt': [0.5, 0.5]},
                 GrassWet={'states': ['dry', 'wet'], 'parents': 'Sprinkler', 'values': [[0.5, 0.5], [0.5, 0.5]]})
    with pytest.raises(ValueError, match='new network'):
        BayesNet(WATER).diff(BayesNet(new), queries=['Rain=yes'])
    with pytest.raises(ValueError, match='old network'):
        BayesNet(new).diff(BayesNet(WATER), queries=['Rain=yes'])


def test_threshold():
    new = edited(Rain={'states': ['no', 'yes'], 'cpt': {'yes': 0.205}})
    assert BayesNet(WATER).diff(BayesNet(new)).conclusions == []
    assert len(BayesNet(WATER).diff(BayesNet(new), threshold=0.001).conclusions) > 0


# The command

def run(*args, cwd):
    return subprocess.run([sys.executable, '-m', 'bayesq', *args], capture_output=True, text=True, cwd=cwd)


def write_bn(path, spec):
    path.write_text(BayesNet(spec).to_bn())
    return path


def test_command(tmp_path):
    old = write_bn(tmp_path / 'old.bn', WATER)
    same = write_bn(tmp_path / 'same.bn', WATER)
    new = write_bn(tmp_path / 'new.bn', edited(Rain={'states': ['no', 'yes'], 'cpt': {'yes': 0.3}}))
    result = run('diff', str(old), str(same), cwd=tmp_path)
    assert result.returncode == 0 and 'no differences' in result.stdout
    result = run('diff', str(old), str(new), cwd=tmp_path)
    assert result.returncode == 1
    assert '~ P(Rain=yes): 0.2 -> 0.3' in result.stdout and 'P(GrassWet=wet)' in result.stdout
    result = run('diff', str(old), str(new), '-q', 'Rain=yes | GrassWet=wet', '--threshold', '0', cwd=tmp_path)
    assert result.returncode == 1 and 'P(Rain=yes | GrassWet=wet)' in result.stdout
    conclusions = result.stdout.split('Conclusions')[1].splitlines()[1:]
    assert conclusions and all('| GrassWet=wet)' in line for line in conclusions)  # only the asked query


def test_command_errors(tmp_path):
    old = write_bn(tmp_path / 'old.bn', WATER)
    bad = tmp_path / 'bad.bn'
    bad.write_text('Rain: no, yes\nP(Rain=yes) = 2\n')
    result = run('diff', str(old), str(bad), cwd=tmp_path)
    assert result.returncode == 2 and 'line 2' in result.stderr and result.stdout == ''
    result = run('diff', str(old), str(tmp_path / 'missing.bn'), cwd=tmp_path)
    assert result.returncode == 2 and result.stderr
    result = run('diff', str(old), str(old), '-q', 'Snow=yes', cwd=tmp_path)
    assert result.returncode == 2 and 'Snow' in result.stderr


def test_command_reads_bif(tmp_path):
    bif = tmp_path / 'tiny.bif'
    bif.write_text('''network tiny { }
variable Rain { type discrete [ 2 ] { no, yes }; }
probability ( Rain ) { table 0.8, 0.2; }
''')
    bn = write_bn(tmp_path / 'tiny.bn', {'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}}})
    assert run('diff', str(bif), str(bn), cwd=tmp_path).returncode == 0


def test_query_command(tmp_path):
    path = write_bn(tmp_path / 'water.bn', WATER)
    net = BayesNet.read_bn(str(path))
    result = run('query', str(path), 'Rain=yes | GrassWet=wet', cwd=tmp_path)
    assert result.returncode == 0
    assert result.stdout.strip() == f"P(Rain=yes | GrassWet=wet) = {net.P('Rain=yes | GrassWet=wet'):.4f}"
    result = run('query', str(path), 'P(Rain | do(Sprinkler=on))', cwd=tmp_path)
    assert result.returncode == 0 and result.stdout.strip() == str(net.P('Rain | do(Sprinkler=on)')).strip()
    result = run('query', str(path), 'Snow=yes', cwd=tmp_path)
    assert result.returncode == 2 and 'Snow' in result.stderr and result.stdout == ''
    result = run('query', str(path), 'Rain=yes | Sprinkler=on, GrassWet=dry, Rain=no', cwd=tmp_path)
    assert result.returncode == 2


def test_explain_command(tmp_path):
    path = write_bn(tmp_path / 'water.bn', WATER)
    net = BayesNet.read_bn(str(path))
    result = run('explain', str(path), 'Rain=yes | GrassWet=wet, Sprinkler=off', cwd=tmp_path)
    assert result.returncode == 0
    assert result.stdout.strip() == str(net.explain('Rain=yes', {'GrassWet': 'wet', 'Sprinkler': 'off'})).strip()
    evidence = {'GrassWet': 'wet', 'Sprinkler': 'off'}
    for seed in [0, 2]:
        result = run('explain', str(path), 'Rain=yes | GrassWet=wet, Sprinkler=off', '--samples', '3', '--seed',
                     str(seed), cwd=tmp_path)
        assert result.stdout.strip() == str(net.explain('Rain=yes', evidence, samples=3, seed=seed)).strip()
    assert str(net.explain('Rain=yes', evidence, samples=3, seed=0)) != str(net.explain('Rain=yes', evidence, samples=3, seed=2))
    for bad in ['Rain | GrassWet=wet', 'Rain=yes, Sprinkler=on | GrassWet=wet', 'Rain=maybe']:
        result = run('explain', str(path), bad, cwd=tmp_path)
        assert result.returncode == 2 and result.stderr and result.stdout == ''
