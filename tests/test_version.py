"""bayesq.__version__ matches pyproject.toml, and the changelog covers it."""
import pathlib
import tomllib

import bayesq

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_version_matches_pyproject():
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    assert bayesq.__version__ == project['version']


def test_changelog_has_this_version():
    assert f'## {bayesq.__version__} ' in (ROOT / 'CHANGELOG.md').read_text()
