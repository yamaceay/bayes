"""Every Python block in README.md runs, and the numbers in its comments are right."""
import pathlib
import re

import pytest

README = (pathlib.Path(__file__).parent.parent / 'README.md').read_text()
BLOCKS = re.findall(r'```python\n(.*?)```', README, re.S)


def test_readme_runs(tmp_path, monkeypatch):
    from test_bif import SMALL
    (tmp_path / 'asia.bif').write_text(SMALL)  # for the read_bif line
    monkeypatch.chdir(tmp_path)
    assert len(BLOCKS) >= 4
    namespace = {}
    checked = 0
    for block in BLOCKS:  # the blocks build on each other, like a reader would run them
        exec(compile(block, 'README.md', 'exec'), namespace)
        for line in block.splitlines():
            m = re.match(r'(model\.P\(.*?\))\s*#\s*([0-9.]+)', line)
            if m:
                assert eval(m.group(1), namespace) == pytest.approx(float(m.group(2)), abs=6e-4), line
                checked += 1
        if 'test_beliefs' in namespace:
            namespace.pop('test_beliefs')()
    assert checked >= 3
