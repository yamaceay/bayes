"""Every Python block in README.md runs, and every result shown in its comments is right.

Two kinds of comment are checked:
- `expression   # value` (value up to any ':'): the expression evaluates to the value;
  numbers are compared to the shown precision.
- comment-only lines right after a `print(...)`: they are exactly what it prints.
"""
import ast
import contextlib
import io
import pathlib
import re

import pytest

README = (pathlib.Path(__file__).parent.parent / 'README.md').read_text()
BLOCKS = re.findall(r'```python\n(.*?)```', README, re.S)


def same(actual, shown):
    if isinstance(shown, float):
        decimals = len(repr(shown).split('.')[1]) if '.' in repr(shown) else 0
        return actual == pytest.approx(shown, abs=0.5 * 10 ** -decimals + 1e-12)
    if isinstance(shown, (list, tuple)):
        return len(actual) == len(shown) and all(same(a, s) for a, s in zip(actual, shown))
    return actual == shown


def test_readme_runs(tmp_path, monkeypatch):
    from test_bif import SMALL
    (tmp_path / 'asia.bif').write_text(SMALL)  # for the read_bif line
    monkeypatch.chdir(tmp_path)
    namespace = {}
    values_checked = outputs_checked = 0
    for block in BLOCKS:  # the blocks build on each other, like a reader would run them
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(block, 'README.md', 'exec'), namespace)
        printed = out.getvalue().splitlines()
        lines = block.splitlines()
        for i, line in enumerate(lines):
            m = re.match(r'^(\w[^#]*?)\s+#\s*([^:]+?)\s*(?::.*)?$', line)
            if m and not m.group(1).startswith(('def ', 'assert ', 'print(')) and '=' not in m.group(1).split('(')[0]:
                try:
                    shown = ast.literal_eval(m.group(2))
                except (ValueError, SyntaxError):
                    continue
                actual = eval(m.group(1), namespace)
                assert same(actual, shown), f'{line!r}: got {actual!r}'
                values_checked += 1
            if line.startswith('print('):
                shown = []
                for follow in lines[i + 1:]:
                    if not follow.startswith('# '):
                        break
                    shown.append(follow[2:])
                if shown:
                    assert printed[:len(shown)] == shown
                    outputs_checked += 1
        if 'test_beliefs' in namespace:
            namespace.pop('test_beliefs')()
    assert values_checked >= 8 and outputs_checked >= 1
