"""Assemble the website in _site/: the pages, the current bayesq package
with a list of its files (the playground runs it in the browser) and
SEMANTICS.md (the spec page shows it).

    python site/build.py && python -m http.server -d _site
"""
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "_site"

if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(ROOT / "site", OUT, ignore=shutil.ignore_patterns("build.py", "__pycache__"))
shutil.copy(ROOT / "SEMANTICS.md", OUT / "SEMANTICS.md")
modules = sorted(p.name for p in (ROOT / "bayesq").glob("*.py"))
(OUT / "bayesq").mkdir()
for name in modules:
    shutil.copy(ROOT / "bayesq" / name, OUT / "bayesq" / name)
(OUT / "bayesq" / "files.json").write_text(json.dumps(modules))
print(f"built {OUT}")
