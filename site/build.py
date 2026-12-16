"""Assemble the website in _site/: the pages, the current bayesq.py (the
playground runs it in the browser) and SEMANTICS.md (the spec page shows it).

    python site/build.py && python -m http.server -d _site
"""
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "_site"

if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(ROOT / "site", OUT, ignore=shutil.ignore_patterns("build.py", "__pycache__"))
for name in ["bayesq.py", "SEMANTICS.md"]:
    shutil.copy(ROOT / name, OUT / name)
(OUT / ".nojekyll").touch()
print(f"built {OUT}")
