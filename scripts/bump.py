"""Bump the version and commit it: python scripts/bump.py 0.3.0

- sets the version in pyproject.toml and bayesq/__init__.py,
- turns CHANGELOG.md's "## Unreleased" items into "## 0.3.0 (today)",
  leaving an empty Unreleased section above,
- refreshes uv.lock and commits the four files as "Version 0.3.0".

Then push, and run scripts/release.sh.
"""
import datetime
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def fail(message: str) -> None:
    sys.exit(f"bump: {message}")


def replace_once(path: pathlib.Path, pattern: str, new: str) -> None:
    text = path.read_text()
    updated, count = re.subn(pattern, new, text, count=1, flags=re.M)
    if count != 1:
        fail(f"could not find {pattern!r} in {path.name}")
    path.write_text(updated)


def main() -> None:
    if len(sys.argv) != 2 or not re.fullmatch(r"\d+\.\d+\.\d+", sys.argv[1]):
        fail("usage: python scripts/bump.py X.Y.Z")
    new = sys.argv[1]
    pyproject = ROOT / "pyproject.toml"
    old = re.search(r'^version = "(.+)"$', pyproject.read_text(), re.M).group(1)
    if tuple(map(int, new.split("."))) <= tuple(map(int, old.split("."))):
        fail(f"{new} is not newer than {old}")
    if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
        fail("the working tree has uncommitted changes; commit them first")

    changelog = ROOT / "CHANGELOG.md"
    text = changelog.read_text()
    match = re.search(r"^## Unreleased\n(.*?)(?=^## )", text, re.M | re.S)
    if not match or not match.group(1).strip():
        fail("CHANGELOG.md has nothing under '## Unreleased'; list the changes there first")
    today = datetime.date.today().isoformat()
    changelog.write_text(text.replace(match.group(0), f"## Unreleased\n\n## {new} ({today})\n{match.group(1)}", 1))

    replace_once(pyproject, r'^version = ".+"$', f'version = "{new}"')
    replace_once(ROOT / "bayesq" / "__init__.py", r'^__version__ = "[^"]+"', f'__version__ = "{new}"')
    subprocess.run(["uv", "lock", "--quiet"], cwd=ROOT, check=True)
    files = ["pyproject.toml", "bayesq/__init__.py", "CHANGELOG.md", "uv.lock"]
    subprocess.run(["git", "add", *files], cwd=ROOT, check=True)
    subprocess.run(["git", "commit", "--quiet", "-m", f"Version {new}"], cwd=ROOT, check=True)
    print(f"bumped {old} -> {new} and committed. Next: git push, then scripts/release.sh")


if __name__ == "__main__":
    main()
