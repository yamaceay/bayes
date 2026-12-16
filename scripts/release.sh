#!/usr/bin/env bash
# Release the version in pyproject.toml: scripts/release.sh
#
# Checks that master is clean and pushed, runs every test on this commit,
# then creates the tag vX.Y.Z and its GitHub release, with the notes taken
# from CHANGELOG.md. Publishing the release starts .github/workflows/publish.yml,
# which builds the package and uploads it to PyPI.
#
# The whole flow:  python scripts/bump.py X.Y.Z  ->  git push  ->  scripts/release.sh
#
# scripts/release.sh --prerelease v0.4.0-rc1 makes a GitHub pre-release of
# master as it is, with the changelog's Unreleased notes, and does not go to
# PyPI (publish.yml skips pre-releases). No version bump is needed.
set -euo pipefail
cd "$(dirname "$0")/.."

fail() { echo "release: $*" >&2; exit 1; }

prerelease=""
if [ "${1:-}" = "--prerelease" ]; then
  prerelease="${2:-}"
  [[ "$prerelease" =~ ^v[0-9]+\.[0-9]+\.[0-9]+-[0-9A-Za-z.]+$ ]] || fail "usage: scripts/release.sh --prerelease vX.Y.Z-label (e.g. v0.4.0-rc1)"
elif [ $# -gt 0 ]; then
  fail "usage: scripts/release.sh [--prerelease vX.Y.Z-label]"
fi

version=$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml)
tag="${prerelease:-v$version}"
[ -n "$version" ] || fail "no version in pyproject.toml"

[ "$(git branch --show-current)" = master ] || fail "not on master"
[ -z "$(git status --porcelain)" ] || fail "uncommitted changes"
git fetch --quiet origin
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/master)" ] || fail "master is not pushed (or is behind origin)"
if git rev-parse --quiet --verify "refs/tags/$tag" >/dev/null || git ls-remote --exit-code --tags origin "$tag" >/dev/null; then
  fail "$tag already exists"
fi
grep -q "^__version__ = \"$version\"" bayesq/__init__.py || fail "bayesq/__init__.py does not say $version"

section="$version "
[ -z "$prerelease" ] || section="Unreleased"
notes=$(awk -v s="$section" '
  index($0, "## " s) == 1 { on = 1; next }
  on && /^## / { exit }
  on { print }' CHANGELOG.md)
if [ -z "$(echo "$notes" | tr -d '[:space:]')" ]; then
  [ -z "$prerelease" ] || notes="A pre-release of master; see the commits since the last release."
  [ -n "$prerelease" ] || fail "CHANGELOG.md has no section for $version"
fi

echo "release: running the tests on $(git rev-parse --short HEAD)"
uv run --quiet --group oracle pytest -q -p no:cacheprovider
uv run --quiet --group oracle --with mcp python -m pytest -q -p no:cacheprovider tests/test_mcp.py

if [ -n "$prerelease" ]; then
  body=$(printf '%s\n\nA pre-release: on GitHub only, not on PyPI.\n\n```sh\npip install git+https://github.com/yamaceay/bayes@%s\n```\n' \
    "$notes" "$tag")
  gh release create "$tag" --prerelease --target "$(git rev-parse HEAD)" --title "bayesq ${tag#v}" --notes "$body"
  echo "release: pre-release $tag is out (GitHub only)"
  exit 0
fi
body=$(printf '%s\n\n```sh\npip install bayesq==%s\n```\n\nAll changes: [CHANGELOG.md](https://github.com/yamaceay/bayes/blob/%s/CHANGELOG.md)\n' \
  "$notes" "$version" "$tag")
gh release create "$tag" --target "$(git rev-parse HEAD)" --title "bayesq $version" --notes "$body"
echo "release: $tag is out; PyPI upload: gh run watch \$(gh run list --workflow publish.yml --limit 1 --json databaseId -q '.[0].databaseId')"
