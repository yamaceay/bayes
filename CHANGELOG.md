# Changelog

What each SEMANTICS.md section defines is the reference; this file lists
what changed between releases.

## Unreleased

- Playground: seeing and doing are compared on the graph. Each changed belief
  shows the other mode's value as a dashed outline and a coloured number, cut
  arrows are drawn in orange with a cross, and when both modes agree the
  page says why (for example, the variable has no causes).

- `scripts/release.sh --prerelease vX.Y.Z-label` makes a GitHub pre-release
  that stays off PyPI; the publish workflow skips pre-releases.

- Playground: the note under Observe/Intervene no longer covers the top nodes
  when it wraps.

- A demo in the README, recorded from the playground by
  `uv run scripts/record_demo.py`.

## 0.3.0 (2026-12-16)

- `bayesq mcp [PATH ...]`: an MCP server that lets AI agents list, describe,
  define and query networks: probabilities, explanations, what to check next,
  sensitivity, d-separation, identifiability and decisions (§18). It needs
  nothing beyond the standard library and numpy.
- `bayesq.__version__`.
- On PyPI: `pip install bayesq`. Releases are made with `scripts/bump.py` and
  `scripts/release.sh`; publishing a GitHub release uploads it to PyPI.

## 0.2.0 (2026-12-16)

New:

- Decisions: `decide()` and `value_of_information()` (§14).
- Time series: `DynamicBayesNet` with `filter`, `smooth`, `most_likely`,
  `forecast`, `unroll` and `fit`; hidden Markov models with
  `DynamicBayesNet.hmm()` (§15).
- `fit()` handles missing values and hidden variables by EM;
  `log_likelihood()` (§8).
- `fit(rows, intervened=...)` learns from experiments; `net.experiments` (§8).
- `identifiable()` decides whether data without the hidden variables can
  answer a `do()` question (ID/IDC); queries warn when it can't (§16).
- Case counts on CPT columns (`'cases'`, `from N` in `.bn`, recorded by
  `fit`) and credible intervals with `interval()` (§17).
- Commands `bayesq query` and `bayesq explain` (§13).
- `ImpossibleEvidence` is public (§2).

Changed:

- `explain()` samples beyond 12 evidence items (`samples=`, `seed=`, `stderr`)
  and gives sure beliefs in probability (`unit`, `total`) instead of raising
  (§9).
- Batch predictions compute each distinct evidence pattern once (§3b).
- `fit()` warns about parent combinations never seen in the data (§8).
- `bayesq.py` is now the package folder `bayesq/`; public names are unchanged.
- Website: use cases rewritten as questions and answers; the playground's
  Observe/Intervene switch converts what is already clicked.

## 0.1.0 (2026-12-16)

First release: networks in Python, `.bn` and BIF; `fit` from complete data;
`P()`, `predict`, `predict_proba` and batches; `do()`; `explain`,
`rank_observations`, `sensitivity`; `d_separated` and `active_path`;
`diff` and `bayesq diff`.
