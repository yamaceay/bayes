# bayesq

Bayesian networks you can read, query and explain. Write probabilities the way you write them on paper, get exact answers, and see *why* a belief changed.

- Exact inference with its own engine; the only dependency is numpy.
- `P("Rain=yes | GrassWet=wet")`: queries in Bayes notation.
- `fit` / `predict` / `predict_proba`, like scikit-learn.
- Causal questions with `do(...)`, explanations in bits, "what should I check next?" and "which numbers matter?".
- Every operation is defined in [SEMANTICS.md](https://github.com/yamaceay/bayes/blob/master/SEMANTICS.md) and tested against brute-force enumeration, pgmpy and hand-computed textbook numbers.

**[Website, docs and playground](https://yamaceay.github.io/bayes/)**: try it in your browser, no install needed. The site lives in `site/`; preview it with `python site/build.py && python -m http.server -d _site`.

[![The playground works out whether a red CI build means broken code or a flaky test](https://raw.githubusercontent.com/yamaceay/bayes/master/docs/demo.gif)](https://yamaceay.github.io/bayes/playground.html#model=flaky_ci)

## Install

Requires Python 3.12 or newer.

```sh
pip install bayesq
```

To work on the code: `git clone https://github.com/yamaceay/bayes && cd bayes && uv sync`.

The package is named `bayesq` (the name `bayes` is taken on PyPI).

## Quick start

```python
from bayesq import BayesNet

net = BayesNet({
    'Rain':      {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
    'Sprinkler': {'states': ['off', 'on'], 'parents': 'Rain',
                  'cpt': {'no': {'on': 0.4}, 'yes': {'on': 0.01}}},
    'GrassWet':  {'states': ['dry', 'wet'], 'parents': ['Rain', 'Sprinkler'],
                  'cpt': {('no', 'off'): {'wet': 0.0}, ('no', 'on'): {'wet': 0.9},
                          ('yes', 'off'): {'wet': 0.8}, ('yes', 'on'): {'wet': 0.99}}},
})

net.P("Rain=yes | GrassWet=wet")                  # a probability
net.predict('Rain', {'GrassWet': 'wet'})          # Rain's most likely state
net.predict_proba('Rain', {'GrassWet': 'wet'})    # its whole distribution
net.P("GrassWet=wet | do(Sprinkler=on)")          # what turning the sprinkler on does
```

## Defining a network

A network is a dict from each variable to its spec:

| key | meaning |
|---|---|
| `parents` | a list of names, or one name |
| `states` | the variable's states, `str` or `int`; without it, `0, 1, ...` |
| `cpt` | its probabilities by name (below) |
| `values` | the same as a matrix (below) |

**`cpt`.** For a variable without parents, one distribution: a list in state order, or a dict. A dict may leave out one state, which gets the rest: `{'yes': 0.2}` means `{'no': 0.8, 'yes': 0.2}`. For a variable with parents, a dict from parent states to a distribution; the key is a tuple in `parents` order, or the bare state for one parent.

**`values`.** One row per state, one column per combination of parent states, the last parent changing fastest (pgmpy's layout). For `GrassWet` above the columns are `(no, off), (no, on), (yes, off), (yes, on)`.

**Learn the numbers instead.** Give only the parents and fit to data, a list of dicts or a pandas DataFrame:

```python
rows = [{'Rain': 'yes', 'GrassWet': 'wet'}, {'Rain': 'no', 'GrassWet': 'dry'},
        {'Rain': 'no', 'GrassWet': 'wet'}, {'Rain': 'no', 'GrassWet': 'dry'}]
learned = BayesNet({'Rain': [], 'GrassWet': 'Rain'}).fit(rows)
learned.P("GrassWet=wet | Rain=no")               # the share of rainless days with wet grass
smoothed = BayesNet({'Rain': [], 'GrassWet': 'Rain'}).fit(rows, pseudo_count=1)   # adds 1 to every count
```

Gaps are fine: a value that is `None`, NaN or left out is filled in by EM, and a variable that is never observed is learned as a hidden cause (give it `states`):

```python
rows = [{'Symptom': 'cough', 'Test': 'positive'}, {'Symptom': 'none'}, ...]
net = BayesNet({'Illness': {'states': ['a', 'b']}, 'Symptom': 'Illness', 'Test': 'Illness'}).fit(rows)
net.log_likelihood(rows)   # how well it explains the data, to compare fits
```

Data from experiments can be mixed in: `fit(rows, intervened=['Treatment'])` (or one list per row) tells it which variables were set rather than observed, so their own CPTs skip those rows and EM treats them as `do()`.

With a hidden variable, some `do()` answers depend on its guessed numbers. `net.identifiable("Test | do(Symptom)")` says whether the data can really answer such a question (the complete ID/IDC algorithms), and `P`, `predict` and `predict_proba` warn when it can't.

**Or write it as plain text**, in a `.bn` file:

```text
Rain: no, yes
Sprinkler: off, on

P(Rain=yes) = 0.2
P(Sprinkler=on | Rain=no) = 0.4
P(Sprinkler | Rain=yes) = 0.99, 0.01
```

Each declaration line lists a variable's states. Give probabilities one entry at a time (one state per column may be left out, as with `cpt`) or as a whole column in state order. Mistakes are reported with their line number. `net.to_bn()` writes any network back out, for example one learned with `fit`, and reading it gives the same network exactly:

```python
net = BayesNet.read_bn('examples/sprinkler.bn')
text = net.to_bn()     # back to .bn text
```

**Read a real network** in the BIF format of the [bnlearn repository](https://www.bnlearn.com/bnrepository/):

```python
asia = BayesNet.read_bif('asia.bif')              # .bif or .bif.gz
```

## Asking questions

| call | returns |
|---|---|
| `net.P("A=a \| B=b")` | the probability, a float |
| `net.P("A \| B=b")` | the distribution |
| `net.predict('A', {'B': 'b'})` | A's most likely state |
| `net.predict(['A', 'C'], {'B': 'b'})` | the most likely joint assignment, a dict |
| `net.predict_proba('A', {'B': 'b'})` | the distribution: `d['a']`, `d.to_dict()` |

**Interventions.** Add `do(...)` to a string or pass `do=` to any method. `do` sets a variable from outside, cutting it off from its causes; conditioning only observes it. See `examples/04_kidney_stones.py`, where the two give opposite answers.

**Batches.** Pass a list of dicts or a DataFrame as the evidence to get one answer per row. In each row the target's own column and missing values (`None`, NaN) are ignored, so a test set can be passed as it is:

```python
net.predict('Rain', [{'GrassWet': 'wet'}, {'GrassWet': 'wet', 'Sprinkler': 'off'}])   # a list, one state per row
```

## Why did the belief change?

`explain` splits the change into each piece of evidence's share, in bits of log-odds. The shares add up to the total and do not depend on the order the evidence is listed in (they are Shapley values):

```python
print(net.explain('Rain=yes', {'GrassWet': 'wet', 'Sprinkler': 'on'}))
```

This prints the belief before and after the evidence, then each item's share. Here wet grass pushes rain up, and the sprinkler being on pulls it down: the sprinkler explains the wet grass away.

Up to 12 pieces of evidence the shares are exact. Beyond that they are estimated from sampled orders (`samples=200`, `seed=0`), with a standard error for each. When the belief ends up certain (0 or 1), the shares are given in plain probability instead of bits.

## What should I check next?

`rank_observations` ranks the unobserved variables by how much observing each would tell you about a target (expected information gain, in bits):

```python
net.rank_observations('Rain', {'GrassWet': 'wet'})   # [(variable, bits), ...], most useful first
```

`examples/05_flaky_ci.py` puts these together: *is my CI flaky, or is my code broken?*

## Time series

Describe one time step; a parent written `Rain[t-1]` is the previous step. Step 0 needs its own spec for variables that look back:

```python
from bayesq import DynamicBayesNet

dbn = DynamicBayesNet(
    transition={'Rain':     {'states': ['no', 'yes'], 'parents': 'Rain[t-1]',
                             'cpt': {'no': {'yes': 0.3}, 'yes': {'yes': 0.7}}},
                'Umbrella': {'states': ['no', 'yes'], 'parents': 'Rain',
                             'cpt': {'no': {'yes': 0.2}, 'yes': {'yes': 0.9}}}},
    initial={'Rain': {'cpt': {'yes': 0.5}}},
)
days = [{'Umbrella': 'yes'}, {'Umbrella': 'yes'}, {}]   # what was seen each day

dbn.filter('Rain', days)          # each day, given what was known that day
dbn.smooth('Rain', days)          # each day, given everything
dbn.most_likely('Rain', days)     # the most likely sequence (Viterbi)
dbn.forecast('Rain', days, 3)     # the next three days
```

`dbn.unroll(T)` is an ordinary `BayesNet` over `Rain[0]`, ..., `Rain[T-1]`, so every other question works on time series too: `net.P("Rain[2]=yes | Umbrella[0]=yes")`, `do()`, `explain`, decisions. `dbn.fit(sequences)` learns the CPTs from complete sequences, and `DynamicBayesNet.hmm(start, transition, emission)` builds a hidden Markov model from hmmlearn-style matrices.

## What should I do?

Give the decision (a variable whose states are the actions) and what the outcomes are worth. Utilities are a dict of parts that add up; a state left out is worth 0:

```python
utility = {'Healthy': {'yes': 100}, 'Treat': {'yes': -5}}   # being healthy is worth 100, treatment costs 5

net.decide('Treat', utility, {'Test': 'positive'})          # .best, and .expected: each action's expected utility
net.value_of_information('Treat', utility)                  # [(variable, value), ...]: what is worth testing first
```

Taking an action is an intervention, `do(Treat=yes)`, so the decision variable's own CPT, which describes how it happens when nobody decides, is not used. Evidence must be something known before deciding.

## Which numbers matter?

CPT numbers are often estimates. `sensitivity` shows which of them an answer depends on most: for each entry, how much the answer changes per unit change in that entry (the other entries of its column adjust to keep it a distribution):

```python
net.sensitivity("Rain=yes | GrassWet=wet")   # [(CPT entry, value), ...], most influential first
```

Spend your effort on the numbers at the top of the list.

## How sure is the answer?

Give a column the number of cases it rests on (`'cases': 40` in Python, `P(Rain=yes) = 0.2 from 40` in a `.bn` file; `fit` records them itself), and `net.interval("Rain=yes | GrassWet=wet")` returns a 90% credible interval instead of a single number.

## Belief tests

`P()` makes the knowledge in a network testable. Keep the conclusions it must preserve in ordinary tests, so that a CPT change which breaks one fails CI:

```python
def test_beliefs():
    assert net.P("Rain=yes | GrassWet=wet, Sprinkler=off") > 0.9
    assert net.P("GrassWet=wet | do(Sprinkler=on)") > net.P("GrassWet=wet")
```

## From the command line

```sh
bayesq query model.bn "Rain=yes | GrassWet=wet"           # P(Rain=yes | GrassWet=wet) = ...
bayesq query model.bn "Rain | do(Sprinkler=on)"           # the whole distribution
bayesq explain model.bn "Rain=yes | GrassWet=wet, Sprinkler=on"
```

## For AI agents: the MCP server

`bayesq mcp models/` serves every `.bn` and `.bif` file in a folder over the Model Context Protocol, so an assistant such as Claude can query your networks instead of guessing at probabilities. It can list and describe models, define new ones from `.bn` text, and ask questions, explanations, what to check next, sensitivity, d-separation, identifiability and decisions. To add it to Claude Code:

```sh
claude mcp add bayesq -- bayesq mcp /path/to/models
```

## What changed between two versions?

After editing a model, `bayesq diff` lists the CPT entries that changed and the conclusions that moved:

```sh
bayesq diff old.bn new.bn                                   # every P(X=x)
bayesq diff old.bn new.bn -q "Rain=yes | GrassWet=wet"      # the questions you care about
```

It exits with 0 when nothing moved by more than `--threshold` (default 0.01) and 1 when something did, so CI can catch a change that shifts a conclusion. In Python: `old.diff(new, queries=[...])`.

## Are these two variables connected?

`d_separated` says whether the graph makes two variables independent given others. When it doesn't, `active_path` shows the route by which information flows:

```python
graph = BayesNet({'Rain': [], 'Sprinkler': [], 'GrassWet': ['Rain', 'Sprinkler']})   # only the arrows

graph.d_separated('Rain', 'Sprinkler')                     # True: two independent causes
graph.active_path('Rain', 'Sprinkler', given='GrassWet')   # ['Rain', 'GrassWet', 'Sprinkler']
```

Seeing the effect connects its causes: if the grass is wet and it didn't rain, the sprinkler was probably on. Graph questions need only the arrows, no CPTs.

## Reference

| | |
|---|---|
| `BayesNet(spec)` | build a network |
| `BayesNet.read_bn(path)`, `parse_bn(text)`, `to_bn()` | read and write the `.bn` text format |
| `BayesNet.read_bif(path)`, `parse_bif(text)` | read a BIF network |
| `fit(data, pseudo_count=0, max_iter=200, tol=1e-6, seed=0, intervened=None)` | learn every CPT, with gaps, hidden variables (EM) and experiments; returns the network |
| `log_likelihood(data)` | how well the network explains the data, in nats |
| `interval(query, level=0.9, samples=1000, seed=0)` | a credible interval `(low, high)` from the CPT columns' case counts |
| `identifiable(query, hidden=None)` | whether data without the hidden variables can answer a `do()` question |
| `P(text)` | evaluate a probability string |
| `predict(target, evidence=None, do=None)` | most likely state(s) |
| `predict_proba(target, evidence=None, do=None)` | a `Distribution` |
| `bayesq mcp [PATH ...]` | serve networks to AI agents over MCP (stdio) |
| `explain(target, evidence, do=None, samples=None, seed=0)` | an `Explanation`: `prior`, `posterior`, `unit`, `total`, `total_bits`, `contributions`, `stderr` |
| `rank_observations(target, evidence=None, do=None, candidates=None)` | `[(variable, bits), ...]` |
| `sensitivity(text)` | `[(CPT entry, change in the answer per unit change), ...]` |
| `decide(decision, utility, evidence=None)` | a `Decision`: `best`, `expected` |
| `value_of_information(decision, utility, evidence=None, candidates=None)` | `[(variable, value), ...]` |
| `d_separated(x, y, given=())` | whether the graph makes x and y independent given `given` |
| `active_path(x, y, given=())` | a shortest route that connects them, or `None` |
| `diff(new, queries=None, threshold=0.01)` | what changed from this network to `new` |
| `variables`, `states`, `parents`, `values(v)` | inspect the network |
| `DynamicBayesNet(transition, initial=None)` | a network over time; `unroll(T)`, `filter`, `smooth`, `most_likely`, `forecast`, `fit` |
| `DynamicBayesNet.hmm(start, transition, emission, ...)` | a hidden Markov model |

A `Distribution` also has pgmpy's `DiscreteFactor` attributes (`variables`, `cardinality`, `values`, `state_names`, `get_value`) and prints the same table.

## Running the tests

```sh
uv run pytest
```

This runs the tests that check bayesq against the definitions themselves: brute-force enumeration, hand-computed textbook numbers and mathematical properties. Some tests also compare with reference libraries (pgmpy, networkx, pandas). Those are in the optional `oracle` group and are skipped without it; to run everything:

```sh
uv run --group oracle pytest
```
