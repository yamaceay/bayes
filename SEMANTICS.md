# bayesq semantics

What every operation computes, defined precisely enough to test. Each
definition names the tests that check it and the oracle they check it
against. If the code and this document disagree, that is a bug in one of them.

Notation: a network has variables V1..Vn. Each Vi has states, parents pa(Vi)
and a CPT P(Vi | pa(Vi)).

## 0. Interface

```python
net = BayesNet(spec)                          # §1
net = BayesNet(structure).fit(rows)           # §8: learn the CPTs from data, gaps allowed (EM)
net.log_likelihood(rows)                      # §8: how well the network explains the data
net.P("A=a | B=b, do(C=c)")                   # §6: a number or a distribution
net.predict_proba(target, evidence, do=...)   # §2-3: a Distribution
net.predict(target, evidence, do=...)         # §3a: the most likely state(s)
net.explain("A=a", evidence, do=...)          # §9: what moved the belief
net.rank_observations(target, evidence)       # §10: what to observe next
net.sensitivity("A=a | B=b")                # §11: which CPT numbers matter
net.d_separated(x, y, given=z)                # §5
net.active_path(x, y, given=z)                # §5: why they are not
BayesNet.read_bif(path)                       # §7
BayesNet.read_bn(path), net.to_bn()            # §12: the plain-text format
old.diff(new), bayesq diff old.bn new.bn       # §13: what changed between two versions
net.decide(D, utility, evidence)               # §14: the best action
net.value_of_information(D, utility, evidence) # §14: what to observe before deciding
DynamicBayesNet(transition, initial).unroll(T) # §15: time series and hidden Markov models
```

## 1. Network

**Input.** `BayesNet({name: spec, ...})`. Each `spec` is a dict with the keys
`parents` (a list, or one name as a string), `states`, and the CPT as `cpt`
or `values`; any other key is a `ValueError` (it catches typos). A spec may
also be just the parents (a list or a string): `{'Rain': [], 'Wet': 'Rain'}`.
A variable without a CPT must get one from `fit` (§8) before any query.

**States.** `states` lists a variable's states in order. Each must be a `str`
or an `int` (not `bool`), with no two equal and no two with the same `str()`
(so `1` and `'1'` cannot both be states). Without `states`, states are
`0, 1, ..., k-1`, with k taken from the CPT. Everywhere a state is given
(evidence, `do`, a `Distribution` lookup, `P("...")`), it must be one of
these exactly: with `states=['no', 'yes']`, `'yes'` is valid and `1` is not.
Ints match ints (numpy integers included); `1.0` and `True` match nothing.

**`values`** has one row per state and one column per combination of parent
states, the last parent changing fastest (the pgmpy `TabularCPD` layout).

**`cpt`** is the same table written by name:

- A **distribution** is a list with one probability per state, in order, or
  a dict from state to probability. A dict may leave out **at most one**
  state, which then gets 1 minus the others' sum; that sum may exceed 1 by at
  most 1e-9 (rounding), and the left-out state then gets 0.
- For a variable **without parents**, `cpt` is one distribution.
- For a variable **with parents**, `cpt` is a dict from parent states to a
  distribution. The key is a tuple of parent states in `parents` order; with
  one parent it may also be the bare state. Every combination must appear
  exactly once (`'no'` and `('no',)` are the same key).
- Without `states`, at least one distribution must be a list; its length
  gives the number of states.

`cpt` is turned into `values` and then validated exactly like `values`.

**Validity.** `ValueError` when: a parent is not defined; the parent graph
has a cycle (the message names it); `values` is not a 2-D table of shape
(k, product of parent cardinalities); any entry is negative or not finite;
any column sums to something other than 1 within `atol=0.01`, the tolerance
pgmpy uses. Columns are **not** renormalised (pgmpy does not either).

**Inspection.** `net.variables` (in definition order), `net.states[v]`,
`net.parents[v]` (in CPT column order) and `net.values(v)` (the CPT in the
`values` layout).

**Joint distribution.** P(v) = Π_i P(vi | pa_i). Every query is defined in
terms of this product or the truncated product of §3.

## 2. Distributions: P(Q | E=e)

`net.predict_proba(Q, e)` with Q a name or a list of names.

P(Q=q | E=e) = Σ_{h} P(q, e, h) / P(e), summing over all states h of the
variables not in Q or E.

- **P(e) = 0** raises `bayesq.ImpossibleEvidence`, a subclass of
  `ValueError`, so either can be caught (the conditional is undefined). Every
  impossible-evidence error in this spec is this class. pgmpy 0.x returned
  NaN and pgmpy 1.x returns an unnormalised wrong answer.
- **No evidence** gives the marginal (or joint marginal) of Q.
- **Unobserved entries.** An evidence value of `None` or NaN means "not
  observed" and is dropped. With batches (§3b), so is the target's own column.
- **Result.** A `Distribution` over Q, **in the order Q was given**. `d['yes']`
  (one variable) or `d['yes', 'off']` (several) is one probability, and
  `d.to_dict()` all of them. For pgmpy compatibility it also has `variables`,
  `cardinality`, `values` (an ndarray of shape `cardinality`), `state_names`
  and `get_value(**assignment)`, and it prints exactly like a pgmpy
  `DiscreteFactor`; these match pgmpy's result for the same query.
- **Arguments.** Q non-empty without repeats; every name exists; Q and E do
  not overlap; every evidence state exists.

Algorithm: variable elimination after removing barren nodes (variables that
are not ancestors of Q ∪ E sum out to 1 and are dropped). Neither step changes
the answer; the elimination order only changes speed.

Tests: `test_engine.py` (brute-force enumeration of the joint, the definition
itself), `test_pgmpy_parity.py` (pgmpy on random networks and the bnlearn
networks).

## 3. Interventions: P(Q | do(X=x), E=e)

`net.predict_proba(Q, e, do={X: x})`, and `do=` on every query method.

The network is read as causal: every edge is a direct causal effect and there
are no hidden common causes. Intervening on X replaces X's mechanism with the
constant x and leaves every other CPT unchanged. This is the **truncated
factorisation** (Pearl, *Causality*, 2nd ed., 2009, eq. 3.10; Pearl, Glymour
& Jewell, *Causal Inference in Statistics: A Primer*, 2016, §3.2):

    P_x(v) = Π_{i : Vi ∉ X} P(vi | pa_i)   evaluated at X = x
             (and 0 for any v that disagrees with x)

Evidence is conditioned on **after** the intervention, in the same world:

    P(Q=q | do(X=x), E=e) = Σ_h P_x(q, e, h) / P_x(e)

- **P_x(e) = 0** raises `ValueError`, as in §2.
- **Ancestors of X are unaffected**: P(A | do(X=x)) = P(A) for any A that is
  not a descendant of X. This is a valid query and is answered.
- **Roots**: if X has no parents, P(Q | do(X=x), e) = P(Q | X=x, e).
- X must not overlap Q or E (`ValueError`); every state must exist.

**Why no do-calculus engine is needed.** The rules of do-calculus and the ID
algorithm decide whether a causal effect can be computed *from observational
data when some variables are hidden*. In a bayesq network every variable and
every CPT is known, so every interventional query is identified and the
truncated factorisation computes it exactly.

**Differences from pgmpy `CausalInference.query`**, both checked in tests:

1. pgmpy rejects querying an ancestor of the intervention; bayesq answers it.
2. With evidence and a do-variable that has parents Z, pgmpy computes
   Σ_z P(Q | x, z) · P(z | e), which drops e from the first term and
   conditions z on e in the pre-intervention world. That is not
   P(Q | do(x), e) in general. Without evidence the two agree.

Tests: `test_causal.py` (brute force of the truncated product, the
hand-computed kidney-stone example, the adjustment formula, the properties
above, and pgmpy where pgmpy is correct).

## 3a. Predictions: the most likely state

`net.predict(Q, e, do=...)` returns, for a single name, its state in

    argmax_q P(Q=q | do(X=x), E=e)

and for a list of names a dict with the **joint** argmax. Variables not in Q
are summed out first ("marginal MAP" over Q). The joint argmax can differ from
each variable's own most likely state. Ties go to the first assignment in the
order of Q and of each variable's states. Matches pgmpy
`VariableElimination.map_query` whenever the maximum is unique.

## 3b. Batches

`predict` and `predict_proba` also take a **list of evidence dicts**, or a
pandas DataFrame (anything with `to_dict('records')`), and return a list with
one answer per row, each computed as for a single dict. In each row the
target variables' own entries and `None`/NaN entries are dropped, so a test
set with the target column filled in can be passed as it is.

Rows with the same evidence after that cleaning (the same set of
variable=state pairs, in any order) are computed once; each row still gets
its own `Distribution` object. A row with impossible evidence raises, as a
single call would.

Tests for §3a-3b: `test_named.py` (brute force, pgmpy, a hand-made case where
the joint and per-variable answers differ, batches against single calls).

## 4. Counterfactuals (not supported)

Counterfactuals ("would the grass be wet had it not rained, given that it did
rain and the grass is wet?") are not determined by CPTs: two networks with
identical CPTs can give different counterfactual answers (Pearl 2009,
§1.4.4). They need structural equations or response-function assumptions.
They are on the backlog, not approximated.

## 5. d-separation

`net.d_separated(X, Y, given=Z)` → `bool`

True exactly when every path between a node in X and a node in Y is blocked
by Z in the graph (Pearl 1988; Koller & Friedman 2009, Def. 3.7), computed
with the reachability algorithm (Koller & Friedman, Alg. 3.1).

- It is a property of the **graph**. If True, X ⊥ Y | Z in every
  distribution with these parents. If False, X and Y are dependent given Z
  for almost all CPTs, but particular CPT values can still make them
  independent.
- X, Y and Z must be disjoint and X, Y non-empty (`ValueError`).

`net.active_path(X, Y, given=Z)` → `list` of variable names, or `None`

Shows why X and Y are *not* d-separated: a **shortest active trail** from a
node in X to a node in Y, as the list of nodes along it. `None` exactly when
`d_separated(X, Y, given=Z)` is True. The same argument rules apply.

- A **trail** is a sequence of distinct nodes, each joined to the next by an
  edge in either direction. It is **active** given Z when every node in its
  interior is either a collider (both neighbours on the trail are its
  parents) that is in Z or has a descendant in Z, or a non-collider not in Z
  (Koller & Friedman, Def. 3.6).
- **Shortest**: no active trail between X and Y has fewer edges. When there
  are several, which one is returned is deterministic but unspecified.
- The direction of each edge is in the graph: `['Rain', 'GrassWet',
  'Sprinkler']` reads Rain → GrassWet ← Sprinkler.

Tests: `test_dseparation.py` (`networkx.is_d_separator`, textbook
chain/fork/collider cases, and d-separation implying numerical independence
in the brute-force joint; for `active_path`, enumeration of every simple
trail in the skeleton).

## 6. Probability strings

`net.P("...")` evaluates a query written in Bayes notation:

    P     := ['P('] query ['|' cond (',' cond)*] [')']
    query := item (',' item)*
    item  := name | name '=' state
    cond  := name '=' state | 'do(' name '=' state (',' name '=' state)* ')'

- If **every** query item has a state, the result is that probability, a
  `float`. If **none** has, the result is the `Distribution`.
- Mixing the two, or a condition without a state, is a `ValueError`.
- Each part is split at the **first** `=`, names and states are trimmed, and
  a state is matched by its `str()`. Names and states used in strings must not
  contain `,`, `|`, `(` or `)`, and names must not contain `=`; use
  `predict_proba` for those.
- `P(s)` equals the matching `predict_proba` call; its argument checks apply.

Tests: `test_named.py`.

## 7. BIF files

`BayesNet.read_bif(path)` (`.gz` allowed) and `BayesNet.parse_bif(text)` read
the Bayesian Interchange Format of the bnlearn repository:

- `variable NAME { type discrete [ k ] { s1, ..., sk }; }` gives the states
  in order; `property` lines and the `network` block are ignored;
- `probability ( X ) { table p1, ..., pk; }` for a variable without parents;
- `probability ( X | A, B ) { (a, b) p1, ..., pk; ... }` one line per parent
  combination; parents in the order given; every combination must appear;
- `//` and `/* */` comments are ignored.

`table` for a variable with parents and `default` lines are rejected rather
than guessed: no bundled bnlearn file uses them, so there is nothing to check
their column order against.

Tests: `test_bif.py` (all 24 bnlearn networks bundled with pgmpy, against
pgmpy's reader: same variables, states, parents and CPT values).

## 8. Learning CPTs from data

`net.fit(rows, pseudo_count=0)` sets every variable's CPT from data and
returns `net`. With complete data it counts: `rows` is a list of dicts or a DataFrame.

    P(X=x | pa=u) = (N(x, u) + α) / (N(u) + k·α)

N counts rows, k is X's number of states and α = `pseudo_count` ≥ 0. α = 0 is
maximum likelihood; α = 1 is the K2 prior; any α is a symmetric Dirichlet
prior. A parent combination with N(u) + k·α = 0 (never seen, α = 0) gets the
uniform distribution 1/k, as in pgmpy, with a `UserWarning` naming each
such variable and how many of its parent combinations were never seen (its
first such combination as an example), or, for a variable without parents
that was intervened in every row (below), saying it has no rows to count. With α > 0 the prior decides those
columns, so there is no warning. Under EM (below) the check is on the final
expected counts.

- **States.** Declared `states` are used as given; a value outside them is a
  `ValueError`. Otherwise the states are the distinct values in the data,
  sorted (numbers numerically, strings alphabetically). Values must be `str`
  or `int`; a variable mixing the two, or with bools or floats, is a
  `ValueError`.
- Columns that are not variables are ignored. No rows is a `ValueError`.
- `fit` replaces every CPT, including ones given in the spec.

**Missing values and hidden variables (EM).** A value that is `None`, NaN
or absent from a row is missing. A variable missing from every row is
**hidden**; it must have declared `states` (`ValueError` otherwise), since
they can't be learned from data. `fit` records these in `net.hidden`, in
definition order, for §16. If no value is missing, `fit` is the
counting above. Otherwise it runs expectation-maximisation (Dempster, Laird
& Rubin 1977) with the signature `fit(rows, pseudo_count=0, max_iter=200,
tol=1e-6, seed=0)`:

1. **Start.** A variable that already has a CPT starts from it; any other
   starts from a draw with `numpy.random.default_rng(seed)`: each column
   from Dirichlet(1, ..., 1), drawn in variable definition order, then
   column order. (Uniform starting values would leave a hidden variable
   stuck, since all its states would look alike.)
2. **E-step.** N(x, u) becomes the expected count Σ_rows P(X=x, pa=u |
   that row's observed values) under the current CPTs.
3. **M-step.** The formula above, with the expected counts.
4. **Stop** after the first iteration that changes no CPT entry by more than
   `tol`, or after `max_iter` iterations, with a `UserWarning` if it had not
   converged. A row whose observed values have probability 0 under the
   current CPTs is a `ValueError` naming the row.

With α = 0 each iteration never decreases the log-likelihood; with α > 0 it
maximises the posterior instead. EM finds a local optimum, which depends on
the start. The labels of a hidden variable's states are arbitrary: any
permutation fits equally well.

`net.log_likelihood(rows)` is Σ_rows ln P(the row's observed values), in
nats; `-inf` if a row is impossible. Rows with nothing observed add 0.

**Experiments.** `fit(rows, ..., intervened=None)` and
`log_likelihood(rows, intervened=None)` accept rows from experiments, where
some variables were set from outside instead of arising from their causes
(Cooper & Yoo 1999). `intervened` is a list of variable names that applies
to every row, or a list with one list of names per row (`[]` for an
observational row; its length must equal the number of rows). In a row where
X is intervened:

- X's own CPT gets nothing from that row: N(x, u) counts, expected or not,
  skip it. Every other CPT counts the row as usual, X included as a parent.
- Under EM, the row's expected counts and its likelihood are computed under
  do(X = its value): P(· | the row's other observed values, do(X=x)).
- X must have a value in that row, and must not be hidden (`ValueError`).

`fit` records the distinct sets of intervened variables, in order of first
appearance, as `net.experiments` (a list of lists in definition order; `[]`
without experiments), for §16.

Tests: `test_fit.py` (hand counts, pgmpy `MaximumLikelihoodEstimator` for
α = 0 and `BayesianEstimator` with K2 and Dirichlet priors for α > 0);
`test_em.py` (every iteration against an independent EM written with the
brute-force joint, with and without experiments, log-likelihood against
brute force, never decreasing, hand counts with experiments, recovering a
causal effect through a hidden confounder from experimental rows,
a hand-worked iteration and fixed point, recovering known parameters with a
hidden variable up to relabelling, the start, stopping and errors).

## 9. Explanations: Shapley values in bits

`net.explain("T=t", evidence, do=..., samples=None, seed=0)` splits the change in belief in T=t,
from before the evidence to after it, among the evidence items.

The belief is measured as log-odds in bits (I. J. Good's *weight of
evidence*):

    v(S) = log2 [ P(T=t | e_S, do) / (1 - P(T=t | e_S, do)) ]

for each subset S of the evidence items. Item i's contribution is its
**Shapley value** (Shapley 1953):

    φ_i = Σ_{S ⊆ N \ {i}}  |S|! (n - |S| - 1)! / n!  ·  [ v(S ∪ {i}) - v(S) ]

equivalently, i's average marginal contribution over all n! orders of adding
the evidence. Properties, each tested:

- **Efficiency**: Σ_i φ_i = v(N) - v(∅), the total change in log-odds.
- **Order-free**: the result does not depend on the order of `evidence`.
- **Naive Bayes**: if T is binary and each evidence variable's only parent is
  T (and nothing else connects them), then φ_i is exactly that item's
  log-likelihood ratio log2 [P(e_i | t) / P(e_i | not t)].
- **Null item**: evidence on a variable d-separated from T given the other
  evidence, in every subset, gets 0.

**Sure beliefs.** When 0 < P(T=t | evidence, do) < 1, every subset's
probability is strictly between 0 and 1 too and the unit is bits. When it
is exactly 0 or 1, log-odds are infinite, so the same Shapley formula is
applied to plain probability instead, v(S) = P(T=t | e_S, do), and the unit
is `"probability"` (every subset's evidence is possible, so v is defined).
Efficiency then reads Σ_i φ_i = posterior - prior. T must not be in the
evidence or `do`.

**Exact or sampled.** `explain(target, evidence, do=None, samples=None,
seed=0)`. With n ≤ 12 items and `samples=None` the formula is computed
exactly (2^n queries). Otherwise it is estimated by sampling `samples`
orders (default 200; an int ≥ 1): each order is a uniformly random
permutation of the items taken in network definition order, drawn with
`numpy.random.default_rng(seed).permutation(n)`, one per sample, and φ_i is
the mean over the orders of v(items before i, plus i) - v(items before i)
(Castro, Gómez & Tejada 2009). Each order's contributions sum to v(N) -
v(∅), so efficiency stays exact, and the estimate is order-free and fixed
by `seed`. Each subset's v is computed once.

**Result.** An `Explanation` with `prior` P(T=t | do), `posterior`
P(T=t | evidence, do), `unit` (`"bits"` or `"probability"`), `total` v(N) -
v(∅) in that unit, `total_bits` (the change in log-odds: equal to `total`
in bits, ±inf for a sure belief), `contributions`, a dict from each evidence
variable to its value, largest absolute value first, and `stderr`: `None`
when exact, otherwise a dict of each item's standard error (sample standard
deviation / √samples; 0 with one sample). It prints as one sentence per
line.

Tests: `test_explain.py` (the permutation formula computed with brute-force
queries, and the four properties; sure beliefs against the formula in
probability; sampling against an independent sampler with the same seed,
convergence to the exact values, exact efficiency, more than 12 items).

## 10. What to observe next

`net.rank_observations(T, evidence, do=..., candidates=None)` ranks the
unobserved variables by how much observing each would tell about T: the
**expected information gain**, i.e. the conditional mutual information in bits

    IG(V) = I(T; V | e, do) = Σ_{t,v} P(t, v | e, do) log2 [ P(t, v | e, do) / (P(t | e, do) P(v | e, do)) ]
          = H(T | e, do) - Σ_v P(v | e, do) H(T | e, v, do)

It returns a list of `(variable, bits)`, highest first; gains equal to 12
decimal places count as ties and keep definition order. Candidates default to every variable other than T, the evidence and
the `do` variables. Each IG is ≥ 0 and ≤ H(T | e, do); a candidate
d-separated from T given the evidence gets 0.

Tests: `test_explain.py` (brute-force mutual information from the joint, the
bounds, and the d-separation property).

## 11. Sensitivity to CPT numbers

`net.sensitivity("T=t | e, do(...)")` measures how strongly the answer to a
point query (every target has a state, as in §6) depends on each CPT entry.

**Parameter and co-variation.** A parameter θ is one CPT entry,
θ = P(X=x | pa(X)=u). Changing it must keep its column a distribution, so the
other entries of that column change **proportionally**:
θ_j(θ) = θ_j⁰ · (1 - θ) / (1 - θ⁰) for every other state j (Laskey 1995;
Coupé & van der Gaag 2002). If θ⁰ = 1, the other entries are all 0 and
instead share 1 - θ equally. No other CPT entry changes.

**Sensitivity function.** Under this co-variation P(T=t, e) and P(e) are
both linear in θ, so the answer is a ratio of linear functions

    f(θ) = (α θ + β) / (γ θ + δ)

(Castillo, Gutiérrez & Hadi 1997; Coupé & van der Gaag 2002). With `do`, both
are computed in the intervened network (§3).

**Result.** A list of `(parameter, value)`, where `parameter` is written like
`"P(Sprinkler=on | Rain=no)"` (or `"P(Rain=yes)"` without parents) and
`value` is the **sensitivity value** f'(θ⁰): the change in the answer per
unit change in that entry, near its current value. Sorted by |value|,
largest first; values equal to 12 decimal places keep definition order (of
variables, then columns, then states).

- Only parameters that can affect the answer are listed: those of variables
  that are ancestors of T or the evidence (§2), excluding intervened
  variables, whose CPTs are not used. Every other parameter has f' = 0.
- The query's own argument checks apply (§2, §3, §6).

Tests: `test_sensitivity.py` (finite differences of brute-force queries on
networks with the co-varied CPT, hand-derived sensitivity functions, the
uniform co-variation at θ⁰ = 1, and the listing rules).

## 12. The `.bn` text format

`BayesNet.read_bn(path)` and `BayesNet.parse_bn(text)` read a network written
as plain text; `net.to_bn()` writes one.

    # comment                                 '#' to the end of the line
    Rain: no, yes                             declaration: a variable and its states
    P(Rain=yes) = 0.2                         one entry
    P(Sprinkler=on | Rain=no) = 0.4           one entry of a column
    P(Sprinkler | Rain=yes) = 0.99, 0.01      a whole column, in state order

One statement per line; blank lines are ignored; statements may come in any
order.

**Tokens.** A name or state is either bare, a run of characters other than
whitespace and `= , | ( ) : # "`, or double-quoted, any characters except `"`
and a line break. A bare state written as an integer (`-?[0-9]+`) is an `int`;
every other state is a `str`. Names are always `str`. A probability is a
decimal number or a fraction `a/b` of two decimal numbers.

**Declarations.** Every variable is declared exactly once, with its states in
order. The network's variables are in declaration order.

**Probabilities.** The conditions of all lines for a variable X name the same
parents, each once; X's parents are in the order they appear on X's first
line. For each combination of parent states (a column), the entries come from
`P(X=x | ...) = p` lines, at most one per state, or from one
`P(X | ...) = p1, ..., pk` line with one number per state, not both. A column
written entry by entry may leave out at most one state, which gets 1 minus
the others' sum, exactly as for `cpt` (§1). Every column must be given.
Then the network is validated as in §1 (columns sum to 1 within 0.01, no
cycles).

**Errors** are `ValueError`s whose message starts with the line number(s)
involved: `line 7: ...` or `lines 3, 4: ...` (cycles name the variables
instead).

**Writing.** `to_bn()` writes every declaration, then every column as a
whole-column line, with probabilities as Python `repr` floats, so
`parse_bn(net.to_bn())` gives back exactly the same states, parents and CPT
values. A name or state that is not a valid bare token, and a `str` state
that looks like an integer, is written quoted; a name or state containing `"`
or a line break cannot be written (`ValueError`). A variable without a CPT
cannot be written.

Tests: `test_bn.py` (a hand-written file against the same network built from
a dict, exact round trips on random networks with str and int states and on
all 24 bnlearn networks, and one test per error).

## 13. Comparing two versions of a network

`old.diff(new, queries=None, threshold=0.01)` → a `Diff`, and on the command
line `bayesq diff OLD NEW [-q QUERY]... [--threshold T]`, where each file is
read as BIF if its name ends in `.bif` and as `.bn` (§12) otherwise.

**Structure** (`diff.structure`, a list of lines):

- `- X` for a variable only in old, in old's order; then `+ X` for one only
  in new, in new's order.
- For each variable in both, in old's order:
  - `~ X: states [...] -> [...]` if its states differ (as lists);
  - `~ X: parents [...] -> [...]` if its parents differ (as sets; order alone
    is not a change);
  - otherwise, if a parent's states differ, `~ X: CPT not compared (the
    states of P changed)`, naming the first such parent;
  - otherwise one line `~ P(X=x | A=a, ...): old -> new` for every CPT entry
    whose values differ by more than 1e-12, in column order of old's parent
    order, then state order; entries are matched by state names.

**Conclusions** (`diff.conclusions`, a list of `(text, old, new)`):

- Without `queries`: `P(X=x)` for every state of every variable in both with
  the same states, in old's order.
- With `queries` (strings as in §6, without the `P(...)` wrapper or with
  it): each query's result is expanded into one point query per entry of
  its `Distribution`, written `P(A=a, B=b | conditions)`, with conditions as
  `do(...)` first, then evidence, in the order given. A query that is not
  valid in one of the networks is a `ValueError` saying which one.
- `old`/`new` are the probabilities in each network, or `None` when the
  evidence is impossible there.
- Listed: those where exactly one side is `None`, or both are numbers with
  |new - old| > `threshold`. Sorted by |new - old| largest first (a `None`
  side counts as larger than any number), ties in query order. Differences
  are rounded to 12 decimal places first, so floating-point noise never
  counts as a change.

`bool(diff)` is True when structure or conclusions is non-empty. `str(diff)`
is a readable report. The command prints it and exits with 0 when the
networks have no differences, 1 when they do and 2 on an error (bad file,
bad query), with the message on stderr.

**Other commands**, each reading the file as above, printing the result and
exiting 0, or 2 with the message on stderr on an error:

- `bayesq query FILE QUERY` prints `net.P(QUERY)`: a point query as
  `P(...) = ` and the number rounded to 4 decimals, a distribution as its
  table (§2).
- `bayesq explain FILE QUERY [--samples N] [--seed S]`, where QUERY is
  `T=t | evidence` (do(...) allowed), prints `net.explain(...)` (§9).

Tests: `test_diff.py` (conclusions against brute force in both networks,
each structure rule on hand-made pairs, threshold and sorting, the command's
output and exit codes; `query` and `explain` output against the Python
API).

## 14. Decisions

One decision, made after observing `evidence`, with additive utilities.

**Decision.** `D` is a variable of the network; its states are the actions.
Taking action `a` is the intervention `do(D=a)` (§3): D's CPT says how D
happens when nobody decides, and is not used.

**Utility.** `utility` is a dict of parts, `{key: table}`. A key is a
variable name, or a tuple of names; its table maps a state (or a tuple of
states, in the key's order) to a number. A state left out of a table is
worth 0. Variables and states must exist (`ValueError`), and so must the
names in tuple keys (no repeats). The total utility of a full assignment x
is the sum over parts of `table[x restricted to key]`.

**Expected utility.** For each action a,

    EU(a) = Σ_parts Σ_s table[s] · P(key=s | do(D=a), e)

`net.decide(D, utility, evidence=None)` → a `Decision` with

- `expected`: `{action: EU(action)}` for every state of D, in state order;
- `best`: the action with the largest EU; EUs equal to 12 decimal places
  count as ties, which go to the first action in state order.

`str(decision)` lists the actions with their EUs, best first.

**Information before deciding.** Evidence must be observed *before* the
decision, so it cannot be D or a descendant of D (`ValueError`). Evidence
that is impossible is a `ValueError` (§2). If P(key=s | do(D=a), e) cannot
be computed because the evidence is impossible under do(D=a), that is also a
`ValueError`. (With evidence only on non-descendants of D, P(e | do(D=a)) =
P(e), so this does not happen when e is possible.)

**Value of information.** The expected value of observing a variable V
before deciding (value of perfect information, Howard 1966):

    VOI(V) = Σ_v P(V=v | e) · max_a EU(a | e, V=v)  -  max_a EU(a | e)

with EU(a | e, V=v) as above with V=v added to the evidence; outcomes v with
P(V=v | e) = 0 are skipped. VOI(V) ≥ 0 always.

`net.value_of_information(D, utility, evidence=None, candidates=None)` →
`[(variable, value), ...]`, sorted by value, largest first; values equal to
12 decimal places keep definition order. Candidates default to every variable
that is not D, not a descendant of D and not in the evidence; given
candidates must satisfy the same and are listed in their own order before
sorting.

Tests: `test_decisions.py` (expected utilities against brute force with
do(), a hand-worked treatment decision, ties, VOI against brute force and
its properties: never negative, zero for a variable unconnected to the
rest of the network, and for a variable that is a perfect copy of the only
uncertain cause equal to the hand-computed value of knowing that cause).

## 15. Time series

A **dynamic Bayesian network** (Dean & Kanazawa 1989; Murphy 2002) repeats
one time step. `DynamicBayesNet(transition, initial=None)`.

**Transition.** `transition` is a network spec (§1) for one time step t. A
parent written `X[t-1]` is variable X at the previous step; any other parent
is in the same step. Only the previous step can be referred to (first
order). Names must not contain `[` or `]`.

**Initial step.** At t = 0 there is no previous step. `initial` gives specs
for step 0, with same-step parents only. A variable with a `[t-1]` parent
must have one (`ValueError` otherwise). For any other variable it is
optional: without it, step 0 uses the transition spec.

**States.** A variable's `states` may be given in either spec; if both give
them they must be equal. They are then used for both.

**Unrolling.** `dbn.unroll(T)` (T ≥ 1) is the `BayesNet` over the
variables `X[t]` for t = 0..T-1, where step 0 uses the initial specs and
every later step t uses the transition specs with `X[t-1]` renamed to
`X[{t-1}]` and same-step parents `Y` renamed to `Y[{t}]`. Variables are in
order of t, then definition order (initial-only specs are not allowed: every
variable is in `transition`). All network checks (§1) apply; the
constructor already unrolls two steps to report errors early. The unrolled
network is an ordinary `BayesNet`: every query of §2-§14 works on it, e.g.
`net.P("Rain[3]=yes | Umbrella[0]=yes")`.

**Observations.** The methods below take `observations`, a list with one
dict per step (`{variable: state}`; `{}` for a step with nothing seen;
`None` values are ignored), so T = len(observations) ≥ 1. With
`net = dbn.unroll(T)` and `e` all the observations as evidence on `net`:

- `dbn.filter(target, observations)`: the list over t of
  P(target[t] | observations up to and including step t). Without the later
  steps it is what was known at the time.
- `dbn.smooth(target, observations)`: the list over t of P(target[t] | e).
- `dbn.most_likely(target, observations)`: the list over t of the states of
  target[t] in the most likely joint sequence, `net.predict([target[0],
  ..., target[T-1]], e)` (Viterbi when the other variables are observed).
- `dbn.forecast(target, observations, steps)`: the list over k = 1..steps of
  P(target[T-1+k] | e), computed in `dbn.unroll(T + steps)`.

`target` is a variable name; results are `Distribution`s over the
variable's own name (not `X[t]`), or its states for `most_likely`. Unknown
variables, unknown states and observations of a target at the same step
are `ValueError`s, as is impossible evidence (§2).

**Learning.** `dbn.fit(sequences, pseudo_count=0)` learns every CPT from
complete sequences (a list of lists of row dicts) and returns the
DynamicBayesNet. Counting and smoothing are as in §8, with each CPT's counts
pooled over the steps it is used at:

- a variable's initial CPT from step 0 of every sequence,
- its transition CPT from every step t ≥ 1,
- a variable without an initial spec (same CPT at every step) from every
  step t ≥ 0.

States without `states` are the values found anywhere in the data, sorted.

**Hidden Markov models.** `DynamicBayesNet.hmm(start, transition,
emission, hidden_states=None, observed_states=None, hidden='Hidden',
observed='Observed')` builds the DBN `Hidden[t-1] → Hidden → Observed`.
`start[i]` = P(Hidden[0] = i), `transition[i][j]` = P(Hidden[t] = j |
Hidden[t-1] = i) and `emission[i][k]` = P(Observed = k | Hidden = i): rows
sum to 1, as in hmmlearn. States default to `0, 1, ...`.

Tests: `test_dynamic.py` (unrolling against hand-built networks, the
umbrella world of Russell & Norvig, filtering and smoothing against an
independent forward-backward implementation, most_likely against
brute-force enumeration of sequences, forecasts against matrix powers, fit
against hand counts, hmm against the equivalent DBN, errors).

## 16. Identifiability: can the data answer a do() question?

`do()` (§3) always gives an answer from the network's CPTs. When some
variables are **hidden** (never observed in the data, §8), their CPTs are
guesses, and an interventional answer may depend on those guesses: two
networks that agree on every observed probability can disagree about
P(y | do(x)). The answer is **identifiable** when that cannot happen: when
the graph forces every network that agrees on the observed variables to
give the same answer.

`net.identifiable(query, hidden=None)` → `bool`. `query` is a string as in
§6 (states may be left out; only the variables matter): targets Y, `do(...)`
variables X, evidence Z. `hidden` is a list of variable names; by default the
variables the last `fit` found missing from every row (`net.hidden`, `[]` for
a network that was not fitted or had none). Y, X and Z must be disjoint, and
none of them hidden (`ValueError`). With no hidden variables, or no `do`,
the answer is `True`.

**Algorithm.** The graph is projected onto the observed variables (Verma
1993): A → B when a directed path from A to B has only hidden variables
inside it; A ↔ B when some hidden variable has directed paths to both A and
B with only hidden variables inside them. Then:

- P(y | do(x)) is decided by the ID algorithm of Shpitser & Pearl (2006),
  which is complete: it fails exactly when the effect is not identifiable.
- P(y | do(x), z) by IDC (Shpitser & Pearl 2006): while some Z ∈ z is
  d-separated from Y given X and the rest of z in the graph with the arrows
  into X and out of Z removed, move it from z to x; then the answer is
  identifiable exactly when P(y, z | do(x)) is. The d-separation is checked
  in the full graph, hidden variables included.

**Experiments.** `identifiable(query, hidden=None, experiments=None)`:
`experiments` is a list of sets of variables intervened on together in the
data, by default `net.experiments`. A question whose `do()` variables are
exactly one of those sets is identifiable: those rows measure it directly.
(This is sound but not complete: experiments can also help through the ID
algorithm in other ways, see Bareinboim & Pearl 2012, which is not done.)

**Warning.** When a network has `hidden` variables, `P`, `predict` and
`predict_proba` with `do` give a `UserWarning` if the question is not
identifiable: the number shown depends on the guessed CPTs of the hidden
variables.

Tests: `test_identify.py` (on random networks with hidden variables: every
question the function calls identifiable is checked by evaluating the ID or
IDC formula, written independently in the test, on the observed
distribution alone and comparing with the truncated factorisation in the full
network; the two implementations agree on which questions fail; textbook
cases: back-door, front-door, the bow, Napkin, instrument, and the
conditional cases; the warning; errors; experiments making the bow
identifiable).

## 17. Uncertain probabilities: credible intervals

A CPT column can say how sure it is: "about 0.3, **from 40 cases**". A column
p = (p_1, ..., p_k) with case count n ≥ 0 stands for the Dirichlet
distribution with concentration n·p_i on the entries with p_i > 0 (a Beta
for two states); entries with p_i = 0 stay 0. Its mean is p, so every point
answer (`P`, `predict`, ...) is unchanged. A column with n = 0 is the flat
Dirichlet(1, ..., 1) over all states (nothing known). A column without a
case count is certain.

**Giving case counts.**

- In a spec (§1): `'cases'` is one number ≥ 0 for every column, or a list
  with one number or `None` (certain) per column, in the column order of
  `values`. A wrong length, a negative number or `cases` without a CPT is a
  `ValueError`.
- In `.bn` (§12): a probability line may end with `from N`:
  `P(Rain=yes) = 0.2 from 40`. N is a decimal number ≥ 0 and applies to that
  line's column; several lines of one column may each give it only if they
  give the same N. `to_bn()` writes `from N` on every column that has one
  (as an integer when N is whole, else as a `repr` float).
- By `fit` (§8): every column gets n = N(u) + k·α, the denominator of its
  formula (expected counts under EM, where this ignores the extra
  uncertainty from the missing values). With α > 0 this is exactly the
  Bayesian posterior Dirichlet(N(x, u) + α).

`net.cases` is a dict from each variable with case counts to its list (one
entry per column, `None` for a certain column).

**Intervals.** `net.interval(query, level=0.9, samples=1000, seed=0)` →
`(low, high)` for a point query as in §6 (states on every target; `do(...)`
allowed). It draws `samples` networks: `rng = numpy.random.default_rng(seed)`;
for each sample, for each variable with case counts in definition order, for
each column in column order with a count n: `rng.dirichlet(n·p)` over the
entries with p > 0 if n > 0, else `rng.dirichlet(ones(k))`. It answers the
query in each and returns the central interval, `numpy.quantile` of the
answers at (1 - level)/2 and (1 + level)/2. A sample in which the evidence
is impossible (a tiny concentration can draw an exact 0) is left out; if all
are, `ImpossibleEvidence`. With no case counts anywhere both ends equal
`P(query)`. `level` must be in (0, 1) and `samples` an int ≥ 2.

**Command line.** `bayesq query` adds the interval to a point answer when the
network has case counts: `P(...) = 0.4123 (90% credible interval 0.3100 to
0.4800)`.

Tests: `test_uncertain.py` (an independent sampler following the spec with
the same seed, Beta quantiles from scipy for single columns given by hand
and learned by `fit`, certain networks, `.bn` round trips with `from`, the
command, errors).

## 18. The MCP server

`bayesq mcp [PATH ...]` serves networks to AI agents over the Model Context
Protocol: JSON-RPC 2.0 on stdin/stdout, one message per line (MCP's stdio
transport). Each PATH is a `.bn` or `.bif` file, or a directory whose `.bn`
and `.bif` files (not recursive) are all loaded. A model is named by its file
name without the extension; two models with the same name, or a file that
does not load, stop the command before it serves (exit 2, message on
stderr). Nothing but protocol messages is written to stdout.

**Protocol.** `initialize` answers with the client's `protocolVersion` if it
is one of 2024-11-05, 2025-03-26, 2025-06-18 or 2025-11-25, else the newest
of those; `capabilities` `{"tools": {}}`; and `serverInfo` `{"name":
"bayesq", "version": bayesq.__version__}`. `ping` answers `{}`. `tools/list`
lists the tools below with JSON Schema inputs. `tools/call` runs one. A
notification (a message without `id`) gets no answer. Errors: unparseable
JSON -32700, a message that is not a request -32600, an unknown method
-32601, an unknown tool or arguments that don't fit its schema -32602.

**Tool results.** A tool's result is one `text` content item holding JSON
(indented), plus the same value as `structuredContent`. A mistake in what
the tool was asked (an unknown model, a bad query, impossible evidence) is a
result with `isError: true` and the error message as its text, so the agent
can read it and retry.

**Tools.** Queries are strings in the notation of §6; `given` is a list of
conditions in the same notation, `"A=x, do(B=y)"`. States in results are
written as in the network.

- `list_models()` → `[{name, variables, source}]`, `source` being the file
  or `"defined"`.
- `describe_model(model)` → `{name, variables: [{name, states, parents}],
  bn}`, with `bn` the network as `.bn` text (§12), and `hidden`,
  `experiments` and `cases` when not empty.
- `define_model(name, bn, replace=false)` → as `describe_model`, after
  parsing `bn` as `.bn` text; the model lasts as long as the server. An
  existing name is an error unless `replace`.
- `query(model, query)` → `{query, answer}`: a number for a point query,
  else `{state: probability}` (states joined by ", " for several targets).
  A point query on a network with case counts adds `interval` (§17, level
  0.9).
- `explain(model, query)`, query `T=t | ...` → `{prior, posterior, unit,
  total, contributions: {variable: value}, text}`, `text` being the printed
  explanation (§9); `stderr` when sampled.
- `what_to_check(model, query, candidates=null)`, query `T | ...` →
  `[{variable, bits}]`, most informative first (§10).
- `sensitivity(model, query, top=10)` → `[{parameter, sensitivity}]`, the
  `top` largest (§11).
- `connected(model, x, y, given=[])` → `{d_separated, path}`, `path` the
  active trail or null (§5).
- `identifiable(model, query, hidden=[])` → `{identifiable, hidden}` (§16),
  with `hidden` the variables to treat as never observed.
- `decide(model, decision, utility, given="")`, `utility` `{variable:
  {state: number}}` → `{best, expected: {action: utility}, worth_observing:
  [{variable, value}]}` (§14).

Tests: `test_mcp.py` (a raw JSON-RPC client over a subprocess: the
handshake, every tool's result against the Python API, errors and
notifications; and the official `mcp` Python SDK as an independent client
when it is installed).
