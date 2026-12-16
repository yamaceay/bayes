# bayesq semantics

What every operation computes, defined precisely enough to test. Each
definition below names the tests that check it and the oracle they check it
against. If the code and this document disagree, that is a bug in one of them.

Notation: a model has variables V = {V1..Vn}. Each Vi has states 0..ki-1,
parents pa(Vi) and a CPT P(Vi | pa(Vi)).

## 1. Model

**Input.** `BayesModel.given([{'variable', 'values' | 'cpt', 'evidences'?, 'states'?}, ...])`.
Variables may be listed in any order.

**States.** `states` lists a variable's states in order. Each must be a `str`
or an `int` (not `bool`), with no two equal and no two with the same `str()`
(so `1` and `'1'` cannot both be states). Without `states`, a variable's
states are `0, 1, ..., k-1`. Everywhere a state is given (evidence, `do`,
`get_value`, `P("...")`), it must be one of these values exactly: with
`states=['no', 'yes']`, `'yes'` is valid and `1` is not. Ints match ints
(numpy integers included); `1.0` and `True` match nothing.

**`values`** has one row per state and one column per combination of parent
states, the last parent changing fastest (the pgmpy `TabularCPD` layout).

**`cpt`** is the same table written by name; exactly one of `values` and
`cpt` must be given.

- A **distribution** is a list with one probability per state, in order, or
  a dict from state to probability. A dict may leave out **at most one**
  state, which then gets 1 minus the others' sum; that sum may exceed 1 by at
  most 1e-9 (rounding), and the left-out state then gets 0.
- For a variable **without parents**, `cpt` is one distribution.
- For a variable **with parents**, `cpt` is a dict from parent states to a
  distribution. The key is a tuple of parent states in `evidences` order;
  with one parent it may also be the bare state. Every combination must
  appear exactly once (`'no'` and `('no',)` are the same key).

Without `states`, a variable defined by `cpt` needs at least one
distribution written as a list; its length gives the number of states.

`cpt` is turned into `values` and then validated exactly like `values`.

**Inspection.** `model.nodes[v]` is v's states, `model.parents(v)` its parents
in column order, and `model.values(v)` its CPT in the `values` layout.

**Validity.** A model is rejected with `ValueError` when:

- a variable is defined twice, or a parent is not defined;
- the parent graph has a cycle (the message names it);
- `values` is not a 2-D table of shape (k, product of parent cardinalities);
- any entry is negative;
- any column sums to something other than 1 within `atol=0.01`, the same
  tolerance pgmpy uses. Columns are **not** renormalised (pgmpy does not
  either), so a column summing to 0.995 is used as given.

**Joint distribution.** P(v) = Π_i P(vi | pa_i). Every query below is defined
in terms of this product (or the truncated product of section 3).

## 2. Observational query: P(Q | E=e)

`model.when(Q, e).then()`

P(Q=q | E=e) = Σ_{h} P(q, e, h) / P(e), summing over all states h of the
variables not in Q or E.

- **P(e) = 0** raises `ValueError` (the conditional is undefined). pgmpy 0.x
  returned NaN and pgmpy 1.x returns an unnormalised wrong answer; both are
  rejected here.
- **No evidence** gives the marginal (or joint marginal) of Q.
- **Result.** A `Factor` over Q, **in the order Q was given**. It has
  `variables`, `cardinality`, `values` (an ndarray of shape `cardinality`),
  `state_names` and `get_value(**assignment)`, and it prints exactly like a
  pgmpy `DiscreteFactor`. These match pgmpy's result for the same query.
- **Arguments.** Q must be non-empty without repeats; every name must exist;
  Q and E must not overlap; every evidence state must exist.

Algorithm: variable elimination after removing barren nodes (variables that
are not ancestors of Q ∪ E sum out to 1 and are dropped). Neither step changes
the answer; the elimination order only changes speed.

Tests: `test_engine.py` (against brute-force enumeration of the joint, the
definition itself), `test_pgmpy_parity.py` (against pgmpy on random networks
and the bnlearn networks).

## 3. Interventional query: P(Q | do(X=x), E=e)

`model.when(Q, e).do({X: x}).then()`

The model is read as a causal Bayesian network: every edge is a direct causal
effect and there are no hidden common causes. Under that assumption
intervening on X replaces X's mechanism with the constant x and leaves every
other CPT unchanged. This is the **truncated factorisation** (Pearl,
*Causality*, 2nd ed., 2009, eq. 3.10; Pearl, Glymour & Jewell, *Causal
Inference in Statistics: A Primer*, 2016, §3.2):

    P_x(v) = Π_{i : Vi ∉ X} P(vi | pa_i)   evaluated at X = x
             (and 0 for any v that disagrees with x)

Evidence is conditioned on **after** the intervention, in the same world:

    P(Q=q | do(X=x), E=e) = Σ_h P_x(q, e, h) / P_x(e)

- **P_x(e) = 0** raises `ValueError`, as in section 2.
- **Ancestors of X are unaffected**: P(A | do(X=x)) = P(A) for any A that is
  not a descendant of X. This is a valid query and is answered.
- **Roots**: if X has no parents, P(Q | do(X=x), e) = P(Q | X=x, e).
- X must not overlap Q or E (`ValueError`); every state must exist.

**Why no do-calculus engine is needed.** The three rules of do-calculus and
the ID algorithm decide whether a causal effect can be computed *from
observational data when some variables are hidden*. In a bayesq model every
variable and every CPT is known, so every interventional query is identified
and the truncated factorisation computes it exactly. Do-calculus would only
re-derive the same number by a longer route. If hidden variables are added
later, identification becomes necessary and gets its own section.

**Differences from pgmpy `CausalInference.query`**, both checked in tests:

1. pgmpy rejects querying an ancestor of the intervention ("Invalid causal
   query"); bayesq answers it (it is the unchanged marginal).
2. With evidence and a do-variable that has parents Z, pgmpy computes
   Σ_z P(Q | x, z) · P(z | e), which drops e from the first term and
   conditions z on e in the pre-intervention world. That is not
   P(Q | do(x), e) in general. bayesq follows the definition above and agrees
   with brute-force enumeration of P_x. Without evidence the two agree.

Tests: `test_causal.py` (against brute force of the truncated product, the
hand-computed kidney-stone example, the adjustment formula, the properties
above, and pgmpy where pgmpy is correct).

## 3a. Most likely assignment

`result.map()` on the result of any query (observational or
interventional) returns a dict giving, for each queried variable, its state
in the single most probable **joint** assignment:

    argmax_q P(Q=q | do(X=x), E=e)

Variables not in Q are summed out first (this is "marginal MAP" over Q; it
equals the most probable explanation when Q is every variable not in E or X).
The joint argmax can differ from taking each variable's own most likely
state. Ties go to the first assignment in the order of Q and of each
variable's states. Matches pgmpy `VariableElimination.map_query` whenever the
maximum is unique.

Tests: `test_named.py` (against brute force, pgmpy, and a hand-made case where
the joint and per-variable answers differ).

## 4. Counterfactuals (not supported)

Counterfactuals ("would the grass be wet had it not rained, given that it
did rain and the grass is wet?") are not determined by CPTs: two models with
identical CPTs can give different counterfactual answers (Pearl 2009, §1.4.4).
They need structural equations or response-function assumptions. bayesq does
not offer them until a model can carry that information; it does not
approximate them.

## 5. d-separation

`model.d_separated(X, Y, given=Z)` → `bool`

True exactly when every path between a node in X and a node in Y is blocked
by Z in the model's graph (Pearl 1988; Koller & Friedman 2009, Def. 3.7),
computed with the reachability algorithm (Koller & Friedman, Alg. 3.1).

- It is a property of the **graph**, which is why it is not called
  `independent`. If it returns True, X ⊥ Y | Z in every distribution with
  these parents, including this model's. If it returns False, X and Y are
  dependent given Z for almost all CPTs, but particular CPT values can still
  make them independent.
- X, Y and Z must be disjoint and non-empty except Z (`ValueError`).

Tests: `test_dseparation.py` (against `networkx.is_d_separator`, textbook
chain/fork/collider cases, and a check that d-separation implies numerical
independence in the brute-force joint).

## 6. Probability strings

`model.P("...")` evaluates a query written in Bayes notation:

    P   := ['P('] query ['|' cond (',' cond)*] [')']
    query := item (',' item)*
    item  := name | name '=' state
    cond  := name '=' state | 'do(' name '=' state (',' name '=' state)* ')'

- If **every** query item has a state, the result is that probability, a
  `float`: `P("Rain=yes | GrassWet=wet")` is P(Rain=yes | GrassWet=wet).
- If **no** query item has a state, the result is the distribution, a
  `Factor`: `P("Rain | GrassWet=wet")`.
- Mixing the two, or a condition without a state, is a `ValueError`.
- Each part is split at the **first** `=`, and names and states are matched
  after trimming spaces. A state is matched by its `str()`, so states
  `0, 1` are written `X=1`. Names and states used in strings must not contain
  `,`, `|`, `(` or `)`, and names must not contain `=`; use `when()` for
  those.
- `P(s)` gives the same number as the equivalent `when(...).do(...).then()`
  call; all argument checks of sections 2-3 apply.

Tests: `test_named.py`.

## 7. BIF files

`BayesModel.read_bif(path)` (`.gz` allowed) and `BayesModel.parse_bif(text)`
read the Bayesian Interchange Format used by the bnlearn repository:

- `variable NAME { type discrete [ k ] { s1, ..., sk }; }` gives the states
  in order; `property` lines and the `network` block are ignored;
- `probability ( X ) { table p1, ..., pk; }` for a variable without parents;
- `probability ( X | A, B ) { (a, b) p1, ..., pk; ... }` one line per parent
  combination; parents in the order given; every combination must appear;
- `//` and `/* */` comments are ignored.

`table` for a variable with parents and `default` lines are rejected rather
than guessed: no bundled bnlearn file uses them, so there is nothing to check
their column order against.

States are kept as strings and parents keep their order. Tests:
`test_bif.py` (every bnlearn network bundled with pgmpy, 24 files, against
pgmpy's reader: same variables, states, parents and CPT values).
