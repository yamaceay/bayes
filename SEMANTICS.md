# bayesq semantics

What every operation computes, defined precisely enough to test. Each
definition below names the tests that check it and the oracle they check it
against. If the code and this document disagree, that is a bug in one of them.

Notation: a model has variables V = {V1..Vn}. Each Vi has states 0..ki-1,
parents pa(Vi) and a CPT P(Vi | pa(Vi)).

## 1. Model

**Input.** `BayesModel.given([{'variable', 'values', 'evidences'?}, ...])`.
`values` has one row per state of the variable and one column per combination
of parent states, the last parent changing fastest (the pgmpy `TabularCPD`
layout). Variables may be listed in any order.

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
