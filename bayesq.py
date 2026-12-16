"""bayesq: query Bayesian networks the way you write them, P(X | e).

    model = BayesModel.given([...])                      # define the network
    model.P("Rain=yes | GrassWet=wet")                   # a probability
    model.P("GrassWet | do(Sprinkler=on)")               # an interventional distribution
    model.when(['X'], {'E': 1}).then()                   # the same, step by step
    model.d_separated('A', 'B', given='C')               # graph independence

What each operation computes is defined in SEMANTICS.md. The engine is exact
variable elimination over numpy arrays.
"""
from __future__ import annotations

import gzip
import itertools
import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

__all__ = ["BayesModel", "BayesModelInstance", "Query", "BayesItem", "Factor"]

State = Any  # a str or an int
_Table = Tuple[Tuple[str, ...], np.ndarray]  # (variables, array with one axis per variable)


class Factor:
    """A distribution over `variables`: `values[i, j, ...]` is the probability
    of their i-th, j-th, ... states. Prints like a pgmpy DiscreteFactor."""

    def __init__(self, variables: Sequence[str], values: np.ndarray,
                 state_names: Mapping[str, List[State]] | None = None):
        self.variables = list(variables)
        self.values = np.asarray(values, dtype=float)
        self.cardinality = np.array(self.values.shape, dtype=int)
        state_names = state_names or {}
        self.state_names = {v: list(state_names.get(v, range(c)))
                            for v, c in zip(self.variables, self.values.shape)}

    def get_value(self, **assignment: State) -> float:
        """The probability of one full assignment, e.g. `get_value(Rain='yes')`."""
        if set(assignment) != set(self.variables):
            raise ValueError(f"get_value needs exactly the variables {self.variables}; got {sorted(assignment)}")
        index = []
        for v in self.variables:
            i = _state_index(self.state_names[v], assignment[v])
            if i is None:
                raise ValueError(_not_a_state(v, assignment[v], self.state_names[v]))
            index.append(i)
        return float(self.values[tuple(index)])

    def __str__(self) -> str:
        header = [*self.variables, f"phi({','.join(self.variables)})"]
        rows = [
            [*(f"{v}({self.state_names[v][i]})" for v, i in zip(self.variables, idx)), f"{self.values[idx]:.4f}"]
            for idx in np.ndindex(*self.values.shape)
        ]
        return _grid(header, rows)

    def __repr__(self) -> str:
        scope = ", ".join(f"{v}:{c}" for v, c in zip(self.variables, self.cardinality))
        return f"<Factor representing phi({scope})>"


def _grid(header: List[str], rows: List[List[str]]) -> str:
    """A table in the layout of tabulate's "grid" format, as pgmpy prints it:
    text columns left-aligned, the number column right-aligned, and each
    column at least two wider than its header."""
    widths = [max(len(h) + 2, *(len(r[i]) for r in rows)) for i, h in enumerate(header)]
    last = len(header) - 1

    def line(cells):
        return "| " + " | ".join(
            c.rjust(w) if i == last else c.ljust(w) for i, (c, w) in enumerate(zip(cells, widths))
        ) + " |"

    def rule(ch):
        return "+" + "+".join(ch * (w + 2) for w in widths) + "+"

    out = [rule("-"), line(header), rule("=")]
    for r in rows:
        out += [line(r), rule("-")]
    return "\n".join(out)


class BayesItem:
    """The result of one query: P(variables | do(...), evidences) and its distribution."""

    def __init__(self, variables: List[str], evidences: Dict[str, State], cpd: Factor | None = None,
                 do: Dict[str, State] | None = None):
        self.variables = list(variables)
        self.evidences = dict(evidences)
        self.do = dict(do or {})
        self.cpd = cpd

    def map(self) -> Dict[str, State]:
        """The most probable joint assignment of the queried variables
        (SEMANTICS.md §3a). Ties go to the first assignment."""
        values = self.cpd.values
        best = np.unravel_index(int(np.argmax(values)), values.shape)
        return {v: self.cpd.state_names[v][int(i)] for v, i in zip(self.cpd.variables, best)}

    def notation(self) -> str:
        conditions = []
        if self.do:
            conditions.append(f"do({', '.join(f'{k}={v}' for k, v in self.do.items())})")
        conditions += [f"{k}={v}" for k, v in self.evidences.items()]
        inner = ", ".join(self.variables)
        if conditions:
            inner += " | " + ", ".join(conditions)
        return f"P({inner})"

    def __str__(self) -> str:
        text = self.notation()
        if self.cpd is not None:
            text += f" \n{self.cpd}"
        return f"{text}\n"

    def __repr__(self) -> str:
        return f"<BayesItem {self.notation()}>"


class Query:
    """An unevaluated query. `when()` and `do()` return new ones, so earlier
    queries and results never change."""

    def __init__(self, model: BayesModelInstance, variables: List[str], evidences: Dict[str, State],
                 do: Dict[str, State] | None = None):
        self._model = model
        self.variables = tuple(variables)
        self.evidences = dict(evidences)
        self.interventions = dict(do or {})

    def do(self, interventions: Mapping[str, State]) -> Query:
        """Intervene: set each variable to a state, cutting it off from its
        causes. Gives P(variables | do(interventions), evidences)."""
        if not isinstance(interventions, Mapping):
            raise TypeError(
                "do() takes a mapping from variable to the state it is set to, e.g. {'Sprinkler': 'on'}; "
                f"got {type(interventions).__name__} {interventions!r}"
            )
        self._model._check_states(interventions)
        twice = [v for v in interventions if v in self.interventions]
        if twice:
            raise ValueError(f"{twice} is intervened on twice")
        clash = [v for v in interventions if v in self.variables or v in self.evidences]
        if clash:
            raise ValueError(f"cannot query or observe an intervened variable: {clash}")
        return Query(self._model, list(self.variables), self.evidences, {**self.interventions, **interventions})

    def then(self) -> BayesItem:
        """Run inference and return the result."""
        m = self._model
        values = m._infer(list(self.variables), m._check_states(self.evidences), m._check_states(self.interventions))
        factor = Factor(self.variables, values, {v: m.nodes[v] for v in self.variables})
        return BayesItem(list(self.variables), self.evidences, factor, self.interventions)

    def __repr__(self) -> str:
        return f"<Query {BayesItem(list(self.variables), self.evidences, do=self.interventions).notation()}>"


class BayesModelInstance:
    """A validated Bayesian network, ready to be queried."""

    def __init__(self, nodes: Dict[str, List[State]], edges: List[tuple], cpts: Dict[str, _Table]):
        self.nodes = nodes  # variable -> its states, in order
        self.edges = edges
        self._cpts = cpts
        self._parents = {v: list(cpts[v][0][1:]) for v in nodes}
        self._children: Dict[str, List[str]] = {v: [] for v in nodes}
        for parent, child in edges:
            self._children[parent].append(child)

    # Queries

    def when(self, variables: Sequence[str] | str, evidences: Mapping[str, State] | None = None) -> Query:
        """Ask for P(variables | evidences). Returns a new `Query`; call `.then()` on it."""
        variables = _as_list(variables)
        if evidences is None:
            evidences = {}
        if not isinstance(evidences, Mapping):
            raise TypeError(
                "evidences must map each observed variable to its observed state, "
                f"e.g. {{'Rain': 'yes'}}; got {type(evidences).__name__} {evidences!r}"
            )
        if not variables:
            raise ValueError("when() needs at least one variable to query")
        for name in variables:
            self._require_variable(name)
        self._check_states(evidences)
        if len(set(variables)) != len(variables):
            raise ValueError(f"a variable is queried twice: {variables}")
        overlap = [v for v in variables if v in evidences]
        if overlap:
            raise ValueError(f"cannot query a variable that is also evidence: {overlap}")
        return Query(self, variables, dict(evidences))

    def then(self):
        raise TypeError("call when(...) before then(): model.when(['X'], {'E': 1}).then()")

    def P(self, text: str) -> float | Factor:
        """Evaluate a query written in Bayes notation (SEMANTICS.md §6):
        `P("Rain=yes | GrassWet=wet")` is a float, `P("Rain | GrassWet=wet")`
        a Factor, and `do(...)` may appear among the conditions."""
        query, assignment = self._parse(text)
        factor = query.then().cpd
        return factor.get_value(**assignment) if assignment else factor

    def d_separated(self, x: Sequence[str] | str, y: Sequence[str] | str,
                    given: Sequence[str] | str = ()) -> bool:
        """Whether x and y are d-separated by `given` in the network's graph.
        True means x and y are independent given `given` for any CPTs on
        this graph (see SEMANTICS.md §5)."""
        xs, ys, zs = _as_list(x), _as_list(y), _as_list(given)
        if not xs or not ys:
            raise ValueError("d_separated() needs at least one variable on each side")
        for name in [*xs, *ys, *zs]:
            self._require_variable(name)
        if len(set(xs) | set(ys) | set(zs)) != len(xs) + len(ys) + len(zs):
            raise ValueError(f"x, y and given must not overlap: {xs}, {ys}, {zs}")
        return not (_reachable(set(xs), set(zs), self._parents, self._children) & set(ys))

    # Inspection

    def parents(self, variable: str) -> List[str]:
        """The parents of `variable`, in the order its CPT columns use."""
        self._require_variable(variable)
        return list(self._parents[variable])

    def values(self, variable: str) -> np.ndarray:
        """The CPT of `variable` in the `values` layout: one row per state,
        one column per combination of parent states (last parent fastest)."""
        self._require_variable(variable)
        table = self._cpts[variable][1]
        return table.reshape(table.shape[0], -1).copy()

    # Internals

    def _require_variable(self, name: str) -> None:
        if name not in self.nodes:
            raise ValueError(f"unknown variable {name!r}; the model has {list(self.nodes)}")

    def _check_states(self, assignment: Mapping[str, State]) -> Dict[str, int]:
        """Validate {variable: state} and return {variable: state index}."""
        indices = {}
        for name, state in assignment.items():
            self._require_variable(name)
            i = _state_index(self.nodes[name], state)
            if i is None:
                raise ValueError(_not_a_state(name, state, self.nodes[name]))
            indices[name] = i
        return indices

    def _parse(self, text: str) -> Tuple[Query, Dict[str, State]]:
        s = text.strip()
        if s.startswith("P(") and s.endswith(")") and _balanced(s[2:-1]):
            s = s[2:-1]
        if not _balanced(s):
            raise ValueError(f"unbalanced parentheses in {text!r}")
        parts = _split_top(s, "|")
        if len(parts) > 2:
            raise ValueError(f"a probability has at most one '|': {text!r}")
        items = [self._parse_item(item, text) for item in _split_top(parts[0], ",")]
        named = [state is not None for _, state in items]
        if any(named) and not all(named):
            raise ValueError(f"give either every query variable a state or none: {text!r}")
        evidence: Dict[str, State] = {}
        do: Dict[str, State] = {}
        for cond in (_split_top(parts[1], ",") if len(parts) == 2 else []):
            cond = cond.strip()
            target = evidence
            if cond.startswith("do(") and cond.endswith(")"):
                target, assignments = do, _split_top(cond[3:-1], ",")
            else:
                assignments = [cond]
            for a in assignments:
                name, state = self._parse_item(a, text)
                if state is None:
                    raise ValueError(f"condition {name!r} needs a state, e.g. {name}={self.nodes[name][0]}: {text!r}")
                if name in evidence or name in do:
                    raise ValueError(f"{name!r} appears twice in the conditions: {text!r}")
                target[name] = state
        query = self.when([name for name, _ in items], evidence)
        if do:
            query = query.do(do)
        return query, {name: state for name, state in items if state is not None}

    def _parse_item(self, item: str, text: str) -> Tuple[str, State | None]:
        name, eq, token = item.partition("=")
        name, token = name.strip(), token.strip()
        if not name or (eq and not token):
            raise ValueError(f"empty variable or state in {text!r}")
        self._require_variable(name)
        if not eq:
            return name, None
        for state in self.nodes[name]:
            if str(state) == token:
                return name, state
        raise ValueError(_not_a_state(name, token, self.nodes[name]))

    def _infer(self, query: List[str], evidence: Dict[str, int], do: Dict[str, int]) -> np.ndarray:
        """P(query | do, evidence) as an array with one axis per query variable,
        by the truncated factorisation (SEMANTICS.md §2-3). States are indices."""
        fixed = {**evidence, **do}

        # Only ancestors of the query and evidence matter: every other variable
        # sums out to 1. Intervened variables have no parents.
        relevant, stack = set(), [*query, *evidence]
        while stack:
            v = stack.pop()
            if v in relevant:
                continue
            relevant.add(v)
            if v not in do:
                stack.extend(self._parents[v])

        # Intervened variables lose their CPT; every variable in `fixed` is
        # sliced to its state.
        factors: List[_Table] = []
        for v in relevant:
            if v in do:
                continue
            scope, table = self._cpts[v]
            index = tuple(fixed[u] if u in fixed else slice(None) for u in scope)
            factors.append((tuple(u for u in scope if u not in fixed), table[index]))

        hidden = relevant - set(query) - set(fixed)
        while hidden:
            var = min(hidden, key=lambda h: _elimination_cost(h, factors, self.nodes))
            hidden.remove(var)
            involved = [f for f in factors if var in f[0]]
            factors = [f for f in factors if var not in f[0]]
            scope, table = _multiply(involved)
            axis = scope.index(var)
            factors.append((scope[:axis] + scope[axis + 1:], table.sum(axis=axis)))

        scope, table = _multiply(factors)
        table = np.transpose(table, [scope.index(v) for v in query])
        total = table.sum()
        if not total > 0:
            shown = ", ".join([*(f"do({k}={self.nodes[k][v]})" for k, v in do.items()),
                               *(f"{k}={self.nodes[k][v]}" for k, v in evidence.items())])
            raise ValueError(f"the evidence {shown} is impossible in this model (probability 0)")
        return table / total


class BayesModel:
    """Builds Bayesian networks."""

    @staticmethod
    def given(probs: List[Dict[str, Any]]) -> BayesModelInstance:
        """Build a network from one dict per variable (SEMANTICS.md §1).

        Each dict has 'variable' (its name), its CPT as either 'values' (one
        row per state, one column per combination of parent states, last
        parent fastest) or 'cpt' (the same by name), and optionally
        'evidences' (its parents) and 'states' (its state names).
        Variables may be listed in any order.
        """
        specs: Dict[str, Dict[str, Any]] = {}
        for prob in probs:
            variable = prob["variable"]
            if variable in specs:
                raise ValueError(f"variable {variable!r} is defined twice")
            if ("values" in prob) == ("cpt" in prob):
                raise ValueError(f"give exactly one of 'values' and 'cpt' for {variable!r}")
            specs[variable] = prob

        # First pass: every variable's states, so parents may be declared
        # after their children.
        nodes = {v: _states(v, p) for v, p in specs.items()}

        edges = []
        for variable, prob in specs.items():
            for parent in prob.get("evidences", []):
                if parent not in specs:
                    raise ValueError(f"{variable!r} depends on {parent!r}, which is not defined")
                edges.append((parent, variable))
        _require_acyclic(list(specs), edges)

        cpts = {}
        for variable, prob in specs.items():
            parents = list(prob.get("evidences", []))
            values = prob["values"] if "values" in prob else _cpt_values(variable, prob["cpt"], parents, nodes)
            cpts[variable] = _cpt(variable, values, parents, nodes)
        return BayesModelInstance(nodes, edges, cpts)

    @staticmethod
    def read_bif(path: str | os.PathLike) -> BayesModelInstance:
        """Read a network from a BIF file (`.gz` allowed); SEMANTICS.md §7."""
        path = os.fspath(path)
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            return BayesModel.parse_bif(f.read())

    @staticmethod
    def parse_bif(text: str) -> BayesModelInstance:
        """Read a network from BIF text; SEMANTICS.md §7."""
        return BayesModel.given(_parse_bif(text))


# Building a model

def _states(variable: str, prob: Mapping[str, Any]) -> List[State]:
    if "states" in prob:
        states = list(prob["states"])
        for s in states:
            if isinstance(s, (bool, np.bool_)) or not isinstance(s, (str, int, np.integer)):
                raise ValueError(f"each state of {variable!r} must be a str or an int; got {s!r}")
        states = [s if isinstance(s, str) else int(s) for s in states]
        if len({str(s) for s in states}) != len(states):
            raise ValueError(f"a state of {variable!r} is given twice: {states}")
        if "values" in prob and len(states) != len(prob["values"]):
            raise ValueError(f"{variable!r} has {len(states)} states but 'values' has {len(prob['values'])} rows")
        return states
    if "values" in prob:
        return list(range(len(prob["values"])))
    # 'cpt' without 'states': the number of states comes from a list distribution.
    cpt = prob["cpt"]
    dists = [cpt] if not prob.get("evidences") else list(cpt.values()) if isinstance(cpt, Mapping) else []
    lengths = {len(d) for d in dists if isinstance(d, (list, tuple))}
    if len(lengths) != 1:
        raise ValueError(f"give 'states' for {variable!r}, or write at least one of its distributions as a list")
    return list(range(lengths.pop()))


def _cpt_values(variable: str, cpt: Any, parents: List[str], nodes: Dict[str, List[State]]) -> List[List[float]]:
    """Turn a `cpt` written by name into the `values` layout (SEMANTICS.md §1)."""
    states = nodes[variable]
    if not parents:
        return [[p] for p in _distribution(variable, cpt, states)]
    if not isinstance(cpt, Mapping):
        raise ValueError(f"'cpt' of {variable!r} must be a dict from parent states {parents} to distributions")
    columns: Dict[Tuple[int, ...], List[float]] = {}
    for key, dist in cpt.items():
        combo = key if isinstance(key, tuple) else (key,)
        if len(combo) != len(parents):
            raise ValueError(f"'cpt' of {variable!r}: key {key!r} needs one state per parent {parents}")
        index = []
        for parent, state in zip(parents, combo):
            i = _state_index(nodes[parent], state)
            if i is None:
                raise ValueError(f"'cpt' of {variable!r}: unknown parent state {parent}={state!r}; "
                                 f"its states are {nodes[parent]}")
            index.append(i)
        if tuple(index) in columns:
            raise ValueError(f"'cpt' of {variable!r}: parent states {combo} are given twice")
        columns[tuple(index)] = _distribution(variable, dist, states)
    order = list(itertools.product(*[range(len(nodes[p])) for p in parents]))
    missing = [tuple(nodes[p][i] for p, i in zip(parents, idx)) for idx in order if idx not in columns]
    if missing:
        raise ValueError(f"'cpt' of {variable!r}: missing parent states {missing[:5]}"
                         + (f" and {len(missing) - 5} more" if len(missing) > 5 else ""))
    return np.array([columns[idx] for idx in order]).T.tolist()


def _distribution(variable: str, dist: Any, states: List[State]) -> List[float]:
    if isinstance(dist, (list, tuple, np.ndarray)):
        if len(dist) != len(states):
            raise ValueError(f"a distribution of {variable!r} needs one probability per state {states}; "
                             f"got {len(dist)}")
        return [float(p) for p in dist]
    if not isinstance(dist, Mapping):
        raise ValueError(f"a distribution of {variable!r} must be a list or a dict; got {dist!r}")
    probs: List[float | None] = [None] * len(states)
    for state, p in dist.items():
        i = _state_index(states, state)
        if i is None:
            raise ValueError(f"unknown state {state!r} of {variable!r}; its states are {states}")
        probs[i] = float(p)
    left_out = [i for i, p in enumerate(probs) if p is None]
    if len(left_out) > 1:
        raise ValueError(f"a distribution of {variable!r} may leave out at most one state; "
                         f"missing {[states[i] for i in left_out]}")
    if left_out:
        rest = 1.0 - sum(p for p in probs if p is not None)
        if rest < -1e-9:
            raise ValueError(f"a distribution of {variable!r} adds up to more than 1: {dict(dist)}")
        probs[left_out[0]] = max(rest, 0.0)
    return probs


def _cpt(variable: str, values: Any, parents: List[str], nodes: Dict[str, List[State]]) -> _Table:
    """Validate a CPT (SEMANTICS.md §1) and reshape it to one axis per variable."""
    try:
        table = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        table = None
    if table is None or table.ndim != 2:
        raise ValueError(f"invalid CPT for {variable!r}: 'values' must be a 2-D table "
                         "(one row per state, one column per combination of parent states)")
    parent_cards = [len(nodes[p]) for p in parents]
    expected = (len(nodes[variable]), int(np.prod(parent_cards)) if parents else 1)
    if table.shape != expected:
        raise ValueError(f"invalid CPT for {variable!r}: 'values' must have shape {expected} "
                         f"(one column per combination of parent states); got {table.shape}")
    if not np.isfinite(table).all() or (table < 0).any():
        raise ValueError(f"invalid CPT for {variable!r}: values must be non-negative numbers")
    sums = table.sum(axis=0)
    if not np.allclose(sums, 1, atol=0.01):
        raise ValueError(f"invalid CPT for {variable!r}: each column of 'values' is one distribution "
                         f"and must sum to 1; the column sums are {np.round(sums, 4).tolist()}")
    return (variable, *parents), table.reshape(expected[0], *parent_cards)


def _state_index(states: List[State], value: Any) -> int | None:
    """Where `value` is in `states`: strings match strings, ints match ints
    (numpy ints included); bools and floats match nothing."""
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, str):
        return next((i for i, s in enumerate(states) if isinstance(s, str) and s == value), None)
    if not isinstance(value, (int, np.integer)):
        return None
    return next((i for i, s in enumerate(states) if isinstance(s, int) and s == int(value)), None)


def _not_a_state(variable: str, value: Any, states: List[State]) -> str:
    return f"{variable}={value!r} is not a state of {variable}; its states are {states}"


# Inference

def _multiply(factors: Iterable[_Table]) -> _Table:
    """The product of factors, over the union of their variables."""
    factors = list(factors)
    scope: List[str] = []
    for variables, _ in factors:
        scope += [v for v in variables if v not in scope]
    position = {v: i for i, v in enumerate(scope)}
    result = np.ones([1] * len(scope))
    for variables, table in factors:
        order = sorted(range(len(variables)), key=lambda i, vs=variables: position[vs[i]])
        shape = [1] * len(scope)
        for i in order:
            shape[position[variables[i]]] = table.shape[i]
        result = result * np.transpose(table, order).reshape(shape)
    return tuple(scope), result


def _elimination_cost(var: str, factors: List[_Table], nodes: Dict[str, List[State]]) -> int:
    """Size of the table created by eliminating `var` (greedy weighted min-neighbours)."""
    scope = set()
    for variables, _ in factors:
        if var in variables:
            scope.update(variables)
    return int(np.prod([len(nodes[v]) for v in scope]))


def _reachable(xs: set, zs: set, parents: Dict[str, List[str]], children: Dict[str, List[str]]) -> set:
    """Nodes reachable from xs by an active trail given zs
    (Koller & Friedman 2009, Algorithm 3.1)."""
    ancestors_of_z, stack = set(), list(zs)
    while stack:
        v = stack.pop()
        if v not in ancestors_of_z:
            ancestors_of_z.add(v)
            stack.extend(parents[v])

    reachable, visited = set(), set()
    stack = [(x, "up") for x in xs]  # "up": arrived from a child; "down": from a parent
    while stack:
        node, direction = stack.pop()
        if (node, direction) in visited:
            continue
        visited.add((node, direction))
        if node not in zs:
            reachable.add(node)
        if direction == "up" and node not in zs:
            stack += [(p, "up") for p in parents[node]]
            stack += [(c, "down") for c in children[node]]
        elif direction == "down":
            if node not in zs:
                stack += [(c, "down") for c in children[node]]
            if node in ancestors_of_z:  # a v-structure opened by evidence at or below it
                stack += [(p, "up") for p in parents[node]]
    return reachable


def _require_acyclic(nodes: List[str], edges: List[tuple]) -> None:
    """Raise if the graph has a cycle, naming it. Iterative, so deep networks are fine."""
    children: Dict[str, List[str]] = {n: [] for n in nodes}
    for parent, child in edges:
        children[parent].append(child)
    state: Dict[str, int] = {}  # 1 = on the current path, 2 = done
    for root in nodes:
        if root in state:
            continue
        path, iters = [root], [iter(children[root])]
        state[root] = 1
        while path:
            child = next(iters[-1], None)
            if child is None:
                state[path.pop()] = 2
                iters.pop()
            elif state.get(child) == 1:
                cycle = path[path.index(child):] + [child]
                raise ValueError(f"the network has a cycle: {' -> '.join(cycle)}")
            elif child not in state:
                state[child] = 1
                path.append(child)
                iters.append(iter(children[child]))


# Probability strings

def _balanced(s: str) -> bool:
    depth = 0
    for ch in s:
        depth += {"(": 1, ")": -1}.get(ch, 0)
        if depth < 0:
            return False
    return depth == 0


def _split_top(s: str, sep: str) -> List[str]:
    """Split `s` at `sep` outside parentheses."""
    parts, depth, current = [], 0, ""
    for ch in s:
        depth += {"(": 1, ")": -1}.get(ch, 0)
        if ch == sep and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    parts.append(current)
    if any(not p.strip() for p in parts):
        raise ValueError(f"empty part in {s!r}")
    return parts


def _as_list(names: Sequence[str] | str) -> List[str]:
    return [names] if isinstance(names, str) else list(names)


# BIF

_BIF_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|//[^\n]*|/\*.*?\*/|[{}()\[\];,|]|[^\s{}()\[\];,|"]+', re.S)


def _parse_bif(text: str) -> List[Dict[str, Any]]:
    """BIF text -> specs for BayesModel.given (SEMANTICS.md §7)."""
    tokens = [t for t in _BIF_TOKEN.findall(text) if not t.startswith(("//", "/*"))]
    pos = 0

    def peek() -> str | None:
        return tokens[pos] if pos < len(tokens) else None

    def take(expected: str | None = None) -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"BIF: unexpected end of file (expected {expected or 'more'})")
        tok = tokens[pos]
        if expected is not None and tok != expected:
            raise ValueError(f"BIF: expected {expected!r} but found {tok!r} (token {pos})")
        pos += 1
        return tok

    def skip_statement() -> None:
        while take() != ";":
            pass

    def number() -> float:
        tok = take()
        try:
            return float(tok)
        except ValueError:
            raise ValueError(f"BIF: expected a number, got {tok!r}") from None

    def numbers() -> List[float]:
        out = [number()]
        while peek() == ",":
            take(",")
            out.append(number())
        take(";")
        return out

    def names_until(end: str) -> List[str]:
        out = [take()]
        while peek() == ",":
            take(",")
            out.append(take())
        take(end)
        return out

    states: Dict[str, List[str]] = {}
    probs: Dict[str, Dict[str, Any]] = {}
    while peek() is not None:
        keyword = take()
        if keyword == "network":
            take()
            take("{")
            while peek() != "}":
                skip_statement()
            take("}")
        elif keyword == "variable":
            name = take()
            take("{")
            while peek() != "}":
                if peek() == "type":
                    take("type")
                    take("discrete")
                    take("[")
                    k = int(number())
                    take("]")
                    take("{")
                    listed = names_until("}")
                    take(";")
                    if len(listed) != k:
                        raise ValueError(f"BIF: variable {name!r} declares {k} states but lists {len(listed)}")
                    states[name] = listed
                else:
                    skip_statement()
            take("}")
        elif keyword == "probability":
            take("(")
            name = take()
            parents = []
            if peek() == "|":
                take("|")
                parents = names_until(")")
            else:
                take(")")
            if name not in states:
                raise ValueError(f"BIF: probability for undeclared variable {name!r}")
            take("{")
            cpt: Any = {} if parents else None
            while peek() != "}":
                head = peek()
                if head == "table":
                    take("table")
                    if parents:
                        raise ValueError(f"BIF: 'table' for {name!r}, which has parents, is not supported")
                    cpt = numbers()
                elif head == "(":
                    take("(")
                    combo = tuple(names_until(")"))
                    if not parents:
                        raise ValueError(f"BIF: parent states given for {name!r}, which has no parents")
                    if combo in cpt:
                        raise ValueError(f"BIF: parent states {combo} for {name!r} are given twice")
                    cpt[combo] = numbers()
                elif head == "default":
                    raise ValueError(f"BIF: 'default' entries (in {name!r}) are not supported")
                else:
                    skip_statement()
            take("}")
            if cpt is None:
                raise ValueError(f"BIF: no table for {name!r}")
            probs[name] = {"variable": name, "states": states[name], "cpt": cpt,
                           **({"evidences": parents} if parents else {})}
        else:
            raise ValueError(f"BIF: unexpected {keyword!r} (token {pos - 1})")
    missing = [v for v in states if v not in probs]
    if missing:
        raise ValueError(f"BIF: no probability block for {missing}")
    return list(probs.values())
