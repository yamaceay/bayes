"""bayesq: query Bayesian networks the way you write them, P(X | e).

    model = BayesModel.given([...])                      # define the network
    model.when(['X'], {'E': 1}).then()                   # P(X | E=1)
    model.when(['Y'], {'E': 1}).do({'X': 1}).then()      # P(Y | do(X=1), E=1)
    model.d_separated('A', 'B', given='C')               # graph independence

What each operation computes is defined in SEMANTICS.md. The engine is exact
variable elimination over numpy arrays.
"""
from __future__ import annotations

import operator
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

__all__ = ["BayesModel", "BayesModelInstance", "Query", "BayesItem", "Factor"]

_Table = Tuple[Tuple[str, ...], np.ndarray]  # (variables, array with one axis per variable)


class Factor:
    """A distribution over `variables`: `values[i, j, ...]` is the probability
    of the state combination (i, j, ...). Prints like a pgmpy DiscreteFactor."""

    def __init__(self, variables: Sequence[str], values: np.ndarray):
        self.variables = list(variables)
        self.values = np.asarray(values, dtype=float)
        self.cardinality = np.array(self.values.shape, dtype=int)
        self.state_names = {v: list(range(c)) for v, c in zip(self.variables, self.values.shape)}

    def get_value(self, **assignment: int) -> float:
        """The probability of one full assignment, e.g. `get_value(Rain=1)`."""
        if set(assignment) != set(self.variables):
            raise ValueError(f"get_value needs exactly the variables {self.variables}; got {sorted(assignment)}")
        index = []
        for v in self.variables:
            state = assignment[v]
            if state not in self.state_names[v]:
                raise ValueError(f"{v}={state!r} is not a state of {v}; its states are {self.state_names[v]}")
            index.append(int(state))
        return float(self.values[tuple(index)])

    def __str__(self) -> str:
        header = [*self.variables, f"phi({','.join(self.variables)})"]
        rows = [
            [*(f"{v}({s})" for v, s in zip(self.variables, idx)), f"{self.values[idx]:.4f}"]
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

    def __init__(self, variables: List[str], evidences: Dict[str, Any], cpd: Factor | None = None,
                 do: Dict[str, Any] | None = None):
        self.variables = list(variables)
        self.evidences = dict(evidences)
        self.do = dict(do or {})
        self.cpd = cpd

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

    def __init__(self, model: BayesModelInstance, variables: List[str], evidences: Dict[str, int],
                 do: Dict[str, int] | None = None):
        self._model = model
        self.variables = tuple(variables)
        self.evidences = dict(evidences)
        self.interventions = dict(do or {})

    def do(self, interventions: Mapping[str, Any]) -> Query:
        """Intervene: set each variable to a state, cutting it off from its
        causes. Gives P(variables | do(interventions), evidences)."""
        if not isinstance(interventions, Mapping):
            raise TypeError(
                "do() takes a mapping from variable to the state it is set to, e.g. {'Sprinkler': 1}; "
                f"got {type(interventions).__name__} {interventions!r}"
            )
        interventions = self._model._check_states(interventions)
        twice = [v for v in interventions if v in self.interventions]
        if twice:
            raise ValueError(f"{twice} is intervened on twice")
        clash = [v for v in interventions if v in self.variables or v in self.evidences]
        if clash:
            raise ValueError(f"cannot query or observe an intervened variable: {clash}")
        return Query(self._model, list(self.variables), self.evidences, {**self.interventions, **interventions})

    def then(self) -> BayesItem:
        """Run inference and return the result."""
        values = self._model._infer(list(self.variables), self.evidences, self.interventions)
        return BayesItem(list(self.variables), self.evidences, Factor(self.variables, values), self.interventions)

    def __repr__(self) -> str:
        return f"<Query {BayesItem(list(self.variables), self.evidences, do=self.interventions).notation()}>"


class BayesModelInstance:
    """A validated Bayesian network, ready to be queried."""

    def __init__(self, nodes: Dict[str, List[int]], edges: List[tuple], cpts: Dict[str, _Table]):
        self.nodes = nodes
        self.edges = edges
        self._cpts = cpts
        self._parents = {v: list(cpts[v][0][1:]) for v in nodes}
        self._children: Dict[str, List[str]] = {v: [] for v in nodes}
        for parent, child in edges:
            self._children[parent].append(child)

    # Queries

    def when(self, variables: Sequence[str] | str, evidences: Mapping[str, Any] | None = None) -> Query:
        """Ask for P(variables | evidences). Returns a new `Query`; call `.then()` on it."""
        variables = _as_list(variables)
        if evidences is None:
            evidences = {}
        if not isinstance(evidences, Mapping):
            raise TypeError(
                "evidences must map each observed variable to its observed state, "
                f"e.g. {{'Rain': 1}}; got {type(evidences).__name__} {evidences!r}"
            )
        if not variables:
            raise ValueError("when() needs at least one variable to query")
        for name in variables:
            self._require_variable(name)
        evidences = self._check_states(evidences)
        if len(set(variables)) != len(variables):
            raise ValueError(f"a variable is queried twice: {variables}")
        overlap = [v for v in variables if v in evidences]
        if overlap:
            raise ValueError(f"cannot query a variable that is also evidence: {overlap}")
        return Query(self, variables, evidences)

    def then(self):
        raise TypeError("call when(...) before then(): model.when(['X'], {'E': 1}).then()")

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

    # Internals

    def _require_variable(self, name: str) -> None:
        if name not in self.nodes:
            raise ValueError(f"unknown variable {name!r}; the model has {list(self.nodes)}")

    def _check_states(self, assignment: Mapping[str, Any]) -> Dict[str, int]:
        checked = {}
        for name, state in assignment.items():
            self._require_variable(name)
            states = self.nodes[name]
            if isinstance(state, bool) or not _is_index(state) or state not in states:
                raise ValueError(f"{name}={state!r} is not a state of {name}; its states are {states}")
            checked[name] = operator.index(state)
        return checked

    def _infer(self, query: List[str], evidence: Dict[str, int], do: Dict[str, int]) -> np.ndarray:
        """P(query | do, evidence) as an array with one axis per query variable,
        by the truncated factorisation (SEMANTICS.md §2-3)."""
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
            shown = ", ".join([*(f"do({k}={v})" for k, v in do.items()), *(f"{k}={v}" for k, v in evidence.items())])
            raise ValueError(f"the evidence {shown} is impossible in this model (probability 0)")
        return table / total


class BayesModel:
    """Builds Bayesian networks."""

    @staticmethod
    def given(probs: List[Dict[str, Any]]) -> BayesModelInstance:
        """Build a network from one dict per variable.

        Each dict has 'variable' (its name), 'values' (its CPT) and optionally
        'evidences' (its parents). 'values' has one row per state of the
        variable and one column per combination of parent states, with the
        last parent changing fastest; every column must sum to 1.
        Variables may be listed in any order.
        """
        specs: Dict[str, Dict[str, Any]] = {}
        for prob in probs:
            variable = prob["variable"]
            if variable in specs:
                raise ValueError(f"variable {variable!r} is defined twice")
            specs[variable] = prob

        # First pass: every variable's states, so parents may be declared
        # after their children.
        nodes = {v: list(range(len(p["values"]))) for v, p in specs.items()}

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
            cpts[variable] = _cpt(variable, prob["values"], parents, nodes)
        return BayesModelInstance(nodes, edges, cpts)


def _cpt(variable: str, values: Any, parents: List[str], nodes: Dict[str, List[int]]) -> _Table:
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


def _multiply(factors: Iterable[_Table]) -> _Table:
    """The product of factors, over the union of their variables."""
    factors = list(factors)
    scope: List[str] = []
    for variables, _ in factors:
        scope += [v for v in variables if v not in scope]
    position = {v: i for i, v in enumerate(scope)}
    result = np.ones([1] * len(scope))
    for variables, table in factors:
        order = sorted(range(len(variables)), key=lambda i: position[variables[i]])
        shape = [1] * len(scope)
        for i in order:
            shape[position[variables[i]]] = table.shape[i]
        result = result * np.transpose(table, order).reshape(shape)
    return tuple(scope), result


def _elimination_cost(var: str, factors: List[_Table], nodes: Dict[str, List[int]]) -> int:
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


def _as_list(names: Sequence[str] | str) -> List[str]:
    return [names] if isinstance(names, str) else list(names)


def _is_index(x: Any) -> bool:
    try:
        operator.index(x)
        return True
    except TypeError:
        return False


def _require_acyclic(nodes: List[str], edges: List[tuple]) -> None:
    children: Dict[str, List[str]] = {n: [] for n in nodes}
    for parent, child in edges:
        children[parent].append(child)
    state: Dict[str, int] = {}  # 1 = on the current path, 2 = done
    path: List[str] = []

    def visit(node: str) -> None:
        state[node] = 1
        path.append(node)
        for child in children[node]:
            if state.get(child) == 1:
                cycle = path[path.index(child):] + [child]
                raise ValueError(f"the network has a cycle: {' -> '.join(cycle)}")
            if child not in state:
                visit(child)
        path.pop()
        state[node] = 2

    for node in nodes:
        if node not in state:
            visit(node)
