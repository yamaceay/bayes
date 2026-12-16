"""bayesq: Bayesian networks you can read, query and explain.

    net = BayesNet({...})                              # a network with its CPTs
    net = BayesNet({'Rain': [], 'Wet': 'Rain'}).fit(rows)   # or learn them from data

    net.P("Rain=yes | Wet=wet")                        # a probability
    net.predict('Rain', {'Wet': 'wet'})                # the most likely state
    net.predict_proba('Rain', {'Wet': 'wet'})          # the whole distribution
    net.predict_proba('Wet', do={'Sprinkler': 'on'})   # the effect of an intervention
    net.explain('Rain=yes', {'Wet': 'wet'})            # why the belief moved
    net.rank_observations('Rain', {'Wet': 'wet'})      # what to observe next
    net.sensitivity("Rain=yes | Wet=wet")              # which CPT numbers matter

What each operation computes is defined in SEMANTICS.md. The engine is exact
variable elimination over numpy arrays.
"""
from __future__ import annotations

import gzip
import itertools
import math
import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

__all__ = ["BayesNet", "Distribution", "Explanation"]

State = Any  # a str or an int
_Table = Tuple[Tuple[str, ...], np.ndarray]  # (variables, array with one axis per variable)
_SPEC_KEYS = {"parents", "states", "cpt", "values"}
MAX_EXPLAIN_ITEMS = 12


# Results

class Distribution:
    """A distribution over `variables`. `d['yes']` (one variable) or
    `d['yes', 'off']` (several) is one probability; `d.to_dict()` gives all.
    Also has pgmpy's DiscreteFactor attributes and prints like one."""

    def __init__(self, variables: Sequence[str], values: np.ndarray,
                 state_names: Mapping[str, List[State]] | None = None, notation: str = ""):
        self.variables = list(variables)
        self.values = np.asarray(values, dtype=float)
        self.cardinality = np.array(self.values.shape, dtype=int)
        state_names = state_names or {}
        self.state_names = {v: list(state_names.get(v, range(c)))
                            for v, c in zip(self.variables, self.values.shape)}
        self.notation = notation or f"P({', '.join(self.variables)})"

    def __getitem__(self, states: State | Tuple[State, ...]) -> float:
        states = states if isinstance(states, tuple) else (states,)
        if len(states) != len(self.variables):
            raise KeyError(f"give one state per variable {self.variables}; got {states}")
        try:
            return self.get_value(**dict(zip(self.variables, states)))
        except ValueError as e:
            raise KeyError(str(e)) from None

    def to_dict(self) -> Dict[Any, float]:
        """{state: probability}, or {(state, state, ...): probability} for several variables."""
        out = {}
        for idx in np.ndindex(*self.values.shape):
            key = tuple(self.state_names[v][i] for v, i in zip(self.variables, idx))
            out[key[0] if len(key) == 1 else key] = float(self.values[idx])
        return out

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

    def _argmax(self) -> Dict[str, State]:
        best = np.unravel_index(int(np.argmax(self.values)), self.values.shape)
        return {v: self.state_names[v][int(i)] for v, i in zip(self.variables, best)}

    def __str__(self) -> str:
        header = [*self.variables, f"phi({','.join(self.variables)})"]
        rows = [
            [*(f"{v}({self.state_names[v][i]})" for v, i in zip(self.variables, idx)), f"{self.values[idx]:.4f}"]
            for idx in np.ndindex(*self.values.shape)
        ]
        return _grid(header, rows)

    def __repr__(self) -> str:
        return f"<Distribution {self.notation}: {self.to_dict()}>"


class Explanation:
    """How each evidence item moved the belief in one target state, in bits
    of log-odds (SEMANTICS.md §9)."""

    def __init__(self, target: str, conditions: str, prior: float, posterior: float, total_bits: float,
                 contributions: Dict[str, float], shown: Dict[str, str]):
        self.target = target
        self.prior = prior
        self.posterior = posterior
        self.total_bits = total_bits
        self.contributions = dict(sorted(contributions.items(), key=lambda kv: -abs(kv[1])))
        self._conditions = conditions
        self._shown = shown

    def __str__(self) -> str:
        head = f"P({self.target}{self._conditions}) went from {self.prior:.1%} to {self.posterior:.1%}" \
               f" ({self.total_bits:+.2f} bits)"
        width = max((len(self._shown[k]) for k in self.contributions), default=0)
        lines = [f"  {self._shown[k]:<{width}}  {bits:+.2f} bits" for k, bits in self.contributions.items()]
        return "\n".join([head, *lines])

    def __repr__(self) -> str:
        return f"<Explanation {self.target}: {self.contributions}>"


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


# The network

class BayesNet:
    """A discrete Bayesian network (SEMANTICS.md §1).

        BayesNet({
            'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
            'Wet':  {'states': ['dry', 'wet'], 'parents': 'Rain',
                     'cpt': {'no': {'wet': 0.1}, 'yes': {'wet': 0.9}}},
        })

    A spec may also be just the parents, `{'Rain': [], 'Wet': 'Rain'}`; then
    call `fit(rows)` to learn the CPTs.
    """

    def __init__(self, spec: Mapping[str, Any]):
        if not isinstance(spec, Mapping):
            raise TypeError("BayesNet takes a dict from variable name to its spec")
        specs = {name: _normalise_spec(name, s) for name, s in spec.items()}
        self._parents = {v: list(s["parents"]) for v, s in specs.items()}
        for v, parents in self._parents.items():
            for p in parents:
                if p not in specs:
                    raise ValueError(f"{v!r} depends on {p!r}, which is not defined")
        _require_acyclic(list(specs), [(p, v) for v, ps in self._parents.items() for p in ps])
        self._children: Dict[str, List[str]] = {v: [] for v in specs}
        for v, parents in self._parents.items():
            for p in parents:
                self._children[p].append(v)

        self._states: Dict[str, List[State] | None] = {v: _states(v, s) for v, s in specs.items()}
        self._cpts: Dict[str, _Table | None] = {}
        for v, s in specs.items():
            if "values" not in s and "cpt" not in s:
                self._cpts[v] = None
                continue
            unknown = [p for p in self._parents[v] if self._states[p] is None]
            if unknown:
                raise ValueError(f"the CPT of {v!r} needs the states of its parents {unknown}: "
                                 "give them 'states' or a CPT")
            values = s["values"] if "values" in s else _cpt_values(v, s["cpt"], self._parents[v], self._states)
            self._cpts[v] = _cpt(v, values, self._parents[v], self._states)

    @classmethod
    def read_bif(cls, path: str | os.PathLike) -> BayesNet:
        """Read a network from a BIF file (`.gz` allowed); SEMANTICS.md §7."""
        path = os.fspath(path)
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            return cls.parse_bif(f.read())

    @classmethod
    def parse_bif(cls, text: str) -> BayesNet:
        """Read a network from BIF text; SEMANTICS.md §7."""
        return cls(_parse_bif(text))

    # Inspection

    @property
    def variables(self) -> List[str]:
        return list(self._parents)

    @property
    def states(self) -> Dict[str, List[State] | None]:
        return {v: None if s is None else list(s) for v, s in self._states.items()}

    @property
    def parents(self) -> Dict[str, List[str]]:
        return {v: list(p) for v, p in self._parents.items()}

    def values(self, variable: str) -> np.ndarray:
        """The CPT of `variable` in the `values` layout: one row per state,
        one column per combination of parent states (last parent fastest)."""
        self._require_variable(variable)
        if self._cpts[variable] is None:
            raise ValueError(f"{variable!r} has no CPT yet; give 'cpt' or 'values', or call fit(data)")
        table = self._cpts[variable][1]
        return table.reshape(table.shape[0], -1).copy()

    # Learning

    def fit(self, data: Any, pseudo_count: float = 0) -> BayesNet:
        """Learn every CPT from complete data (a list of dicts or a DataFrame)
        and return the network. SEMANTICS.md §8."""
        if not (isinstance(pseudo_count, (int, float)) and pseudo_count >= 0):
            raise ValueError(f"pseudo_count must be a number >= 0; got {pseudo_count!r}")
        rows = _rows(data)
        if not rows:
            raise ValueError("fit() got no rows")
        columns: Dict[str, List[State]] = {}
        for v in self._parents:
            column = []
            for i, row in enumerate(rows):
                value = row.get(v) if isinstance(row, Mapping) else None
                if _is_missing(value):
                    raise ValueError(f"row {i} has no value for {v!r}; fit() needs complete data")
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, int, np.integer)):
                    raise ValueError(f"values of {v!r} must be a str or an int; row {i} has {value!r}")
                column.append(value if isinstance(value, str) else int(value))
            if len({isinstance(x, str) for x in column}) > 1:
                raise ValueError(f"{v!r} mixes str and int values")
            columns[v] = column

        states = {}
        for v, column in columns.items():
            declared = self._states[v]
            if declared is None:
                states[v] = sorted(set(column))
                continue
            for i, value in enumerate(column):
                if _state_index(declared, value) is None:
                    raise ValueError(f"row {i}: {_not_a_state(v, value, declared)}")
            states[v] = declared

        cpts = {}
        for v, parents in self._parents.items():
            scope = [v, *parents]
            shape = [len(states[u]) for u in scope]
            counts = np.zeros(shape)
            index = {u: {s: i for i, s in enumerate(states[u])} for u in scope}
            for r in range(len(rows)):
                counts[tuple(index[u][columns[u][r]] for u in scope)] += 1
            k = shape[0]
            totals = counts.sum(axis=0) + k * pseudo_count
            with np.errstate(invalid="ignore", divide="ignore"):
                table = np.where(totals > 0, (counts + pseudo_count) / totals, 1.0 / k)
            cpts[v] = _cpt(v, table.reshape(k, -1), parents, states)
        self._states = states
        self._cpts = cpts
        return self

    # Queries

    def predict_proba(self, target: str | Sequence[str], evidence: Any = None,
                      do: Mapping[str, State] | None = None) -> Distribution | List[Distribution]:
        """P(target | do, evidence) as a Distribution (SEMANTICS.md §2-3).
        With a list of evidence dicts or a DataFrame, one per row (§3b)."""
        targets = _as_list(target)
        batch = _batch(evidence)
        if batch is not None:
            return [self._query(targets, _clean(row, targets), do) for row in batch]
        return self._query(targets, evidence, do)

    def predict(self, target: str | Sequence[str], evidence: Any = None,
                do: Mapping[str, State] | None = None) -> Any:
        """The most likely state of `target` (a name), or the most likely joint
        assignment (a list of names, as a dict). SEMANTICS.md §3a-3b."""
        result = self.predict_proba(target, evidence, do)
        pick = (lambda d: d._argmax()[target]) if isinstance(target, str) else (lambda d: d._argmax())
        return [pick(d) for d in result] if isinstance(result, list) else pick(result)

    def P(self, text: str) -> float | Distribution:
        """Evaluate a query written in Bayes notation (SEMANTICS.md §6):
        `P("Rain=yes | Wet=wet")` is a float, `P("Rain | Wet=wet")` a
        Distribution, and `do(...)` may appear among the conditions."""
        targets, assignment, evidence, do = self._parse(text)
        dist = self._query(targets, evidence, do or None)
        return dist.get_value(**assignment) if assignment else dist

    def explain(self, target: str, evidence: Mapping[str, State] | None = None,
                do: Mapping[str, State] | None = None) -> Explanation:
        """Split the change in belief in `target` ("Var=state") among the
        evidence items: Shapley values in bits of log-odds (SEMANTICS.md §9)."""
        if len(_split_top(target, ",")) > 1 or "|" in target:
            raise ValueError(f"explain() needs one target like 'Rain=yes'; got {target!r}")
        var, state = self._parse_item(target, target)
        if state is None:
            raise ValueError(f"explain() needs a target state, like {var}={self._states[var][0]}")
        evidence = _clean(evidence or {}, [])
        posterior = self._query([var], evidence, do)[state]  # also validates the arguments
        if not 0 < posterior < 1:
            raise ValueError(f"P({target} | evidence) is {posterior}: a certain belief has no finite log-odds")
        items = list(evidence)
        n = len(items)
        if n > MAX_EXPLAIN_ITEMS:
            raise ValueError(f"explain() handles at most {MAX_EXPLAIN_ITEMS} evidence items exactly; got {n}")

        logodds = {}
        for mask in range(1 << n):
            subset = {items[i]: evidence[items[i]] for i in range(n) if mask >> i & 1}
            p = self._query([var], subset, do)[state]
            logodds[mask] = math.log2(p / (1 - p))
        weight = [math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n) for s in range(n)]
        contributions = {}
        for i, item in enumerate(items):
            contributions[item] = sum(
                weight[bin(mask).count("1")] * (logodds[mask | 1 << i] - logodds[mask])
                for mask in range(1 << n) if not mask >> i & 1
            )
        prior = self._query([var], {}, do)[state]
        conditions = f" | {_conditions_text(do, {})}" if do else ""
        shown = {k: f"{k}={v}" for k, v in evidence.items()}
        total = logodds[(1 << n) - 1] - logodds[0]  # v(N) - v(empty), computed directly
        return Explanation(f"{var}={state}", conditions, prior, posterior, total, contributions, shown)

    def rank_observations(self, target: str, evidence: Mapping[str, State] | None = None,
                          do: Mapping[str, State] | None = None,
                          candidates: Sequence[str] | None = None) -> List[Tuple[str, float]]:
        """Rank unobserved variables by expected information gain about
        `target`, in bits, highest first (SEMANTICS.md §10)."""
        evidence = _clean(evidence or {}, [])
        self._query([target], evidence, do)  # validates the arguments
        do = dict(do or {})
        if candidates is None:
            candidates = [v for v in self._parents if v != target and v not in evidence and v not in do]
        for c in candidates:
            self._require_variable(c)
            if c == target or c in evidence or c in do:
                raise ValueError(f"candidate {c!r} is the target or already observed or set")
        gains = []
        for c in candidates:
            joint = self._query([target, c], evidence, do or None).values
            pt, pc = joint.sum(axis=1), joint.sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                terms = np.where(joint > 0, joint * np.log2(joint / np.outer(pt, pc)), 0.0)
            gains.append((c, max(float(terms.sum()), 0.0)))
        position = {v: i for i, v in enumerate(self._parents)}
        return sorted(gains, key=lambda g: (-round(g[1], 12), position[g[0]]))

    def sensitivity(self, text: str) -> List[Tuple[str, float]]:
        """How much the answer to a point query such as "Rain=yes | Wet=wet"
        changes per unit change in each CPT entry, largest first
        (SEMANTICS.md §11)."""
        targets, assignment, evidence, do = self._parse(text)
        if not assignment:
            raise ValueError(f"sensitivity() needs a state for every target, like 'Rain=yes | ...'; got {text!r}")
        self._query(targets, evidence, do or None)  # validates the arguments and the evidence
        ev, dv = self._check_states(evidence), self._check_states(do)
        point = tuple(self._states[v].index(assignment[v]) for v in targets)

        def num_den(cpts):
            table = self._joint_with_evidence(targets, ev, dv, cpts)
            return table[point], table.sum()

        n0, d0 = num_den(self._cpts)
        relevant = self._relevant(targets, evidence, do)
        results = []
        for v in self._parents:
            if v not in relevant:
                continue
            scope, table = self._cpts[v]
            flat = table.reshape(table.shape[0], -1)
            parent_states = itertools.product(*[self._states[p] for p in self._parents[v]])
            for col, combo in enumerate(parent_states):
                cond = ", ".join(f"{p}={s}" for p, s in zip(self._parents[v], combo))
                for x, state in enumerate(self._states[v]):
                    theta0 = flat[x, col]
                    theta1 = 0.0 if theta0 >= 0.5 else 1.0  # the answer is exactly linear-over-linear in theta
                    changed = flat.copy()
                    changed[:, col] = _covary(flat[:, col], x, theta1)
                    n1, d1 = num_den({**self._cpts, v: (scope, changed.reshape(table.shape))})
                    dn, dd = (n1 - n0) / (theta1 - theta0), (d1 - d0) / (theta1 - theta0)
                    name = f"P({v}={state}" + (f" | {cond})" if cond else ")")
                    results.append((name, float((dn * d0 - n0 * dd) / d0 ** 2)))
        order = {name: i for i, (name, _) in enumerate(results)}
        return sorted(results, key=lambda r: (-round(abs(r[1]), 12), order[r[0]]))

    def d_separated(self, x: Sequence[str] | str, y: Sequence[str] | str,
                    given: Sequence[str] | str = ()) -> bool:
        """Whether x and y are d-separated by `given` in the graph. True means
        x and y are independent given `given` for any CPTs (SEMANTICS.md §5)."""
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
        if name not in self._parents:
            raise ValueError(f"unknown variable {name!r}; the network has {list(self._parents)}")

    def _check_states(self, assignment: Mapping[str, State]) -> Dict[str, int]:
        """Validate {variable: state} and return {variable: state index}."""
        indices = {}
        for name, state in assignment.items():
            self._require_variable(name)
            states = self._states[name] or []
            i = _state_index(states, state)
            if i is None:
                raise ValueError(_not_a_state(name, state, states))
            indices[name] = i
        return indices

    def _query(self, targets: List[str], evidence: Any, do: Any) -> Distribution:
        if evidence is None:
            evidence = {}
        if not isinstance(evidence, Mapping):
            raise TypeError("evidence must map each observed variable to its observed state, "
                            f"e.g. {{'Rain': 'yes'}}; got {type(evidence).__name__} {evidence!r}")
        if do is None:
            do = {}
        if not isinstance(do, Mapping):
            raise TypeError("do must map each variable to the state it is set to, e.g. {'Sprinkler': 'on'}; "
                            f"got {type(do).__name__} {do!r}")
        evidence = _clean(evidence, [])
        if not targets:
            raise ValueError("a query needs at least one target variable")
        for name in targets:
            self._require_variable(name)
        if len(set(targets)) != len(targets):
            raise ValueError(f"a variable is queried twice: {targets}")
        ev_index = self._check_states(evidence)
        do_index = self._check_states(do)
        overlap = [v for v in targets if v in evidence]
        if overlap:
            raise ValueError(f"cannot query a variable that is also evidence: {overlap}")
        clash = [v for v in do if v in targets or v in evidence]
        if clash:
            raise ValueError(f"cannot query or observe an intervened variable: {clash}")
        missing = [v for v, c in self._cpts.items() if c is None]
        if missing:
            raise ValueError(f"no CPT for {missing}: give 'cpt' or 'values', or call fit(data)")
        values = self._infer(targets, ev_index, do_index)
        notation = f"P({', '.join(targets)}" + (f" | {_conditions_text(do, evidence)}" if do or evidence else "") + ")"
        return Distribution(targets, values, {v: self._states[v] for v in targets}, notation)

    def _parse(self, text: str):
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
                    raise ValueError(f"condition {name!r} needs a state, e.g. {name}={self._states[name][0]}: {text!r}")
                if name in evidence or name in do:
                    raise ValueError(f"{name!r} appears twice in the conditions: {text!r}")
                target[name] = state
        assignment = {name: state for name, state in items if state is not None}
        return [name for name, _ in items], assignment, evidence, do

    def _parse_item(self, item: str, text: str) -> Tuple[str, State | None]:
        name, eq, token = item.partition("=")
        name, token = name.strip(), token.strip()
        if not name or (eq and not token):
            raise ValueError(f"empty variable or state in {text!r}")
        self._require_variable(name)
        if not eq:
            return name, None
        for state in self._states[name] or []:
            if str(state) == token:
                return name, state
        raise ValueError(_not_a_state(name, token, self._states[name]))

    def _infer(self, query: List[str], evidence: Dict[str, int], do: Dict[str, int]) -> np.ndarray:
        """P(query | do, evidence) as an array with one axis per query variable,
        by the truncated factorisation (SEMANTICS.md §2-3). States are indices."""
        table = self._joint_with_evidence(query, evidence, do, self._cpts)
        total = table.sum()
        if not total > 0:
            shown = _conditions_text({k: self._states[k][v] for k, v in do.items()},
                                     {k: self._states[k][v] for k, v in evidence.items()})
            raise ValueError(f"the evidence {shown} is impossible in this network (probability 0)")
        return table / total

    def _relevant(self, query: Iterable[str], evidence: Iterable[str], do: Mapping[str, Any]) -> set:
        """Variables whose CPTs can affect P(query | do, evidence): ancestors
        of the query and evidence, stopping at intervened variables (which
        have no parents) and excluding them (their CPT is not used)."""
        relevant, stack = set(), [*query, *evidence]
        while stack:
            v = stack.pop()
            if v in relevant:
                continue
            relevant.add(v)
            if v not in do:
                stack.extend(self._parents[v])
        return relevant - set(do)

    def _joint_with_evidence(self, query: List[str], evidence: Dict[str, int], do: Dict[str, int],
                             cpts: Mapping[str, _Table]) -> np.ndarray:
        """P_do(query, evidence) as an unnormalised array over the query
        variables; its sum is P_do(evidence). Uses the given CPTs."""
        fixed = {**evidence, **do}
        # Only ancestors of the query and evidence matter: every other variable
        # sums out to 1. Intervened variables lose their CPT; every variable in
        # `fixed` is sliced to its state.
        relevant = self._relevant(query, evidence, do)
        factors: List[_Table] = []
        for v in relevant:
            scope, table = cpts[v]
            index = tuple(fixed[u] if u in fixed else slice(None) for u in scope)
            factors.append((tuple(u for u in scope if u not in fixed), table[index]))

        hidden = relevant - set(query) - set(fixed)  # intervened ones are in `fixed`
        while hidden:
            var = min(hidden, key=lambda h: _elimination_cost(h, factors, self._states))
            hidden.remove(var)
            involved = [f for f in factors if var in f[0]]
            factors = [f for f in factors if var not in f[0]]
            scope, table = _multiply(involved)
            axis = scope.index(var)
            factors.append((scope[:axis] + scope[axis + 1:], table.sum(axis=axis)))

        scope, table = _multiply(factors)
        return np.transpose(table, [scope.index(v) for v in query])


# Building a network

def _normalise_spec(name: str, spec: Any) -> Dict[str, Any]:
    if isinstance(spec, str):
        spec = {"parents": [spec]}
    elif isinstance(spec, (list, tuple)):
        spec = {"parents": list(spec)}
    elif not isinstance(spec, Mapping):
        raise TypeError(f"the spec of {name!r} must be a dict, or a list of parents; got {spec!r}")
    unknown = [k for k in spec if k not in _SPEC_KEYS]
    if unknown:
        raise ValueError(f"unknown key {unknown[0]!r} for {name!r}; use {sorted(_SPEC_KEYS)}")
    if "values" in spec and "cpt" in spec:
        raise ValueError(f"give 'cpt' or 'values' for {name!r}, not both")
    spec = dict(spec)
    parents = spec.get("parents", [])
    spec["parents"] = [parents] if isinstance(parents, str) else list(parents)
    return spec


def _states(variable: str, spec: Mapping[str, Any]) -> List[State] | None:
    if "states" in spec:
        states = list(spec["states"])
        for s in states:
            if isinstance(s, (bool, np.bool_)) or not isinstance(s, (str, int, np.integer)):
                raise ValueError(f"each state of {variable!r} must be a str or an int; got {s!r}")
        states = [s if isinstance(s, str) else int(s) for s in states]
        if len({str(s) for s in states}) != len(states):
            raise ValueError(f"a state of {variable!r} is given twice: {states}")
        if "values" in spec and len(states) != len(spec["values"]):
            raise ValueError(f"{variable!r} has {len(states)} states but 'values' has {len(spec['values'])} rows")
        return states
    if "values" in spec:
        return list(range(len(spec["values"])))
    if "cpt" not in spec:
        return None
    # 'cpt' without 'states': the number of states comes from a list distribution.
    cpt = spec["cpt"]
    dists = [cpt] if not spec["parents"] else list(cpt.values()) if isinstance(cpt, Mapping) else []
    lengths = {len(d) for d in dists if isinstance(d, (list, tuple))}
    if len(lengths) != 1:
        raise ValueError(f"give 'states' for {variable!r}, or write at least one of its distributions as a list")
    return list(range(lengths.pop()))


def _cpt_values(variable: str, cpt: Any, parents: List[str], states: Dict[str, List[State]]) -> List[List[float]]:
    """Turn a `cpt` written by name into the `values` layout (SEMANTICS.md §1)."""
    own = states[variable]
    if not parents:
        return [[p] for p in _distribution(variable, cpt, own)]
    if not isinstance(cpt, Mapping):
        raise ValueError(f"'cpt' of {variable!r} must be a dict from parent states {parents} to distributions")
    columns: Dict[Tuple[int, ...], List[float]] = {}
    for key, dist in cpt.items():
        combo = key if isinstance(key, tuple) else (key,)
        if len(combo) != len(parents):
            raise ValueError(f"'cpt' of {variable!r}: key {key!r} needs one state per parent {parents}")
        index = []
        for parent, state in zip(parents, combo):
            i = _state_index(states[parent], state)
            if i is None:
                raise ValueError(f"'cpt' of {variable!r}: unknown parent state {parent}={state!r}; "
                                 f"its states are {states[parent]}")
            index.append(i)
        if tuple(index) in columns:
            raise ValueError(f"'cpt' of {variable!r}: parent states {combo} are given twice")
        columns[tuple(index)] = _distribution(variable, dist, own)
    order = list(itertools.product(*[range(len(states[p])) for p in parents]))
    missing = [tuple(states[p][i] for p, i in zip(parents, idx)) for idx in order if idx not in columns]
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


def _cpt(variable: str, values: Any, parents: List[str], states: Dict[str, List[State]]) -> _Table:
    """Validate a CPT (SEMANTICS.md §1) and reshape it to one axis per variable."""
    try:
        table = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        table = None
    if table is None or table.ndim != 2:
        raise ValueError(f"invalid CPT for {variable!r}: 'values' must be a 2-D table "
                         "(one row per state, one column per combination of parent states)")
    parent_cards = [len(states[p]) for p in parents]
    expected = (len(states[variable]), int(np.prod(parent_cards)) if parents else 1)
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


def _covary(column: np.ndarray, x: int, theta: float) -> np.ndarray:
    """`column` with entry x set to theta and the others co-varied
    proportionally, or shared equally if entry x was 1 (SEMANTICS.md §11)."""
    out = column.astype(float).copy()
    others = [j for j in range(len(out)) if j != x]
    if out[x] < 1:
        out[others] *= (1 - theta) / (1 - out[x])
    elif others:
        out[others] = (1 - theta) / len(others)
    out[x] = theta
    return out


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


def _not_a_state(variable: str, value: Any, states: List[State] | None) -> str:
    return f"{variable}={value!r} is not a state of {variable}; its states are {states}"


# Rows, batches and missing values

def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return type(value).__name__ in ("NAType", "NaTType")


def _rows(data: Any) -> List[Mapping[str, Any]]:
    if hasattr(data, "to_dict") and not isinstance(data, Mapping):
        return data.to_dict("records")
    return list(data)


def _batch(evidence: Any) -> List[Mapping[str, Any]] | None:
    """The rows if `evidence` is a batch (a list of dicts or a DataFrame), else None."""
    if hasattr(evidence, "to_dict") and not isinstance(evidence, Mapping):
        return evidence.to_dict("records")
    if isinstance(evidence, (list, tuple)) and all(isinstance(r, Mapping) for r in evidence):
        return list(evidence)
    return None


def _clean(row: Any, drop: Sequence[str]) -> Any:
    """`row` without unobserved (None/NaN) entries and without `drop`."""
    if not isinstance(row, Mapping):
        return row
    return {k: v for k, v in row.items() if k not in drop and not _is_missing(v)}


def _conditions_text(do: Mapping[str, State], evidence: Mapping[str, State]) -> str:
    parts = [f"do({', '.join(f'{k}={v}' for k, v in do.items())})"] if do else []
    return ", ".join(parts + [f"{k}={v}" for k, v in evidence.items()])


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


def _elimination_cost(var: str, factors: List[_Table], states: Dict[str, List[State]]) -> int:
    """Size of the table created by eliminating `var` (greedy weighted min-neighbours)."""
    scope = set()
    for variables, _ in factors:
        if var in variables:
            scope.update(variables)
    return int(np.prod([len(states[v]) for v in scope]))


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


def _parse_bif(text: str) -> Dict[str, Dict[str, Any]]:
    """BIF text -> a BayesNet spec (SEMANTICS.md §7)."""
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
    spec: Dict[str, Dict[str, Any]] = {}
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
            spec[name] = {"parents": parents, "states": states[name], "cpt": cpt}
        else:
            raise ValueError(f"BIF: unexpected {keyword!r} (token {pos - 1})")
    missing = [v for v in states if v not in spec]
    if missing:
        raise ValueError(f"BIF: no probability block for {missing}")
    return spec
