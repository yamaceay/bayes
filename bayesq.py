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

import argparse
import collections
import gzip
import itertools
import math
import os
import re
import sys
import warnings
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

__all__ = ["BayesNet", "Decision", "Diff", "Distribution", "DynamicBayesNet", "Explanation", "ImpossibleEvidence"]

State = Any  # a str or an int
_Table = Tuple[Tuple[str, ...], np.ndarray]  # (variables, array with one axis per variable)
_SPEC_KEYS = {"parents", "states", "cpt", "values"}
MAX_EXPLAIN_ITEMS = 12        # exact Shapley values up to this many evidence items
DEFAULT_EXPLAIN_SAMPLES = 200  # sampled orders beyond it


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


class ImpossibleEvidence(ValueError):
    """The evidence has probability 0, so conditioning on it is undefined
    (SEMANTICS.md §2). A ValueError, so either name catches it."""


class Diff:
    """What changed between two versions of a network (SEMANTICS.md §13)."""

    def __init__(self, structure: List[str], conclusions: List[Tuple[str, float | None, float | None]],
                 threshold: float):
        self.structure = structure
        self.conclusions = conclusions
        self.threshold = threshold

    def __bool__(self) -> bool:
        return bool(self.structure or self.conclusions)

    def __str__(self) -> str:
        if not self:
            return f"no differences (no conclusion moved by more than {self.threshold:g})"
        lines = []
        if self.structure:
            lines += ["Structure:"] + [f"  {line}" for line in self.structure]
        if self.conclusions:
            width = max(len(text) for text, _, _ in self.conclusions)
            lines.append(f"Conclusions that moved by more than {self.threshold:g}:")
            for text, old, new in self.conclusions:
                shown = lambda p: "impossible" if p is None else f"{p:.4f}"
                change = f"  ({new - old:+.4f})" if old is not None and new is not None else ""
                lines.append(f"  {text:<{width}}  {shown(old)} -> {shown(new)}{change}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<Diff: {len(self.structure)} structure changes, {len(self.conclusions)} conclusions moved>"


class Decision:
    """The expected utility of every action and the best one (SEMANTICS.md §14)."""

    def __init__(self, decision: str, expected: Dict[State, float]):
        self.decision = decision
        self.expected = expected
        best = max(range(len(expected)), key=lambda i: (round(list(expected.values())[i], 12), -i))
        self.best = list(expected)[best]

    def __str__(self) -> str:
        width = max(len(str(a)) for a in self.expected)
        order = sorted(self.expected, key=lambda a: (a != self.best, -round(self.expected[a], 12)))
        lines = [f"Best action for {self.decision}: {self.best}"]
        lines += [f"  {str(a):<{width}}  expected utility {self.expected[a]:.6g}" for a in order]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<Decision {self.decision}={self.best!r}: {self.expected}>"


class Explanation:
    """How each evidence item moved the belief in one target state: in bits
    of log-odds, or in probability for a sure belief (SEMANTICS.md §9)."""

    def __init__(self, target: str, conditions: str, prior: float, posterior: float, total_bits: float,
                 contributions: Dict[str, float], shown: Dict[str, str], unit: str = "bits",
                 total: float | None = None, stderr: Dict[str, float] | None = None):
        self.target = target
        self.prior = prior
        self.posterior = posterior
        self.unit = unit
        self.total_bits = total_bits
        self.total = total_bits if total is None else total
        self.contributions = dict(sorted(contributions.items(), key=lambda kv: -abs(kv[1])))
        self.stderr = None if stderr is None else {k: stderr[k] for k in self.contributions}
        self._conditions = conditions
        self._shown = shown

    def _amount(self, x: float) -> str:
        return f"{x:+.2f} bits" if self.unit == "bits" else f"{100 * x:+.1f} percentage points"

    def __str__(self) -> str:
        head = f"P({self.target}{self._conditions}) went from {self.prior:.1%} to {self.posterior:.1%}" \
               f" ({self._amount(self.total)})"
        if self.stderr is not None:
            head += f", estimated from sampled orders"
        width = max((len(self._shown[k]) for k in self.contributions), default=0)
        lines = []
        for k, x in self.contributions.items():
            line = f"  {self._shown[k]:<{width}}  {self._amount(x)}"
            if self.stderr is not None:
                line += f" (± {self._amount(self.stderr[k]).lstrip('+')})"
            lines.append(line)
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

    @classmethod
    def read_bn(cls, path: str | os.PathLike) -> BayesNet:
        """Read a network from a .bn text file; SEMANTICS.md §12."""
        with open(os.fspath(path), encoding="utf-8") as f:
            return cls.parse_bn(f.read())

    @classmethod
    def parse_bn(cls, text: str) -> BayesNet:
        """Read a network from .bn text; SEMANTICS.md §12."""
        return cls(_parse_bn(text))

    def to_bn(self) -> str:
        """The network as .bn text; `parse_bn` gives it back exactly (SEMANTICS.md §12)."""
        missing = [v for v, c in self._cpts.items() if c is None]
        if missing:
            raise ValueError(f"no CPT for {missing}: fit or define it before writing")
        lines = [f"{_bn_token(v)}: {', '.join(_bn_token(s, state=True) for s in self._states[v])}"
                 for v in self._parents]
        for v, parents in self._parents.items():
            lines.append("")
            flat = self.values(v)
            combos = itertools.product(*[self._states[p] for p in parents])
            for col, combo in enumerate(combos):
                cond = ", ".join(f"{_bn_token(p)}={_bn_token(s, state=True)}" for p, s in zip(parents, combo))
                numbers = ", ".join(repr(float(x)) for x in flat[:, col])
                lines.append(f"P({_bn_token(v)}" + (f" | {cond}" if cond else "") + f") = {numbers}")
        return "\n".join(lines) + "\n"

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

    def fit(self, data: Any, pseudo_count: float = 0, max_iter: int = 200, tol: float = 1e-6,
            seed: int = 0) -> BayesNet:
        """Learn every CPT from data (a list of dicts or a DataFrame) and
        return the network. Missing values (None, NaN, absent) and hidden
        variables are handled by EM. SEMANTICS.md §8."""
        if not (isinstance(pseudo_count, (int, float)) and pseudo_count >= 0):
            raise ValueError(f"pseudo_count must be a number >= 0; got {pseudo_count!r}")
        if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError(f"max_iter must be an int >= 1; got {max_iter!r}")
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or tol < 0:
            raise ValueError(f"tol must be a number >= 0; got {tol!r}")
        rows = _rows(data)
        if not rows:
            raise ValueError("fit() got no rows")
        columns: Dict[str, List[State | None]] = {}
        for v in self._parents:
            column: List[State | None] = []
            for i, row in enumerate(rows):
                value = row.get(v) if isinstance(row, Mapping) else None
                if _is_missing(value):
                    column.append(None)
                    continue
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, int, np.integer)):
                    raise ValueError(f"values of {v!r} must be a str or an int; row {i} has {value!r}")
                column.append(value if isinstance(value, str) else int(value))
            seen = [x for x in column if x is not None]
            if len({isinstance(x, str) for x in seen}) > 1:
                raise ValueError(f"{v!r} mixes str and int values")
            columns[v] = column

        states = {}
        for v, column in columns.items():
            declared = self._states[v]
            seen = [x for x in column if x is not None]
            if declared is None:
                if not seen:
                    raise ValueError(f"{v!r} is never observed, so its states can't be learned from the data: "
                                     f"give it 'states'")
                states[v] = sorted(set(seen))
                continue
            for i, value in enumerate(column):
                if value is not None and _state_index(declared, value) is None:
                    raise ValueError(f"row {i}: {_not_a_state(v, value, declared)}")
            states[v] = declared
        index = {v: {x: k for k, x in enumerate(states[v])} for v in self._parents}
        coded = [tuple(None if columns[v][r] is None else index[v][columns[v][r]] for v in self._parents)
                 for r in range(len(rows))]
        variables = list(self._parents)
        shapes = {v: [len(states[u]) for u in [v, *self._parents[v]]] for v in variables}

        unseen: Dict[str, np.ndarray] = {}

        def m_step(counts: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            out = {}
            unseen.clear()
            for v, c in counts.items():
                k = c.shape[0]
                totals = c.sum(axis=0) + k * pseudo_count
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[v] = np.where(totals > 0, (c + pseudo_count) / totals, 1.0 / k)
                if self._parents[v] and (totals == 0).any():
                    unseen[v] = totals == 0
            return out

        if all(x is not None for key in coded for x in key):   # complete data: plain counting
            counts = {v: np.zeros(shapes[v]) for v in variables}
            for key in coded:
                row = dict(zip(variables, key))
                for v in variables:
                    counts[v][tuple(row[u] for u in [v, *self._parents[v]])] += 1
            tables = m_step(counts)
        else:
            tables = self._em(variables, states, shapes, coded, m_step, max_iter, tol, seed)

        for v, mask in unseen.items():   # the last M-step's columns with nothing to go on
            parents = self._parents[v]
            first = next(zip(*np.nonzero(mask)))
            example = ", ".join(f"{u}={states[u][i]}" for u, i in zip(parents, first))
            warnings.warn(f"{v!r}: {int(mask.sum())} of {mask.size} parent combinations never appear in the data "
                          f"(e.g. {example}), so they get the uniform distribution; pass pseudo_count > 0 or "
                          "more data", UserWarning, stacklevel=2)
        self._states = states
        self._cpts = {v: _cpt(v, tables[v].reshape(shapes[v][0], -1), self._parents[v], states) for v in variables}
        return self

    def _em(self, variables, states, shapes, coded, m_step, max_iter, tol, seed) -> Dict[str, np.ndarray]:
        """Expectation-maximisation from the start of SEMANTICS.md §8."""
        rng = np.random.default_rng(seed)
        tables = {}
        for v in variables:
            if self._cpts[v] is not None:
                tables[v] = np.asarray(self._cpts[v][1], dtype=float).reshape(shapes[v])
            else:
                columns = int(np.prod(shapes[v][1:])) if len(shapes[v]) > 1 else 1
                draws = np.array([rng.dirichlet(np.ones(shapes[v][0])) for _ in range(columns)]).T
                tables[v] = draws.reshape(shapes[v])
        patterns: Dict[tuple, List[int]] = {}
        for r, key in enumerate(coded):
            patterns.setdefault(key, []).append(r)

        saved = self._states
        self._states = states   # the engine reads states while the CPTs are being learned
        try:
            change = math.inf
            for _ in range(max_iter):
                cpts = {v: ([v, *self._parents[v]], tables[v]) for v in variables}
                counts = {v: np.zeros(shapes[v]) for v in variables}
                for key, where in patterns.items():
                    observed = {v: x for v, x in zip(variables, key) if x is not None}
                    if observed and not self._joint_with_evidence([], observed, {}, cpts).sum() > 0:
                        raise ValueError(f"row {where[0]}: its observed values have probability 0 under the "
                                         "current CPTs; give a starting CPT without that zero")
                    for v in variables:
                        family = [v, *self._parents[v]]
                        missing = [u for u in family if u not in observed]
                        if not missing:
                            counts[v][tuple(observed[u] for u in family)] += len(where)
                            continue
                        table = self._joint_with_evidence(missing, observed, {}, cpts)
                        slot = tuple(observed[u] if u in observed else slice(None) for u in family)
                        counts[v][slot] += len(where) * table / table.sum()
                new = m_step(counts)
                change = max(float(np.max(np.abs(new[v] - tables[v]))) for v in variables)
                tables = new
                if change <= tol:
                    break
            else:
                warnings.warn(f"EM did not converge in {max_iter} iterations (largest change in a CPT entry "
                              f"{change:.2g} > tol={tol}); raise max_iter or tol", UserWarning, stacklevel=3)
        finally:
            self._states = saved
        return tables

    def log_likelihood(self, data: Any) -> float:
        """Σ over rows of ln P(the row's observed values), in nats (SEMANTICS.md §8)."""
        missing = [v for v, c in self._cpts.items() if c is None]
        if missing:
            raise ValueError(f"no CPT for {missing}: fit or define it first")
        total = 0.0
        for row in _rows(data):
            observed = {v: x for v, x in row.items() if v in self._parents and not _is_missing(x)}
            if not observed:
                continue
            p = self._joint_with_evidence([], self._check_states(observed), {}, self._cpts).sum()
            if not p > 0:
                return -math.inf
            total += math.log(p)
        return total

    # Queries

    def predict_proba(self, target: str | Sequence[str], evidence: Any = None,
                      do: Mapping[str, State] | None = None) -> Distribution | List[Distribution]:
        """P(target | do, evidence) as a Distribution (SEMANTICS.md §2-3).
        With a list of evidence dicts or a DataFrame, one per row (§3b)."""
        targets = _as_list(target)
        batch = _batch(evidence)
        if batch is not None:
            answers: Dict[Any, Distribution] = {}
            out = []
            for row in batch:
                row = _clean(row, targets)
                try:
                    key = frozenset(row.items()) if isinstance(row, Mapping) else None
                except TypeError:   # an unhashable value: the query reports it
                    key = None
                if key is None:
                    out.append(self._query(targets, row, do))
                    continue
                if key not in answers:
                    answers[key] = self._query(targets, row, do)
                d = answers[key]
                out.append(Distribution(d.variables, d.values.copy(), d.state_names, d.notation))
            return out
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
                do: Mapping[str, State] | None = None, samples: int | None = None,
                seed: int = 0) -> Explanation:
        """Split the change in belief in `target` ("Var=state") among the
        evidence items: Shapley values in bits of log-odds, or in probability
        for a sure belief; exact up to 12 items, sampled beyond (SEMANTICS.md §9)."""
        if len(_split_top(target, ",")) > 1 or "|" in target:
            raise ValueError(f"explain() needs one target like 'Rain=yes'; got {target!r}")
        var, state = self._parse_item(target, target)
        if state is None:
            raise ValueError(f"explain() needs a target state, like {var}={self._states[var][0]}")
        if samples is not None and (isinstance(samples, bool) or not isinstance(samples, (int, np.integer))
                                    or samples < 1):
            raise ValueError(f"samples must be an int >= 1 or None; got {samples!r}")
        evidence = _clean(evidence or {}, [])
        posterior = self._query([var], evidence, do)[state]  # also validates the arguments
        sure = not 0 < posterior < 1
        position = {v: i for i, v in enumerate(self._parents)}
        items = sorted(evidence, key=lambda k: position[k])
        n = len(items)

        memo: Dict[int, float] = {}

        def v(mask: int) -> float:
            if mask not in memo:
                p = self._query([var], {items[i]: evidence[items[i]] for i in range(n) if mask >> i & 1}, do)[state]
                memo[mask] = p if sure else math.log2(p / (1 - p))
            return memo[mask]

        stderr = None
        if samples is None and n <= MAX_EXPLAIN_ITEMS:
            weight = [math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)]
            contributions = {
                item: sum(weight[bin(mask).count("1")] * (v(mask | 1 << i) - v(mask))
                          for mask in range(1 << n) if not mask >> i & 1)
                for i, item in enumerate(items)}
        else:
            samples = samples or DEFAULT_EXPLAIN_SAMPLES
            rng = np.random.default_rng(seed)
            draws = np.zeros((samples, n))
            for row in range(samples):
                mask = 0
                for i in rng.permutation(n):
                    before = v(mask)
                    mask |= 1 << int(i)
                    draws[row, i] = v(mask) - before
            contributions = dict(zip(items, draws.mean(axis=0).tolist()))
            spread = draws.std(axis=0, ddof=1) / math.sqrt(samples) if samples > 1 else np.zeros(n)
            stderr = dict(zip(items, spread.tolist()))
        prior = self._query([var], {}, do)[state]
        conditions = f" | {_conditions_text(do, {})}" if do else ""
        shown = {k: f"{k}={evidence[k]}" for k in items}
        total = v((1 << n) - 1) - v(0)  # v(N) - v(empty), computed directly
        total_bits = (math.inf if posterior == 1 else -math.inf) if sure else total
        return Explanation(f"{var}={state}", conditions, prior, posterior, total_bits, contributions, shown,
                           unit="probability" if sure else "bits", total=total, stderr=stderr)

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

    def diff(self, new: BayesNet, queries: Sequence[str] | None = None, threshold: float = 0.01) -> Diff:
        """What changed from this network to `new`: structure and CPT entries,
        and the conclusions (by default every P(X=x)) that moved by more than
        `threshold` (SEMANTICS.md §13)."""
        old = self
        structure = [f"- {v}" for v in old._parents if v not in new._parents]
        structure += [f"+ {v}" for v in new._parents if v not in old._parents]
        for v in old._parents:
            if v not in new._parents:
                continue
            if old._states[v] != new._states[v]:
                structure.append(f"~ {v}: states {old._states[v]} -> {new._states[v]}")
            if set(old._parents[v]) != set(new._parents[v]):
                structure.append(f"~ {v}: parents {old._parents[v]} -> {new._parents[v]}")
            if old._states[v] != new._states[v] or set(old._parents[v]) != set(new._parents[v]):
                continue
            changed = [p for p in old._parents[v] if old._states[p] != new._states[p]]
            if changed:
                structure.append(f"~ {v}: CPT not compared (the states of {changed[0]} changed)")
                continue
            if old._cpts[v] is None or new._cpts[v] is None:
                if (old._cpts[v] is None) != (new._cpts[v] is None):
                    structure.append(f"~ {v}: CPT {'added' if old._cpts[v] is None else 'removed'}")
                continue
            parents = old._parents[v]
            old_flat = old.values(v)
            new_table = new._cpts[v][1]
            new_axes = [new._parents[v].index(p) + 1 for p in parents]
            new_aligned = np.transpose(new_table, [0, *new_axes]).reshape(old_flat.shape)
            combos = itertools.product(*[old._states[p] for p in parents])
            for col, combo in enumerate(combos):
                cond = ", ".join(f"{p}={s}" for p, s in zip(parents, combo))
                for x, state in enumerate(old._states[v]):
                    a, b = old_flat[x, col], new_aligned[x, col]
                    if abs(a - b) > 1e-12:
                        name = f"P({v}={state}" + (f" | {cond})" if cond else ")")
                        structure.append(f"~ {name}: {a:.6g} -> {b:.6g}")

        if queries is None:
            queries = [v for v in old._parents if v in new._parents and old._states[v] == new._states[v]]
        candidates = []
        for text in queries:
            results = []
            for which, net in (("old", old), ("new", new)):
                try:
                    targets, assignment, evidence, do = net._parse(text)
                    try:
                        dist = net._query(targets, evidence, do or None)
                    except ImpossibleEvidence:
                        dist = None
                except ValueError as error:
                    raise ValueError(f"query {text!r} in the {which} network: {error}") from None
                results.append((targets, assignment, evidence, do, dist))
            targets, assignment, evidence, do, _ = results[0]
            cond = _conditions_text(do, evidence)
            if assignment:
                points = [tuple(assignment[t] for t in targets)]
            else:
                points = list(itertools.product(*[old._states[t] for t in targets]))
            for point in points:
                label = ", ".join(f"{t}={s}" for t, s in zip(targets, point))
                values = [None if r[4] is None else float(r[4].get_value(**dict(zip(targets, point))))
                          for r in results]
                candidates.append((f"P({label}" + (f" | {cond})" if cond else ")"), *values))

        def moved(c):
            _, a, b = c
            return (a is None) != (b is None) or (a is not None and round(abs(b - a), 12) > threshold)

        def size(c):
            _, a, b = c
            return (0, 0.0) if a is None or b is None else (1, -round(abs(b - a), 12))

        conclusions = sorted([c for c in candidates if moved(c)], key=size)
        return Diff(structure, conclusions, threshold)

    def decide(self, decision: str, utility: Mapping[Any, Mapping[Any, float]],
               evidence: Mapping[str, State] | None = None) -> Decision:
        """The action (state of `decision`, taken as do(decision=action)) with
        the highest expected utility given the evidence (SEMANTICS.md §14)."""
        parts = self._decision_setup(decision, utility, evidence)
        return Decision(decision, {a: self._expected_utility(decision, a, parts, evidence or {})
                                   for a in self._states[decision]})

    def value_of_information(self, decision: str, utility: Mapping[Any, Mapping[Any, float]],
                             evidence: Mapping[str, State] | None = None,
                             candidates: Sequence[str] | None = None) -> List[Tuple[str, float]]:
        """How much observing each variable before deciding is worth, in
        units of utility, largest first (SEMANTICS.md §14)."""
        evidence = dict(evidence or {})
        parts = self._decision_setup(decision, utility, evidence)
        later = self._descendants(decision)
        if candidates is None:
            candidates = [v for v in self._parents if v != decision and v not in later and v not in evidence]
        else:
            for v in candidates:
                self._require_variable(v)
                if v == decision or v in later:
                    raise ValueError(f"{v!r} is the decision or a descendant of it: it can't be observed before deciding")
                if v in evidence:
                    raise ValueError(f"{v!r} is already in the evidence")

        def best(ev):
            return max(self._expected_utility(decision, a, parts, ev) for a in self._states[decision])

        base = best(evidence)
        results = []
        for v in candidates:
            dist = self._query([v], evidence, None)
            value = sum(p * best({**evidence, v: s}) for s, p in zip(self._states[v], dist.values) if p > 0)
            results.append((v, float(value - base)))
        order = {v: i for i, (v, _) in enumerate(results)}
        return sorted(results, key=lambda r: (-round(r[1], 12), order[r[0]]))

    def _descendants(self, v: str) -> set:
        out, stack = set(), [v]
        while stack:
            for c in self._children[stack.pop()]:
                if c not in out:
                    out.add(c)
                    stack.append(c)
        return out

    def _decision_setup(self, decision: str, utility: Mapping[Any, Mapping[Any, float]],
                        evidence: Mapping[str, State] | None) -> List[Tuple[List[str], List[Tuple[tuple, float]]]]:
        """Validate a decision problem; returns the utility parts as
        (variables, [(states, value), ...])."""
        self._require_variable(decision)
        evidence = evidence or {}
        if not isinstance(evidence, Mapping):
            raise TypeError(f"evidence must map variables to states; got {type(evidence).__name__}")
        if decision in evidence:
            raise ValueError(f"the decision {decision!r} can't also be evidence")
        later = self._descendants(decision)
        for v in evidence:
            if v in later:
                raise ValueError(f"{v!r} is a descendant of the decision {decision!r}: "
                                 "evidence must be observed before deciding")
        self._check_states(evidence)
        if not isinstance(utility, Mapping):
            raise TypeError("utility must be a dict like {'Recovered': {'yes': 100}}")
        parts = []
        for key, table in utility.items():
            names = [key] if isinstance(key, str) else list(key)
            for name in names:
                self._require_variable(name)
            if len(set(names)) != len(names):
                raise ValueError(f"utility key {key!r} names a variable twice")
            if not isinstance(table, Mapping):
                raise TypeError(f"utility[{key!r}] must map states to numbers")
            entries = []
            for states, value in table.items():
                combo = (states,) if isinstance(key, str) else states
                if not isinstance(combo, tuple) or len(combo) != len(names):
                    raise ValueError(f"utility[{key!r}] needs tuple keys of {len(names)} states, "
                                     f"one for each of {names}; got {states!r}")
                self._check_states(dict(zip(names, combo)))
                if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                    raise ValueError(f"utility[{key!r}][{states!r}] must be a number; got {value!r}")
                entries.append((combo, float(value)))
            parts.append((names, entries))
        return parts

    def _expected_utility(self, decision: str, action: State, parts, evidence: Mapping[str, State]) -> float:
        fixed = {**evidence, decision: action}  # certain under do(decision=action) and the evidence
        total = 0.0
        for names, entries in parts:
            free = [n for n in names if n not in fixed]
            dist = self._query(free, evidence, {decision: action}) if free and entries else None
            for combo, value in entries:
                assignment = dict(zip(names, combo))
                if any(assignment[n] != fixed[n] for n in names if n in fixed):
                    continue
                total += value * (dist.get_value(**{n: assignment[n] for n in free}) if free else 1.0)
        return float(total)

    def d_separated(self, x: Sequence[str] | str, y: Sequence[str] | str,
                    given: Sequence[str] | str = ()) -> bool:
        """Whether x and y are d-separated by `given` in the graph. True means
        x and y are independent given `given` for any CPTs (SEMANTICS.md §5)."""
        return self.active_path(x, y, given) is None

    def active_path(self, x: Sequence[str] | str, y: Sequence[str] | str,
                    given: Sequence[str] | str = ()) -> List[str] | None:
        """A shortest active trail from x to y given `given`, as a list of
        variables, or None if they are d-separated (SEMANTICS.md §5)."""
        xs, ys, zs = _as_list(x), _as_list(y), _as_list(given)
        if not xs or not ys:
            raise ValueError("needs at least one variable on each side")
        for name in [*xs, *ys, *zs]:
            self._require_variable(name)
        if len(set(xs) | set(ys) | set(zs)) != len(xs) + len(ys) + len(zs):
            raise ValueError(f"x, y and given must not overlap: {xs}, {ys}, {zs}")
        return _active_path(xs, set(ys), set(zs), self._parents, self._children)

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
            raise ImpossibleEvidence(f"the evidence {shown} is impossible in this network (probability 0)")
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


def _active_path(xs: List[str], ys: set, zs: set, parents: Dict[str, List[str]],
                 children: Dict[str, List[str]]) -> List[str] | None:
    """A shortest active trail from xs to ys given zs: breadth-first search
    over the reachability states of Koller & Friedman (2009), Algorithm 3.1.
    A shortest active walk never repeats a node, so it is a trail."""
    ancestors_of_z, stack = set(), list(zs)
    while stack:
        v = stack.pop()
        if v not in ancestors_of_z:
            ancestors_of_z.add(v)
            stack.extend(parents[v])

    # A state is (node, "up") when the walk arrived from a child (or starts
    # there), (node, "down") when it arrived from a parent.
    came_from: Dict[tuple, tuple | None] = {}
    queue = collections.deque()
    for x in xs:
        came_from[(x, "up")] = None
        queue.append((x, "up"))
    while queue:
        state = queue.popleft()
        node, direction = state
        if node in ys:
            path = []
            while state is not None:
                path.append(state[0])
                state = came_from[state]
            return path[::-1]
        if direction == "up" and node not in zs:
            nexts = [(p, "up") for p in parents[node]] + [(c, "down") for c in children[node]]
        elif direction == "down":
            nexts = [(c, "down") for c in children[node]] if node not in zs else []
            if node in ancestors_of_z:  # a v-structure opened by evidence at or below it
                nexts += [(p, "up") for p in parents[node]]
        else:
            nexts = []
        for nxt in nexts:
            if nxt not in came_from:
                came_from[nxt] = state
                queue.append(nxt)
    return None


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


# Time series

_PREVIOUS = re.compile(r"^(.+)\[t-1\]$")


class DynamicBayesNet:
    """A network that repeats one time step (SEMANTICS.md §15). A parent
    written 'X[t-1]' is X at the previous step:

        DynamicBayesNet(
            transition={'Rain': {'parents': 'Rain[t-1]', 'cpt': ...},
                        'Umbrella': {'parents': 'Rain', 'cpt': ...}},
            initial={'Rain': {'cpt': {'yes': 0.5}}},
        )

    `unroll(T)` gives an ordinary BayesNet over Rain[0], ..., Rain[T-1].
    """

    def __init__(self, transition: Mapping[str, Any], initial: Mapping[str, Any] | None = None):
        if not isinstance(transition, Mapping):
            raise TypeError("DynamicBayesNet takes a dict from variable name to its spec for one time step")
        initial = initial or {}
        if not isinstance(initial, Mapping):
            raise TypeError("initial must be a dict from variable name to its spec for step 0")
        trans = {v: _normalise_spec(v, spec) for v, spec in transition.items()}
        init = {v: _normalise_spec(v, spec) for v, spec in initial.items()}
        for v in [*trans, *init]:
            if "[" in v or "]" in v:
                raise ValueError(f"variable names must not contain [ or ]: {v!r}")
        for v in init:
            if v not in trans:
                raise ValueError(f"{v!r} has an initial spec but no transition spec; every variable needs one")
        for v, spec in trans.items():
            looks_back = False
            for p in spec["parents"]:
                base = p
                if "[" in p:
                    m = _PREVIOUS.match(p)
                    if not m:
                        raise ValueError(f"{v!r} has parent {p!r}: only the previous step can be referred to, "
                                         "written like 'Rain[t-1]'")
                    base, looks_back = m.group(1), True
                if base not in trans:
                    raise ValueError(f"{v!r} depends on {p!r}, which is not defined")
            if looks_back and v not in init:
                raise ValueError(f"{v!r} depends on the previous step, so it needs an initial spec for step 0")
        for v, spec in init.items():
            for p in spec["parents"]:
                if "[" in p:
                    raise ValueError(f"the initial spec of {v!r} can only have same step parents; got {p!r}")
                if p not in trans:
                    raise ValueError(f"{v!r} depends on {p!r}, which is not defined")
        for v in trans:
            a, b = trans[v].get("states"), init.get(v, {}).get("states")
            if a is not None and b is not None and list(a) != list(b):
                raise ValueError(f"{v!r} has states {list(a)} in transition but {list(b)} in initial")
            states = a if a is not None else b
            if states is not None:
                trans[v]["states"] = list(states)
                if v in init:
                    init[v]["states"] = list(states)
        self._trans, self._init = trans, init
        self._check()

    def _check(self) -> None:
        """Unroll two steps to report errors early, and check that step 0 and
        later steps agree on every variable's states."""
        two = self.unroll(2)
        for v in self._trans:
            a, b = two.states[f"{v}[0]"], two.states[f"{v}[1]"]
            if a is not None and b is not None and a != b:
                raise ValueError(f"{v!r} has states {a} at step 0 but {b} later")

    @classmethod
    def hmm(cls, start: Sequence[float], transition: Sequence[Sequence[float]], emission: Sequence[Sequence[float]],
            hidden_states: Sequence[State] | None = None, observed_states: Sequence[State] | None = None,
            hidden: str = "Hidden", observed: str = "Observed") -> DynamicBayesNet:
        """A hidden Markov model: start[i] = P(hidden=i at step 0),
        transition[i][j] = P(j | i), emission[i][k] = P(observed=k | hidden=i).
        Rows sum to 1, as in hmmlearn (SEMANTICS.md §15)."""
        start = np.asarray(start, dtype=float)
        A, B = np.asarray(transition, dtype=float), np.asarray(emission, dtype=float)
        n = len(start)
        if A.shape != (n, n) or B.ndim != 2 or B.shape[0] != n:
            raise ValueError(f"with {n} hidden states, transition must be {n}x{n} and emission must have {n} rows; "
                             f"got {A.shape} and {B.shape}")
        h_spec: Dict[str, Any] = {"parents": f"{hidden}[t-1]", "values": A.T.tolist()}
        o_spec: Dict[str, Any] = {"parents": hidden, "values": B.T.tolist()}
        if hidden_states is not None:
            h_spec["states"] = list(hidden_states)
        if observed_states is not None:
            o_spec["states"] = list(observed_states)
        return cls({hidden: h_spec, observed: o_spec}, {hidden: {"values": start.reshape(n, 1).tolist()}})

    @property
    def variables(self) -> List[str]:
        return list(self._trans)

    def unroll(self, T: int) -> BayesNet:
        """The BayesNet over X[0], ..., X[T-1] for every variable X."""
        if isinstance(T, bool) or not isinstance(T, (int, np.integer)) or T < 1:
            raise ValueError(f"unroll needs T >= 1 steps; got {T!r}")
        spec = {}
        for t in range(int(T)):
            for v, source in self._trans.items():
                if t == 0 and v in self._init:
                    source = self._init[v]
                    parents = [f"{p}[0]" for p in source["parents"]]
                else:
                    parents = [f"{_PREVIOUS.match(p).group(1)}[{t - 1}]" if p.endswith("[t-1]") else f"{p}[{t}]"
                               for p in source["parents"]]
                spec[f"{v}[{t}]"] = {**{k: x for k, x in source.items() if k != "parents"}, "parents": parents}
        return BayesNet(spec)

    def _evidence(self, observations: Sequence[Mapping[str, State] | None]) -> Dict[str, State]:
        if not isinstance(observations, (list, tuple)) or not observations:
            raise ValueError("observations must be a list with one dict per step, at least one step")
        evidence = {}
        for t, seen in enumerate(observations):
            seen = seen or {}
            if not isinstance(seen, Mapping):
                raise TypeError(f"observations[{t}] must be a dict like {{'Umbrella': 'yes'}}; got {seen!r}")
            for v, x in seen.items():
                self._require_variable(v)
                if not _is_missing(x):
                    evidence[f"{v}[{t}]"] = x
        return evidence

    def _require_variable(self, v: str) -> None:
        if v not in self._trans:
            raise ValueError(f"unknown variable {v!r}; the network has {list(self._trans)}")

    def _rename(self, dist: Distribution, target: str) -> Distribution:
        states = list(dist.state_names.values())[0]
        return Distribution([target], dist.values, {target: states})

    def filter(self, target: str, observations: Sequence[Mapping[str, State] | None]) -> List[Distribution]:
        """P(target at step t | what was seen up to step t), for every step."""
        self._require_variable(target)
        evidence = self._evidence(observations)
        net = self.unroll(len(observations))
        out = []
        for t in range(len(observations)):
            upto = {k: x for k, x in evidence.items() if int(k.rsplit("[", 1)[1][:-1]) <= t}
            out.append(self._rename(net.predict_proba(f"{target}[{t}]", upto), target))
        return out

    def smooth(self, target: str, observations: Sequence[Mapping[str, State] | None]) -> List[Distribution]:
        """P(target at step t | everything seen), for every step."""
        self._require_variable(target)
        evidence = self._evidence(observations)
        net = self.unroll(len(observations))
        return [self._rename(net.predict_proba(f"{target}[{t}]", evidence), target) for t in range(len(observations))]

    def most_likely(self, target: str, observations: Sequence[Mapping[str, State] | None]) -> List[State]:
        """The states of target in the most likely sequence (Viterbi)."""
        self._require_variable(target)
        evidence = self._evidence(observations)
        names = [f"{target}[{t}]" for t in range(len(observations))]
        best = self.unroll(len(observations)).predict(names, evidence)
        return [best[n] for n in names]

    def forecast(self, target: str, observations: Sequence[Mapping[str, State] | None], steps: int) -> List[Distribution]:
        """P(target at each of the next `steps` steps | everything seen)."""
        self._require_variable(target)
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError(f"steps must be an int >= 1; got {steps!r}")
        evidence = self._evidence(observations)
        T = len(observations)
        net = self.unroll(T + int(steps))
        return [self._rename(net.predict_proba(f"{target}[{T - 1 + k}]", evidence), target)
                for k in range(1, int(steps) + 1)]

    def fit(self, sequences: Sequence[Sequence[Mapping[str, State]]], pseudo_count: float = 0) -> DynamicBayesNet:
        """Learn every CPT from complete sequences, each CPT's counts pooled
        over the steps it is used at; returns the network (SEMANTICS.md §15)."""
        if not (isinstance(pseudo_count, (int, float)) and pseudo_count >= 0):
            raise ValueError(f"pseudo_count must be a number >= 0; got {pseudo_count!r}")
        if not isinstance(sequences, (list, tuple)) or not sequences:
            raise ValueError("fit() needs a list of sequences, each a list of row dicts")
        seen: Dict[str, List[State]] = {v: [] for v in self._trans}
        for i, seq in enumerate(sequences):
            if not isinstance(seq, (list, tuple)) or not seq:
                raise ValueError(f"sequence {i} must be a non-empty list of row dicts")
            for t, row in enumerate(seq):
                for v in self._trans:
                    value = row.get(v) if isinstance(row, Mapping) else None
                    if _is_missing(value):
                        raise ValueError(f"sequence {i}, step {t} has no value for {v!r}; fit() needs complete data")
                    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, int, np.integer)):
                        raise ValueError(f"values of {v!r} must be a str or an int; sequence {i}, step {t} has {value!r}")
                    seen[v].append(value if isinstance(value, str) else int(value))
        states = {}
        for v, values in seen.items():
            if len({isinstance(x, str) for x in values}) > 1:
                raise ValueError(f"{v!r} mixes str and int values")
            declared = self._trans[v].get("states")
            if declared is None:
                states[v] = sorted(set(values))
            else:
                for x in values:
                    if _state_index(declared, x) is None:
                        raise ValueError(_not_a_state(v, x, declared))
                states[v] = list(declared)

        def learn(child: str, parents: List[str], pairs) -> List[List[float]]:
            """pairs yields (row, previous row or None); parents may end in [t-1]."""
            scope = [(child, False)] + [(_PREVIOUS.match(p).group(1), True) if p.endswith("[t-1]") else (p, False)
                                        for p in parents]
            shape = [len(states[u]) for u, _ in scope]
            counts = np.zeros(shape)
            index = {u: {x: k for k, x in enumerate(states[u])} for u, _ in scope}
            for row, prev in pairs:
                counts[tuple(index[u][_as_state((prev if back else row)[u])] for u, back in scope)] += 1
            k = shape[0]
            totals = counts.sum(axis=0) + k * pseudo_count
            with np.errstate(invalid="ignore", divide="ignore"):
                table = np.where(totals > 0, (counts + pseudo_count) / totals, 1.0 / k)
            return table.reshape(k, -1).tolist()

        firsts = [(seq[0], None) for seq in sequences]
        laters = [(seq[t], seq[t - 1]) for seq in sequences for t in range(1, len(seq))]
        trans, init = {}, {}
        for v, spec in self._trans.items():
            pairs = laters if v in self._init else firsts + laters
            trans[v] = {"parents": spec["parents"], "states": states[v], "values": learn(v, spec["parents"], pairs)}
            if v in self._init:
                parents = self._init[v]["parents"]
                init[v] = {"parents": parents, "states": states[v], "values": learn(v, parents, firsts)}
        self._trans, self._init = trans, init
        self._check()
        return self


def _as_state(value: Any) -> State:
    return value if isinstance(value, str) else int(value)


# The .bn text format

_BN_TOKEN = re.compile(r'"[^"\n]*"|#.*|[=,|():]|[^\s=,|():#"]+|"')
_BN_BARE = re.compile(r'[^\s=,|():#"]+')
_BN_INT = re.compile(r"-?[0-9]+")
_BN_DECIMAL = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_BN_NUMBER = re.compile(rf"({_BN_DECIMAL})(?:/({_BN_DECIMAL}))?")


def _bn_token(value: State, state: bool = False) -> str:
    """A name or state as a .bn token, quoted when it has to be."""
    if not isinstance(value, str):
        return str(value)
    if '"' in value or "\n" in value:
        raise ValueError(f'cannot write {value!r} in .bn: it contains a double quote (") or a line break')
    bare = _BN_BARE.fullmatch(value) and not (state and _BN_INT.fullmatch(value))
    return value if bare else f'"{value}"'


class _BnLine:
    """The tokens of one .bn line, read left to right."""

    def __init__(self, number: int, text: str):
        self.lineno = number
        self.tokens = [t for t in _BN_TOKEN.findall(text) if not t.startswith("#")]
        if '"' in self.tokens:
            raise self.error('unterminated "')
        self.pos = 0

    def error(self, message: str) -> ValueError:
        return ValueError(f"line {self.lineno}: {message}")

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None or (expected is not None and tok != expected):
            raise self.error(f"expected {expected or 'more'!r} but found {tok or 'the end of the line'!r}")
        self.pos += 1
        return tok

    def word(self, state: bool = False) -> State:
        tok = self.take()
        if tok.startswith('"'):
            return tok[1:-1]
        if not _BN_BARE.fullmatch(tok):
            raise self.error(f"expected a name or state but found {tok!r}")
        return int(tok) if state and _BN_INT.fullmatch(tok) else tok

    def number(self) -> float:
        tok = self.take()
        m = _BN_NUMBER.fullmatch(tok)
        if not m:
            raise self.error(f"expected a number, got {tok!r}")
        value = float(m.group(1))
        if m.group(2) is not None:
            if float(m.group(2)) == 0:
                raise self.error(f"division by zero in {tok!r}")
            value /= float(m.group(2))
        if value < 0:
            raise self.error(f"probabilities must be >= 0, got {tok!r}")
        return value

    def end(self) -> None:
        if self.peek() is not None:
            raise self.error(f"unexpected {self.peek()!r}")


def _lines_text(numbers: Iterable[int]) -> str:
    numbers = sorted(set(numbers))
    return f"line {numbers[0]}" if len(numbers) == 1 else f"lines {', '.join(map(str, numbers))}"


def _parse_bn(text: str) -> Dict[str, Dict[str, Any]]:
    """.bn text -> a BayesNet spec (SEMANTICS.md §12)."""
    declared: Dict[str, Tuple[List[State], int]] = {}
    statements = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _BnLine(number, raw)
        if line.peek() is None:
            continue
        if line.peek() == "P" and len(line.tokens) > 1 and line.tokens[1] == "(":
            statements.append(line)
            continue
        name = line.word()
        line.take(":")
        states = [line.word(state=True)]
        while line.peek() == ",":
            line.take(",")
            states.append(line.word(state=True))
        line.end()
        if name in declared:
            raise line.error(f"{name!r} is declared twice (first on line {declared[name][1]})")
        if len({str(s) for s in states}) != len(states):
            raise line.error(f"a state of {name!r} is given twice: {states}")
        declared[name] = (states, number)

    def resolve_state(line: _BnLine, name: str, state: State) -> int:
        i = _state_index(declared[name][0], state)
        if i is None:
            raise line.error(_not_a_state(name, state, declared[name][0]))
        return i

    def resolve_name(line: _BnLine, name: str) -> None:
        if name not in declared:
            raise line.error(f"unknown variable {name!r}; declare it first, like {name}: no, yes")

    parents: Dict[str, Tuple[List[str], int]] = {}
    # columns[var][parent state indices] = {"entries": {state index: (p, line)}, "whole": (probs, line)}
    columns: Dict[str, Dict[Tuple[int, ...], Dict[str, Any]]] = {}
    for line in statements:
        line.take("P")
        line.take("(")
        var = line.word()
        resolve_name(line, var)
        target = None
        if line.peek() == "=":
            line.take("=")
            target = resolve_state(line, var, line.word(state=True))
        condition: Dict[str, int] = {}
        if line.peek() == "|":
            line.take("|")
            while True:
                name = line.word()
                resolve_name(line, name)
                line.take("=")
                index = resolve_state(line, name, line.word(state=True))
                if name in condition:
                    raise line.error(f"{name!r} is conditioned on twice")
                condition[name] = index
                if line.peek() != ",":
                    break
                line.take(",")
        line.take(")")
        line.take("=")
        numbers = [line.number()]
        while line.peek() == ",":
            line.take(",")
            numbers.append(line.number())
        line.end()

        if var not in parents:
            parents[var] = (list(condition), line.lineno)
        elif set(condition) != set(parents[var][0]):
            first = parents[var]
            raise line.error(f"{var!r} has parents {sorted(condition)} here but {first[0]} on line {first[1]}")
        key = tuple(condition[p] for p in parents[var][0])
        column = columns.setdefault(var, {}).setdefault(key, {"entries": {}, "whole": None})
        states = declared[var][0]
        if target is None:
            if len(numbers) != len(states):
                raise line.error(f"needs one probability per state {states}; got {len(numbers)}")
            if column["whole"] is not None:
                raise line.error(f"this column is given twice (first on line {column['whole'][1]})")
            column["whole"] = (numbers, line.lineno)
        else:
            if len(numbers) != 1:
                raise line.error(f"P({var}={states[target]} ...) takes one probability; got {len(numbers)}")
            if target in column["entries"]:
                raise line.error(f"this entry is given twice (first on line {column['entries'][target][1]})")
            column["entries"][target] = (numbers[0], line.lineno)

    spec: Dict[str, Dict[str, Any]] = {}
    for var, (states, decl_line) in declared.items():
        if var not in columns:
            raise ValueError(f"line {decl_line}: no probabilities for {var!r}")
        order, first_line = parents[var]
        combos = list(itertools.product(*[range(len(declared[p][0])) for p in order]))
        missing = [tuple(declared[p][0][i] for p, i in zip(order, combo)) for combo in combos
                   if combo not in columns[var]]
        if missing:
            raise ValueError(f"line {first_line}: {var!r} is missing parent states {missing[:5]}"
                             + (f" and {len(missing) - 5} more" if len(missing) > 5 else ""))
        values = []
        for combo in combos:
            column = columns[var][combo]
            label = f"P({var}" + (" | " + ", ".join(f"{p}={declared[p][0][i]}" for p, i in zip(order, combo))
                                  if order else "") + ")"
            entry_lines = [ln for _, ln in column["entries"].values()]
            if column["whole"] is not None:
                if column["entries"]:
                    where = _lines_text([column["whole"][1], *entry_lines])
                    raise ValueError(f"{where}: {label} is given entry by entry and as a whole column; not both")
                probs, where = column["whole"][0], _lines_text([column["whole"][1]])
            else:
                where = _lines_text(entry_lines)
                left_out = [i for i in range(len(states)) if i not in column["entries"]]
                if len(left_out) > 1:
                    raise ValueError(f"{where}: {label} may leave out at most one state; "
                                     f"missing {[states[i] for i in left_out]}")
                probs = [column["entries"][i][0] if i in column["entries"] else None for i in range(len(states))]
                if left_out:
                    rest = 1.0 - sum(p for p in probs if p is not None)
                    if rest < -1e-9:
                        raise ValueError(f"{where}: {label} adds up to more than 1")
                    probs[left_out[0]] = max(rest, 0.0)
            total = sum(probs)
            if not np.isclose(total, 1, atol=0.01, rtol=1e-5):
                raise ValueError(f"{where}: {label} sums to {total:.4g}, not 1")
            values.append(probs)
        spec[var] = {"states": states, "parents": order, "values": np.array(values).T.tolist()}
    return spec


# The command line

def _read_network(path: str) -> BayesNet:
    return BayesNet.read_bif(path) if path.lower().endswith(".bif") else BayesNet.read_bn(path)


def main(argv: Sequence[str] | None = None) -> int:
    """The `bayesq` command: diff, query and explain (SEMANTICS.md §13)."""
    parser = argparse.ArgumentParser(prog="bayesq", description="Tools for Bayesian networks.")
    commands = parser.add_subparsers(dest="command", required=True)
    diff = commands.add_parser("diff", help="show what changed between two versions of a network")
    diff.add_argument("old", help="a .bn or .bif file")
    diff.add_argument("new", help="a .bn or .bif file")
    diff.add_argument("-q", "--query", action="append", dest="queries", metavar="QUERY",
                      help='a query to compare, like "Rain=yes | GrassWet=wet" (repeatable); '
                           "default: every P(X=x)")
    diff.add_argument("--threshold", type=float, default=0.01,
                      help="list conclusions that moved by more than this (default 0.01)")
    query = commands.add_parser("query", help='answer a query, like "Rain=yes | GrassWet=wet"')
    query.add_argument("file", help="a .bn or .bif file")
    query.add_argument("query", help='a query in Bayes notation; do(...) allowed')
    explain = commands.add_parser("explain", help="show how much each piece of evidence moved a belief")
    explain.add_argument("file", help="a .bn or .bif file")
    explain.add_argument("query", help='a target state and its evidence, like "Rain=yes | GrassWet=wet"')
    explain.add_argument("--samples", type=int, default=None,
                         help="estimate from this many sampled orders (default: exact up to 12 items)")
    explain.add_argument("--seed", type=int, default=0, help="seed for sampling (default 0)")
    args = parser.parse_args(argv)
    try:
        if args.command == "diff":
            result = _read_network(args.old).diff(_read_network(args.new), args.queries, args.threshold)
            print(result)
            return 1 if result else 0
        net = _read_network(args.file)
        if args.command == "query":
            answer = net.P(args.query)
            if isinstance(answer, Distribution):
                print(answer)
            else:
                text = args.query.strip()
                print(f"{text if text.startswith('P(') else f'P({text})'} = {answer:.4f}")
            return 0
        targets, assignment, evidence, do = net._parse(args.query)
        if len(targets) != 1 or not assignment:
            raise ValueError(f'explain needs one target state and its evidence, like "Rain=yes | GrassWet=wet"; '
                             f"got {args.query!r}")
        target = f"{targets[0]}={assignment[targets[0]]}"
        print(net.explain(target, evidence, do or None, samples=args.samples, seed=args.seed))
        return 0
    except (ValueError, OSError) as error:
        print(f"bayesq: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
