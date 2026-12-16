"""BayesNet: building, learning and querying a network (SEMANTICS.md §1-§14)."""
from __future__ import annotations

import gzip
import itertools
import math
import os
import warnings
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from ._engine import _active_path, _elimination_cost, _multiply, _require_acyclic
from ._formats import _bn_token, _parse_bif, _parse_bn
from ._identify import _identifiable
from ._helpers import State, _Table, _as_list, _balanced, _batch, _clean, _conditions_text, _covary, _cpt, _cpt_values, _is_missing, _normalise_spec, _not_a_state, _rows, _split_top, _state_index, _states
from ._results import Decision, Diff, Distribution, Explanation, ImpossibleEvidence


MAX_EXPLAIN_ITEMS = 12        # exact Shapley values up to this many evidence items

DEFAULT_EXPLAIN_SAMPLES = 200  # sampled orders beyond it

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
        self._hidden: List[str] = []
        self._experiments: List[List[str]] = []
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
        self._cases: Dict[str, List[float | None]] = {}
        for v, s in specs.items():
            if s.get("cases") is not None:
                self._cases[v] = self._read_cases(v, s["cases"])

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
            counts = self._cases.get(v)
            for col, combo in enumerate(combos):
                cond = ", ".join(f"{_bn_token(p)}={_bn_token(s, state=True)}" for p, s in zip(parents, combo))
                numbers = ", ".join(repr(float(x)) for x in flat[:, col])
                n = counts[col] if counts else None
                tail = "" if n is None else f" from {int(n) if float(n).is_integer() else repr(float(n))}"
                lines.append(f"P({_bn_token(v)}" + (f" | {cond}" if cond else "") + f") = {numbers}{tail}")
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

    @property
    def cases(self) -> Dict[str, List[float | None]]:
        """Each uncertain variable's case count per CPT column, None for a certain column (SEMANTICS.md §17)."""
        return {v: list(c) for v, c in self._cases.items()}

    def _read_cases(self, v: str, cases: Any) -> List[float | None]:
        if self._cpts[v] is None:
            raise ValueError(f"'cases' for {v!r} needs a CPT: give 'cpt' or 'values' too")
        columns = self.values(v).shape[1]
        given = [cases] * columns if not isinstance(cases, (list, tuple)) else list(cases)
        if len(given) != columns:
            raise ValueError(f"'cases' for {v!r} needs one per column: {columns}, got {len(given)}")
        out: List[float | None] = []
        for n in given:
            if n is None:
                out.append(None)
                continue
            if isinstance(n, bool) or not isinstance(n, (int, float, np.integer, np.floating)):
                raise ValueError(f"'cases' for {v!r} must be a number of cases (or None); got {n!r}")
            if not n >= 0:
                raise ValueError(f"'cases' for {v!r} must be >= 0; got {n!r}")
            out.append(float(n))
        return out

    @property
    def experiments(self) -> List[List[str]]:
        """The distinct sets of variables the last fit() saw intervened on together (SEMANTICS.md §8)."""
        return [list(e) for e in self._experiments]

    @property
    def hidden(self) -> List[str]:
        """The variables the last fit() found missing from every row (SEMANTICS.md §8, §16)."""
        return list(self._hidden)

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
            seed: int = 0, intervened: Any = None) -> BayesNet:
        """Learn every CPT from data (a list of dicts or a DataFrame) and
        return the network. Missing values (None, NaN, absent) and hidden
        variables are handled by EM; `intervened` marks variables set by an
        experiment, in every row or row by row. SEMANTICS.md §8."""
        if not (isinstance(pseudo_count, (int, float)) and pseudo_count >= 0):
            raise ValueError(f"pseudo_count must be a number >= 0; got {pseudo_count!r}")
        if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError(f"max_iter must be an int >= 1; got {max_iter!r}")
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or tol < 0:
            raise ValueError(f"tol must be a number >= 0; got {tol!r}")
        rows = _rows(data)
        if not rows:
            raise ValueError("fit() got no rows")
        setting = self._intervened_rows(intervened, len(rows))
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
        hidden = [v for v in self._parents if all(x is None for x in columns[v])]
        for r, setv in enumerate(setting):
            for v in setv:
                if v in hidden:
                    raise ValueError(f"{v!r} is hidden (never observed), so it can't be intervened on")
                if columns[v][r] is None:
                    raise ValueError(f"row {r}: {v!r} is intervened on but has no value")
        index = {v: {x: k for k, x in enumerate(states[v])} for v in self._parents}
        coded = [tuple(None if columns[v][r] is None else index[v][columns[v][r]] for v in self._parents)
                 for r in range(len(rows))]
        variables = list(self._parents)
        shapes = {v: [len(states[u]) for u in [v, *self._parents[v]]] for v in variables}

        unseen: Dict[str, np.ndarray] = {}
        cases: Dict[str, List[float | None]] = {}

        def m_step(counts: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            out = {}
            unseen.clear()
            for v, c in counts.items():
                k = c.shape[0]
                totals = c.sum(axis=0) + k * pseudo_count
                cases[v] = [float(n) for n in np.ravel(totals)]   # §17: the column's denominator
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[v] = np.where(totals > 0, (c + pseudo_count) / totals, 1.0 / k)
                if (totals == 0).any():
                    unseen[v] = totals == 0
            return out

        if all(x is not None for key in coded for x in key):   # complete data: plain counting
            counts = {v: np.zeros(shapes[v]) for v in variables}
            for key, setv in zip(coded, setting):
                row = dict(zip(variables, key))
                for v in variables:
                    if v not in setv:   # an intervened variable's own CPT skips the row
                        counts[v][tuple(row[u] for u in [v, *self._parents[v]])] += 1
            tables = m_step(counts)
        else:
            tables = self._em(variables, states, shapes, coded, setting, m_step, max_iter, tol, seed)

        for v, mask in unseen.items():   # the last M-step's columns with nothing to go on
            parents = self._parents[v]
            if not parents:
                warnings.warn(f"{v!r} has no rows to count (it is intervened on in every row), so it gets the "
                              "uniform distribution", UserWarning, stacklevel=2)
                continue
            first = next(zip(*np.nonzero(mask)))
            example = ", ".join(f"{u}={states[u][i]}" for u, i in zip(parents, first))
            warnings.warn(f"{v!r}: {int(mask.sum())} of {mask.size} parent combinations never appear in the data "
                          f"(e.g. {example}), so they get the uniform distribution; pass pseudo_count > 0 or "
                          "more data", UserWarning, stacklevel=2)
        self._states = states
        self._hidden = hidden
        position = {v: i for i, v in enumerate(variables)}
        self._experiments = []
        for setv in setting:
            group = sorted(setv, key=position.__getitem__)
            if group and group not in self._experiments:
                self._experiments.append(group)
        self._cpts = {v: _cpt(v, tables[v].reshape(shapes[v][0], -1), self._parents[v], states) for v in variables}
        self._cases = {v: cases[v] for v in variables}
        return self

    def _intervened_rows(self, intervened: Any, n: int) -> List[frozenset]:
        """`intervened` as one set of variable names per row (SEMANTICS.md §8)."""
        if intervened is None:
            return [frozenset()] * n
        if isinstance(intervened, str) or not isinstance(intervened, Sequence):
            raise ValueError("intervened must be a list of variable names, or one such list per row; "
                             f"got {intervened!r}")
        if all(isinstance(x, str) for x in intervened):
            rows = [list(intervened)] * n
        elif all(isinstance(x, (list, tuple, set, frozenset)) for x in intervened):
            if len(intervened) != n:
                raise ValueError(f"intervened needs one list per row: {len(intervened)} lists for {n} rows")
            rows = [list(x) for x in intervened]
        else:
            raise ValueError("intervened must be a list of variable names, or one list per row, not a mix")
        for names in rows:
            for name in names:
                self._require_variable(name)
        return [frozenset(names) for names in rows]

    def _em(self, variables, states, shapes, coded, setting, m_step, max_iter, tol,
            seed) -> Dict[str, np.ndarray]:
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
            patterns.setdefault((key, setting[r]), []).append(r)

        saved = self._states
        self._states = states   # the engine reads states while the CPTs are being learned
        try:
            change = math.inf
            for _ in range(max_iter):
                cpts = {v: ([v, *self._parents[v]], tables[v]) for v in variables}
                counts = {v: np.zeros(shapes[v]) for v in variables}
                for (key, setv), where in patterns.items():
                    observed = {v: x for v, x in zip(variables, key) if x is not None}
                    seen = {v: x for v, x in observed.items() if v not in setv}
                    do = {v: observed[v] for v in setv}   # an experiment: computed under do()
                    if seen and not self._joint_with_evidence([], seen, do, cpts).sum() > 0:
                        raise ValueError(f"row {where[0]}: its observed values have probability 0 under the "
                                         "current CPTs; give a starting CPT without that zero")
                    for v in variables:
                        if v in setv:
                            continue
                        family = [v, *self._parents[v]]
                        missing = [u for u in family if u not in observed]
                        if not missing:
                            counts[v][tuple(observed[u] for u in family)] += len(where)
                            continue
                        table = self._joint_with_evidence(missing, seen, do, cpts)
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

    def log_likelihood(self, data: Any, intervened: Any = None) -> float:
        """Σ over rows of ln P(the row's observed values), in nats, under
        do() of the row's intervened variables (SEMANTICS.md §8)."""
        missing = [v for v, c in self._cpts.items() if c is None]
        if missing:
            raise ValueError(f"no CPT for {missing}: fit or define it first")
        rows = _rows(data)
        setting = self._intervened_rows(intervened, len(rows))
        total = 0.0
        for r, (row, setv) in enumerate(zip(rows, setting)):
            observed = {v: x for v, x in row.items() if v in self._parents and not _is_missing(x)}
            absent = [v for v in setv if v not in observed]
            if absent:
                raise ValueError(f"row {r}: {absent} are intervened on but have no value")
            seen = {v: x for v, x in observed.items() if v not in setv}
            if not seen:
                continue
            do = self._check_states({v: observed[v] for v in setv})
            p = self._joint_with_evidence([], self._check_states(seen), do, self._cpts).sum()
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
            for names in {frozenset(_clean(row, targets)) for row in batch if isinstance(row, Mapping)}:
                if self._warn_if_unidentifiable(targets, names, do):
                    break
            return out
        result = self._query(targets, evidence, do)
        self._warn_if_unidentifiable(targets, _clean(evidence or {}, []), do)
        return result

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
        self._warn_if_unidentifiable(targets, evidence, do)
        return dist.get_value(**assignment) if assignment else dist

    def interval(self, query: str, level: float = 0.9, samples: int = 1000, seed: int = 0) -> Tuple[float, float]:
        """A central credible interval for a point query such as
        "Rain=yes | Wet=wet", from the CPT columns' case counts, by sampling
        networks (SEMANTICS.md §17)."""
        if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 < level < 1:
            raise ValueError(f"level must be between 0 and 1; got {level!r}")
        if isinstance(samples, bool) or not isinstance(samples, (int, np.integer)) or samples < 2:
            raise ValueError(f"samples must be an int >= 2; got {samples!r}")
        targets, assignment, evidence, do = self._parse(query)
        if len(targets) != 1:
            raise ValueError(f"interval() needs one target state, like 'Rain=yes | Wet=wet'; got {query!r}")
        if not assignment:
            raise ValueError(f"interval() needs a target state, like {targets[0]}={self._states[targets[0]][0]}")
        point = self._query(targets, evidence, do or None).get_value(**assignment)  # validates the query
        if not self._cases:
            return point, point
        ev, dv = self._check_states(evidence), self._check_states(do)
        target, state = targets[0], self._check_states(assignment)[targets[0]]
        rng = np.random.default_rng(seed)
        answers = []
        for _ in range(samples):
            cpts = dict(self._cpts)
            for v in self._parents:
                counts = self._cases.get(v)
                if not counts:
                    continue
                names, table = self._cpts[v]
                flat = table.reshape(table.shape[0], -1).copy()
                for j, n in enumerate(counts):
                    if n is None:
                        continue
                    p = flat[:, j]
                    if n > 0:
                        column = np.zeros_like(p)
                        column[p > 0] = rng.dirichlet(n * p[p > 0])
                    else:
                        column = rng.dirichlet(np.ones(len(p)))
                    flat[:, j] = column
                cpts[v] = (names, flat.reshape(table.shape))
            joint = self._joint_with_evidence([target], ev, dv, cpts)
            if joint.sum() > 0:
                answers.append(float(joint[state] / joint.sum()))
        if not answers:
            raise ImpossibleEvidence(f"the evidence in {query!r} is impossible in every sampled network")
        low, high = np.quantile(answers, [(1 - level) / 2, (1 + level) / 2])
        return float(low), float(high)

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

    def identifiable(self, query: str, hidden: Sequence[str] | None = None,
                     experiments: Sequence[Sequence[str]] | None = None) -> bool:
        """Whether the interventional question `query` (like "Y | do(X), Z";
        states optional) has the same answer in every network that agrees with
        this one on the observed variables, that is, whether data without the
        `hidden` variables can answer it (SEMANTICS.md §16)."""
        hidden = self._hidden if hidden is None else _as_list(hidden)
        for h in hidden:
            self._require_variable(h)
        targets, _, evidence, do = self._parse(query, states_optional=True)
        seen = [*targets, *evidence, *do]
        if len(set(seen)) != len(seen):
            raise ValueError(f"targets, do() and evidence must not overlap: {query!r}")
        inside = [v for v in seen if v in hidden]
        if inside:
            raise ValueError(f"{inside} are hidden, so a question can't be about them: {query!r}")
        experiments = self._experiments if experiments is None else experiments
        if do and any(set(e) == set(do) for e in experiments):
            return True   # an experiment on exactly these variables measures it
        return _identifiable(self._parents, self._children, set(hidden), targets, list(do), list(evidence))

    def _warn_if_unidentifiable(self, targets: List[str], evidence: Iterable[str], do: Any) -> bool:
        """Warn when a do() question asked of a network with hidden variables
        depends on their guessed CPTs (SEMANTICS.md §16). True if it warned."""
        if not do or not self._hidden:
            return False
        evidence = list(evidence)
        if any(v in self._hidden for v in [*targets, *evidence, *do]):
            return False
        if any(set(e) == set(do) for e in self._experiments):
            return False
        if _identifiable(self._parents, self._children, set(self._hidden), targets, list(do), evidence):
            return False
        warnings.warn(f"this do() question is not identifiable from data without the hidden {self._hidden}: "
                      "the answer depends on their guessed CPTs (see identifiable())", UserWarning, stacklevel=3)
        return True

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

    def _parse(self, text: str, states_optional: bool = False):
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
                if state is None and not states_optional:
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
