"""What queries return: distributions, explanations, decisions, diffs, and the impossible-evidence error."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ._helpers import State, _not_a_state, _state_index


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
            head += ", estimated from sampled orders"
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
