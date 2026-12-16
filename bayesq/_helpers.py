"""Checking network specs, reading rows and splitting probability strings."""
from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np


State = Any  # a str or an int

_Table = Tuple[Tuple[str, ...], np.ndarray]  # (variables, array with one axis per variable)

_SPEC_KEYS = {"parents", "states", "cpt", "values", "cases"}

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
