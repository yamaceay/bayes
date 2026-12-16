"""DynamicBayesNet: time series and hidden Markov models (SEMANTICS.md §15)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from ._helpers import State, _is_missing, _normalise_spec, _not_a_state, _state_index
from ._network import BayesNet
from ._results import Distribution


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
