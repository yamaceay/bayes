"""bayesq: query Bayesian networks the way you write them, P(X | e).

    model = BayesModel.given([...])               # define the network
    result = model.when(['X'], {'E': 1}).then()   # P(X | E=1)
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Mapping, Sequence

# pgmpy emits deprecation warnings about its own internals on import. Silence
# them here only, not for the program that imports this library.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    from pgmpy.models import DiscreteBayesianNetwork

__all__ = ["BayesModel", "BayesModelInstance", "Query", "BayesItem"]


class BayesItem:
    """The result of one query: P(variables | evidences) and its distribution."""

    def __init__(self, variables: List[str], evidences: Dict[str, Any], cpd=None):
        self.variables = list(variables)
        self.evidences = dict(evidences)
        self.cpd = cpd

    def __str__(self) -> str:
        probability_str = ", ".join(self.variables)
        if self.evidences:
            evidence_str = ", ".join(f"{k}={v}" for k, v in self.evidences.items())
            probability_str += f" | {evidence_str}"
        probability_str = f"P({probability_str})"
        if self.cpd is not None:
            probability_str += f" \n{self.cpd}"
        return f"{probability_str}\n"

    def __repr__(self) -> str:
        return f"<BayesItem {str(self).splitlines()[0]}>"


class Query:
    """An unevaluated query. Each call to `when()` makes a new one, so earlier
    queries and results are never changed by later ones."""

    def __init__(self, model: BayesModelInstance, variables: List[str], evidences: Dict[str, Any]):
        self._model = model
        self.variables = tuple(variables)
        self.evidences = dict(evidences)

    def then(self) -> BayesItem:
        """Run inference and return the result."""
        return self._model._infer(list(self.variables), dict(self.evidences))

    def __repr__(self) -> str:
        return f"<Query {BayesItem(list(self.variables), self.evidences)!s}>".replace("\n", "")


class BayesModelInstance:
    """A validated Bayesian network, ready to be queried."""

    def __init__(self, nodes: Dict[str, List[int]], edges: List[tuple], model: DiscreteBayesianNetwork):
        self.nodes = nodes
        self.edges = edges
        self.model = model
        # The network never changes after construction: validate once and
        # reuse one inference engine for every query.
        model.check_model()
        self._engine = VariableElimination(model)

    def when(self, variables: Sequence[str] | str, evidences: Mapping[str, Any] | None = None) -> Query:
        """Ask for P(variables | evidences). Returns a new `Query`; call `.then()` on it."""
        if isinstance(variables, str):
            variables = [variables]
        variables = list(variables)
        if evidences is None:
            evidences = {}
        if not isinstance(evidences, Mapping):
            raise TypeError(
                "evidences must map each observed variable to its observed state, "
                f"e.g. {{'Rain': 1}}; got {type(evidences).__name__} {evidences!r}"
            )
        evidences = dict(evidences)

        if not variables:
            raise ValueError("when() needs at least one variable to query")
        for name in [*variables, *evidences]:
            self._require_variable(name)
        if len(set(variables)) != len(variables):
            raise ValueError(f"a variable is queried twice: {variables}")
        overlap = [v for v in variables if v in evidences]
        if overlap:
            raise ValueError(f"cannot query a variable that is also evidence: {overlap}")
        for name, state in evidences.items():
            states = self.nodes[name]
            if state not in states:
                raise ValueError(f"{name}={state!r} is not a state of {name}; its states are {states}")
        return Query(self, variables, evidences)

    def then(self):
        raise TypeError("call when(...) before then(): model.when(['X'], {'E': 1}).then()")

    def _require_variable(self, name: str) -> None:
        if name not in self.nodes:
            raise ValueError(f"unknown variable {name!r}; the model has {list(self.nodes)}")

    def _infer(self, variables: List[str], evidences: Dict[str, Any]) -> BayesItem:
        if evidences:
            p_evidence = self._engine.query(
                list(evidences), joint=True, show_progress=False
            ).get_value(**evidences)
            if p_evidence <= 0 or math.isnan(p_evidence):
                shown = ", ".join(f"{k}={v}" for k, v in evidences.items())
                raise ValueError(f"the evidence {shown} is impossible in this model (probability 0)")
        result = self._engine.query(
            variables=variables, evidence=evidences or None, show_progress=False
        )
        return BayesItem(variables, evidences, result)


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

        cpds = []
        for variable, prob in specs.items():
            parents = list(prob.get("evidences", []))
            try:
                cpds.append(TabularCPD(
                    variable=variable,
                    variable_card=len(nodes[variable]),
                    values=prob["values"],
                    evidence=parents or None,
                    evidence_card=[len(nodes[p]) for p in parents] or None,
                ))
            except ValueError as e:
                raise ValueError(f"invalid CPT for {variable!r}: {e}") from None

        model = DiscreteBayesianNetwork(edges)
        model.add_nodes_from(nodes)  # keep variables that have no edges
        model.add_cpds(*cpds)
        try:
            return BayesModelInstance(nodes, edges, model)
        except ValueError as e:
            raise ValueError(
                f"{e}. Each column of 'values' is one distribution and must sum to 1."
            ) from None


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
