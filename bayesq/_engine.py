"""Variable elimination, d-separation and cycle checks (SEMANTICS.md §2, §5)."""
from __future__ import annotations

import collections
from typing import Dict, Iterable, List

import numpy as np

from ._helpers import State, _Table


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
