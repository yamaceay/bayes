"""Identifiability of interventional questions when some variables are
hidden: the ID and IDC algorithms of Shpitser & Pearl (2006) on the latent
projection of the graph (SEMANTICS.md §16)."""
from __future__ import annotations

from typing import Dict, FrozenSet, List, Set

from ._engine import _active_path


class _Projection:
    """The graph projected onto the observed variables: A -> B for a directed
    path with only hidden variables inside, A <-> B for a hidden variable
    with such paths to both."""

    def __init__(self, parents: Dict[str, List[str]], children: Dict[str, List[str]], hidden: Set[str]):
        self.observed = [v for v in parents if v not in hidden]

        def reach(start: str) -> Set[str]:
            out, seen, stack = set(), set(), list(children[start])
            while stack:
                v = stack.pop()
                if v in seen:
                    continue
                seen.add(v)
                if v in hidden:
                    stack.extend(children[v])
                else:
                    out.add(v)
            return out

        self.parents: Dict[str, Set[str]] = {v: set() for v in self.observed}
        for a in self.observed:
            for b in reach(a):
                self.parents[b].add(a)
        self.siblings: Dict[str, Set[str]] = {v: set() for v in self.observed}
        for u in hidden:
            reached = reach(u)
            for a in reached:
                self.siblings[a] |= reached - {a}

    def ancestors(self, ys: Set[str], within: Set[str], cut: Set[str] = frozenset()) -> Set[str]:
        """Ancestors of ys (ys included) in the subgraph over `within`, with
        the arrows into `cut` removed."""
        out, stack = set(), list(ys)
        while stack:
            v = stack.pop()
            if v in out:
                continue
            out.add(v)
            if v not in cut:
                stack.extend(self.parents[v] & within)
        return out

    def components(self, within: Set[str]) -> List[FrozenSet[str]]:
        """The c-components of the subgraph over `within`: sets connected by <->."""
        left, out = set(within), []
        while left:
            comp, stack = set(), [next(iter(left))]
            while stack:
                v = stack.pop()
                if v not in comp:
                    comp.add(v)
                    stack.extend(self.siblings[v] & within)
            out.append(frozenset(comp))
            left -= comp
        return out


def _id(y: Set[str], x: Set[str], v: Set[str], g: _Projection) -> bool:
    """Whether P(y | do(x)) is identifiable in the subgraph over v: the ID
    algorithm (Shpitser & Pearl 2006, Fig. 3), keeping only success or failure."""
    if not x:
        return True                                       # line 1
    an = g.ancestors(y, v)
    if an != v:
        return _id(y, x & an, an, g)                      # line 2
    w = (v - x) - g.ancestors(y, v, cut=x)
    if w:
        return _id(y, x | w, v, g)                        # line 3
    parts = g.components(v - x)
    if len(parts) > 1:
        return all(_id(set(s), v - s, v, g) for s in parts)   # line 4
    s = parts[0]
    whole = g.components(v)
    if whole == [frozenset(v)]:
        return False                                      # line 5: a hedge
    if s in whole:
        return True                                       # line 6
    bigger = next(c for c in whole if s <= c)
    return _id(y, x & bigger, set(bigger), g)             # line 7


def _identifiable(parents: Dict[str, List[str]], children: Dict[str, List[str]], hidden: Set[str],
                  y: List[str], x: List[str], z: List[str]) -> bool:
    """Whether P(y | do(x), z) is identifiable from the observed variables:
    IDC (Shpitser & Pearl 2006), reducing to ID."""
    if not hidden or not x:
        return True
    x, z = list(x), list(z)
    moved = True
    while moved:
        moved = False
        for zi in z:
            # The graph with the arrows into x and out of zi removed.
            cut_parents = {v: ([] if v in x else [p for p in ps if p != zi]) for v, ps in parents.items()}
            cut_children = {v: [c for c in cs if c not in x and v != zi] for v, cs in children.items()}
            rest = set(x) | (set(z) - {zi})
            if _active_path(list(y), {zi}, rest, cut_parents, cut_children) is None:
                z.remove(zi)
                x.append(zi)
                moved = True
                break
    g = _Projection(parents, children, hidden)
    return _id(set(y) | set(z), set(x), set(g.observed), g)
