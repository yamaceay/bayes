"""Shared test helpers: random networks and the brute-force oracle.

The oracle enumerates the full joint distribution straight from the
definitions in SEMANTICS.md. It is deliberately naive (no pruning, no
elimination order) so it is easy to check by reading.
"""
import itertools
import string

import numpy as np


def random_specs(rng, n_min=2, n_max=7, max_card=3, max_parents=3, zero_prob=0.0):
    """A random spec for BayesNet: {name: {'parents', 'values'}}, plus the
    variables in topological order and their cardinalities. The dict is in a
    random order, since definition order must not matter."""
    n = int(rng.integers(n_min, n_max + 1))
    names = [f"V{i}" for i in range(n)]
    cards = {v: int(rng.integers(2, max_card + 1)) for v in names}
    specs = {}
    for i, v in enumerate(names):
        k = int(rng.integers(0, min(i, max_parents) + 1))
        parents = sorted(rng.choice(names[:i], size=k, replace=False).tolist(), key=names.index) if k else []
        cols = int(np.prod([cards[p] for p in parents])) if parents else 1
        values = rng.dirichlet(np.ones(cards[v]), size=cols).T  # (card, cols), columns sum to 1
        if zero_prob:
            # Zero out some entries (keeping columns valid) to create impossible evidence.
            for c in range(cols):
                if rng.random() < zero_prob:
                    values[:, c] = 0.0
                    values[int(rng.integers(cards[v])), c] = 1.0
        specs[v] = {'parents': parents, 'values': values.tolist()}
    order = rng.permutation(n)
    return {names[i]: specs[names[i]] for i in order}, names, cards


def brute_joint(specs, do=None):
    """The joint distribution as an ndarray with one axis per variable (in
    the order of `names` returned), built as the product of all CPTs. With
    `do`, each intervened variable's CPT is replaced by an indicator of its
    forced state (the truncated factorisation). States are indices."""
    do = do or {}
    names = sorted(specs)
    cards = {v: len(s['values']) for v, s in specs.items()}
    letters = dict(zip(names, string.ascii_letters))
    operands, subscripts = [], []
    for v, s in specs.items():
        parents = s.get('parents', [])
        if v in do:
            table = np.zeros(cards[v])
            table[do[v]] = 1.0
            operands.append(table)
            subscripts.append(letters[v])
            continue
        table = np.asarray(s['values'], dtype=float).reshape([cards[v], *[cards[p] for p in parents]])
        operands.append(table)
        subscripts.append(letters[v] + ''.join(letters[p] for p in parents))
    joint = np.einsum(','.join(subscripts) + '->' + ''.join(letters[n] for n in names), *operands)
    return joint, names


def brute_query(specs, variables, evidence=None, do=None):
    """P(variables | do, evidence) by enumeration, as an ndarray with axes in
    the order of `variables`. Returns None when the evidence has probability 0."""
    evidence = evidence or {}
    joint, names = brute_joint(specs, do)
    index = tuple(evidence[n] if n in evidence else slice(None) for n in names)
    kept = [n for n in names if n not in evidence]
    sub = joint[index]
    other_axes = tuple(i for i, n in enumerate(kept) if n not in variables)
    marg = sub.sum(axis=other_axes)
    remaining = [n for n in kept if n in variables]
    marg = np.transpose(marg, [remaining.index(v) for v in variables])
    total = marg.sum()
    if total <= 0:
        return None
    return marg / total


def random_query(rng, names, cards, max_query=3, max_evidence=3):
    """Random disjoint query variables and evidence (states as indices)."""
    shuffled = list(rng.permutation(names))
    nq = int(rng.integers(1, min(max_query, len(names)) + 1))
    q = shuffled[:nq]
    rest = shuffled[nq:]
    ne = int(rng.integers(0, min(max_evidence, len(rest)) + 1))
    ev = {v: int(rng.integers(cards[v])) for v in rest[:ne]}
    return q, ev, rest[ne:]


def all_assignments(cards, variables):
    return itertools.product(*[range(cards[v]) for v in variables])
