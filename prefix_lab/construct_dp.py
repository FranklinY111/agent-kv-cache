"""Exact, joint ownership, replication, document and prefix allocation for small catalogs.

A token block is either part of an immutable root, repeatable, or local to one leaf.
A row specifies a feasible *complete* leaf. Its base cost already includes any
cost for its private suffix. This module makes no assumptions about tool names.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
import math
import numpy as np
from numba import njit


def mask(items):
    ans = 0
    for i in items:
        if int(i) < 0:
            raise ValueError(i)
        ans |= 1 << int(i)
    return ans


def bits(s):
    s = int(s)
    if s < 0:
        raise ValueError(s)
    while s:
        bit = s & -s
        yield bit.bit_length() - 1
        s ^= bit


@lru_cache(None)
def indicators(n):
    if not 0 <= n <= 20:
        raise ValueError(n)
    a = np.arange(1 << n, dtype=np.int64)
    m = np.array((a[:, None] >> np.arange(n)) & 1, dtype=float)
    m.flags.writeable = False
    return m


def entering(initial, transitions):
    """Weight of cold entries and moves *into* each subset from outside.

    Rows of transitions are previous owners. Diagonal transitions never enter.
    This works for counts, probabilities, and history sizes on directed arcs.
    """
    t = np.asarray(transitions, dtype=float)
    cold = np.asarray(initial, dtype=float)
    if t.shape != (len(cold), len(cold)) or cold.ndim != 1:
        raise ValueError('Incompatible flow shapes')
    if not np.isfinite(t).all() or not np.isfinite(cold).all() or t.min() < 0 or cold.min() < 0:
        raise ValueError('Flows must be nonnegative and finite')
    x = indicators(len(cold))
    return x @ cold + (((1. - x) @ t) * x).sum(axis=1)


@njit(cache=True)
def _solve(table, price, size, advance):
    # At S, combine two strict subsets on the *same* already-paid path J.
    # Layer order is topological. No recursion or enumeration of permutations.
    rows, cols = table.shape
    for s in range(1, rows):
        # Force the least significant bit of s into right to break symmetry.
        rem = s & (s - 1)
        left = rem
        while left:
            right = s ^ left
            for j in range(cols):
                score = table[left, j] + table[right, j]
                if score < table[s, j]:
                    table[s, j] = score
            left = (left - 1) & rem
        # In descending mask order, promote the next shared block. Requiring
        # exact J for a terminal prevents accidentally leaving a document out.
        for j in range(cols - 2, -1, -1):
            best = table[s, j]
            for b in range(len(size)):
                nxt = advance[j, b]
                if nxt < 0:
                    continue
                val = price[s] * size[b] + table[s, nxt]
                if val < best:
                    best = val
            table[s, j] = best


@dataclass(frozen=True)
class Result:
    value: float
    # A tree node is (owner mask, prefix addition, row id or -1, children).
    tree: tuple
    seconds: float
    states: int
    bytes: int
    nrows: int

    def paths(self):
        def visit(node, path):
            s, add, index, kids = node
            path = path + tuple(add)
            if index >= 0:
                yield s, path, index
            else:
                for child in kids:
                    yield from visit(child, path)
        return list(visit(self.tree, ()))


def automaton(size, required_before=None, forbidden_before=None):
    """Compress impossible masks, e.g. tools seen before a mandatory opener."""
    p = len(size)
    if p > 20:
        raise ValueError("Exact movable-block automaton limited to 20 bits")
    cols = 1 << p
    def check(raw):
        z = np.zeros(p, np.int64) if raw is None else np.array(raw, dtype=np.int64)
        if z.shape != (p,) or (z < 0).any() or (z >= cols).any():
            raise ValueError("Bad predecessor masks")
        return z
    req, ban = check(required_before), check(forbidden_before)
    valid = np.zeros(cols, bool)
    valid[0] = True
    advance = np.full((cols, p), -1, np.int32)
    for j in range(cols):
        if not valid[j]:
            continue
        for b in range(p):
            flag = 1 << b
            if j & flag or j & req[b] != req[b] or j & ban[b]:
                continue
            valid[j | flag] = True
            advance[j, b] = j | flag
    labels = np.flatnonzero(valid)
    # Extra sentinel at -1 for missing transitions.
    lookup = np.full(cols + 1, -1, np.int32)
    lookup[labels] = np.arange(len(labels))
    return labels, lookup, lookup[advance[labels]]


def solve(owners, common, cost, price, size, *, required_before=None, forbidden_before=None, max_bytes=2**30):
    """Optimize over every feasible core partition and every ordered sharing tree.

    owners[j] is the nonempty core bitset of option j. common[j] contains *all*
    sharable blocks on that leaf. cost[j] includes private tokens, history,
    prediction loss, width and any cohesion penalties. price[S] is the weight
    of entering S plus the price for storing one trie token. size[b] is the
    exact token length of movable block b. A fixed global root can be omitted.
    required_before[b] optionally lists mandatory blocks before b for all leaves
    using b. forbidden_before[b] may additionally rule out blocks which would
    make b illegal. Labels without a valid acquisition sequence cannot be reached.
    """
    owners, common = [np.ascontiguousarray(x, dtype=np.int64) for x in (owners, common)]
    cost, price, size = [np.ascontiguousarray(x, dtype=float) for x in (cost, price, size)]
    n = len(price).bit_length() - 1
    if not (1 <= n <= 20 and len(price) == 1 << n and len(size) < 31):
        raise ValueError("Expected one price per owner subset and <31 repeatable blocks")
    if owners.ndim != 1 or not len(owners) or common.shape != owners.shape or cost.shape != owners.shape:
        raise ValueError("Leaf arrays of equal nonzero length required")
    if size.ndim != 1 or price.ndim != 1 or (size < 0).any() or (price < 0).any():
        raise ValueError("Invalid prices or sizes")
    if not all(np.isfinite(z).all() for z in (cost, size, price)):
        raise ValueError("Non-finite input")
    bound, cols = 1 << n, 1 << len(size)
    if owners.min() <= 0 or owners.max() >= bound or common.min() < 0 or common.max() >= cols:
        raise ValueError("Bad mask")
    labels, lookup, advance = automaton(size, required_before, forbidden_before)
    cols = len(labels)
    if bound * cols * 8 > max_bytes:
        raise MemoryError(f"Need {bound*cols*8} bytes for exact DP, cap {max_bytes}")
    start = perf_counter()
    table = np.full((bound, cols), np.inf)
    ok = lookup[common] >= 0
    np.minimum.at(table, (owners[ok], lookup[common[ok]]), cost[ok])
    _solve(table, price, size, advance)
    value = float(table[-1, 0])
    if not np.isfinite(value):
        raise ValueError("No feasible partition and prefix tree")

    def trace(s, j):
        add = []
        while True:
            best = table[s, j]
            taken = False
            for b in range(len(size)):
                nxt = advance[j, b]
                if nxt < 0:
                    continue
                if best == price[s] * size[b] + table[s, nxt]:
                    j = nxt
                    add.append(b)
                    taken = True
                    break
            if not taken:
                break
        rows = np.flatnonzero((owners == s) & (common == labels[j]) & (cost == best))
        if len(rows):
            return s, tuple(add), int(rows[0]), ()
        rem = s & (s-1)
        a = rem
        while a:
            b = s ^ a
            if best == table[a, j] + table[b, j]:
                return s, tuple(add), -1, (trace(a, j), trace(b, j))
            a = (a-1) & rem
        raise AssertionError("Unreachable backpointer")

    tree = trace(bound-1, 0)
    ans = Result(value, tree, perf_counter()-start, int(table.size), int(table.nbytes), len(owners))
    assert sum(s for s, _, _ in ans.paths()) == bound-1
    for s, path, k in ans.paths():
        assert owners[k] == s and mask(path) == common[k] and len(path) == len(set(path))
    check = evaluate_tree(tree, price, size, cost)
    assert math.isclose(value, check, rel_tol=1.e-10, abs_tol=1.e-8), (value, check)
    return ans


def evaluate_tree(tree, price, size, cost):
    s, add, row, kids = tree
    val = float(price[s]) * sum(float(size[b]) for b in add)
    if row >= 0:
        return val + float(cost[row])
    return val + sum(evaluate_tree(k, price, size, cost) for k in kids)
