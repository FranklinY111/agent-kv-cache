"""Capacity-constrained set partitioning for fixed, pinned executor prefixes.

The optimizer sees anonymous sets of atomic capabilities, shared resources,
and requests. No domain map, language features, or evaluation labels enter it.
"""
from array import array
from collections import Counter
from functools import lru_cache
import json

import numpy as np


def bits(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask ^= b


class Catalog:
    """A skill owns a heading and requires a union of resources (tool schemas)."""
    def __init__(self, heads, links, tools, length, policy=""):
        if set(heads) != set(links) or not heads:
            raise ValueError("Expected nonempty matching headers and dependencies")
        self.names = sorted(heads)
        self.ids = {name: 1 << i for i, name in enumerate(self.names)}
        self.all = (1 << len(heads)) - 1
        self.resources = sorted(set().union(*links.values()))
        self.unbound = sorted(set(tools) - set(self.resources))
        if set(self.resources) - set(tools):
            raise ValueError("Undefined tool")
        self.length = length
        self.open = ("<|im_start|>system\nFollow the policy. Propose only the requested "
                     "actions using the listed tools. Report missing information.\n"
                     + (policy.rstrip() + "\n" if policy else "") + "Skills\n")
        self.middle = "Tools (JSON Lines)\n"
        self.close = "<|im_end|>\n<|im_start|>user\n"
        self.base = sum(map(length, (self.open, self.middle, self.close)))
        self.head = [heads[s].strip() + "\n" if heads[s].strip() else "" for s in self.names]
        self.tool = [json.dumps(tools[t], ensure_ascii=False, separators=(",", ":")) + "\n"
                     for t in self.resources]
        self.h = list(map(length, self.head))
        self.w = list(map(length, self.tool))
        rid = {t: 1 << i for i, t in enumerate(self.resources)}
        self.req = [sum(rid[t] for t in set(links[s])) for s in self.names]

    def mask(self, names):
        return sum(self.ids[s] for s in set(names))

    def union(self, mask):
        tools = 0
        for i in bits(mask):
            tools |= self.req[i]
        return tools

    def size(self, mask):
        return (self.base + sum(self.h[i] for i in bits(mask))
                + sum(self.w[j] for j in bits(self.union(mask))))

    def compile(self, blocks, budget):
        seen, slots, mapping = 0, [], {}
        for k, m in enumerate(sorted(map(int, blocks))):
            if m <= 0 or m & ~self.all or seen & m:
                raise ValueError("Invalid or duplicate skill assignment")
            seen |= m
            u = self.union(m)
            prefix = (self.open + "".join(self.head[i] for i in bits(m))
                      + self.middle + "".join(self.tool[j] for j in bits(u)) + self.close)
            size = self.length(prefix)
            if size != self.size(m):
                raise ValueError(f"Token boundary changed at slot {k}: {size} != {self.size(m)}")
            if size > budget:
                raise ValueError(f"Slot {k} exceeds {budget}")
            names = [self.names[i] for i in bits(m)]
            mapping.update({name: k for name in names})
            slots.append(dict(slot=k, skills=names, tools=[self.resources[i] for i in bits(u)],
                              tokens=size, prefix=prefix))
        if seen != self.all:
            raise ValueError("Incomplete partition")
        return dict(budget=budget, skill_to_slot=mapping, slots=slots, unbound=self.unbound)


def dispatch(plan, skills):
    """Map a known request bundle, putting the core in the first non-core slot."""
    skills = list(dict.fromkeys(skills))
    core = plan.get("core")
    mapping = plan["skill_to_slot"]
    first = next((mapping[x] for x in skills if x != core), None)
    requests = {}
    for s in skills:
        k = first if s == core and first is not None else mapping[s]
        requests.setdefault(k, []).append(s)
    return requests


class Columns:
    """Expand feasible subsets once, pruning infeasible subtrees by monotonicity."""
    def __init__(self, cat, budget, limit=8_000_000):
        self.cat, self.budget = cat, budget
        n = len(cat.names)
        if n > 32:
            raise ValueError("Complete pricing supports at most 32 atoms")
        for i, name in enumerate(cat.names):
            if cat.size(1 << i) > budget:
                raise ValueError(f"Atomic skill {name} needs {cat.size(1 << i)} tokens")
        masks, sizes = array("I"), array("I")
        req, h = cat.req, cat.h

        @lru_cache(maxsize=16384)
        def weight(tools):
            return sum(cat.w[j] for j in bits(tools))

        def visit(end, mask, tools, size):
            for i in range(end):
                total = size + h[i] + weight(req[i] & ~tools)
                if total <= budget:
                    if len(masks) >= limit:
                        raise ValueError("Too many columns for complete pricing")
                    m = mask | (1 << i)
                    masks.append(m)
                    sizes.append(total)
                    visit(i, m, tools | req[i], total)
        visit(n, 0, 0, cat.base)
        # Pre-order, descending bit positions along paths -> masks strictly increasing.
        self.m = np.frombuffer(masks, dtype=np.uint32)
        self.size = np.frombuffer(sizes, dtype=np.uint32)
        self.n = n

    def hits(self, events):
        counts = Counter(events)
        if not counts:
            raise ValueError("No exposure observations")
        hits = np.zeros(len(self.m), dtype=np.int64)
        for mask, weight in counts.items():
            if mask < 0 or mask & ~self.cat.all:
                raise ValueError("Unknown event skill")
            hits += (self.m & mask != 0) * weight
        return hits / sum(counts.values())


def _matrix(masks, n):
    return ((masks[None, :] >> np.arange(n, dtype=np.uint32)[:, None]) & 1).astype(float)


def _prices(masks, dual):
    # Tabulate subset sums in chunks instead of materializing n x 2^n floats.
    total = np.zeros(len(masks))
    for offset in range(0, len(dual), 16):
        table = np.zeros(1)
        for price in dual[offset:offset+16]:
            table = np.concatenate([table, table + price])
        total += table[(masks >> offset) & 65535]
    return total


def solve(cols, costs, max_slots, cutoff=np.inf, *, price_slots=False):
    """Return best partition no worse than cutoff, or a reason for exclusion.

    The default pricing relaxation drops the slot count limit. For feasible dual y
    every reduced cost is nonnegative, and the sum on a partition exactly
    equals cost minus sum(y). With a nonpositive slot price this becomes a
    lower bound on the gap. So columns exceeding the entire incumbent gap
    cannot improve the incumbent. No partial set of columns certifies its own
    optimality: price *all* subsets before screening.
    """
    from scipy.optimize import linprog, milp, Bounds, LinearConstraint
    n, masks = cols.n, cols.m
    c = np.asarray(costs, dtype=float)
    if c.shape != masks.shape or not np.all(np.isfinite(c)) or max_slots < 1:
        raise ValueError("Invalid costs or slot limit")
    active = np.searchsorted(masks, np.array([1 << i for i in range(n)], dtype=np.uint32))
    ones = np.ones(n)
    tol = 1e-6
    z = 0.
    for step in range(100):
        a = _matrix(masks[active], n)
        if price_slots:
            # Artificial excess-slot variable keeps the singleton basis feasible.
            penalty = n * max(1., float(abs(c).max()))
            lp = linprog(np.r_[c[active], penalty],
                         A_ub=np.r_[np.ones(len(active)), -1][None, :], b_ub=[max_slots],
                         A_eq=np.column_stack([a, np.zeros(n)]), b_eq=ones, method="highs-ds")
        else:
            lp = linprog(c[active], A_eq=a, b_eq=ones, method="highs-ds")
        if not lp.success:
            raise RuntimeError(lp.message)
        if price_slots:
            z = min(0., float(lp.ineqlin.marginals[0]))
        y = lp.eqlin.marginals
        reduced = c - _prices(masks, y) - z
        neg = np.flatnonzero(reduced < -tol)
        if not len(neg) or step == 99:
            break
        if len(neg) > 128:
            neg = neg[np.argpartition(reduced[neg], 127)[:128]]
        active = np.union1d(active, neg)
    # Repair dual feasibility even on early loop termination / roundoff.
    y = y + min(0., float(reduced.min())) - 1e-9
    rc = c - _prices(masks, y) - z
    lb = float(y.sum()) + max_slots*z
    info = dict(columns=len(masks), lp_lower=lb, prices=y.tolist(), slot_price=z, iterations=step+1)
    if lb > cutoff + tol:
        return None, dict(info, status="dual_pruned", lower=lb)

    def integer(indices):
        if not len(indices):
            return None
        a = np.vstack((_matrix(masks[indices], n), np.ones(len(indices))))
        constraints = LinearConstraint(a, np.r_[ones, 1], np.r_[ones, max_slots])
        result = milp(c[indices], integrality=1, bounds=Bounds(0, 1),
                      constraints=constraints, options={"mip_rel_gap": 0.})
        if result.status == 2:
            return None
        if not result.success:
            raise RuntimeError(result.message)
        selected = indices[result.x > .5]
        if (len(selected) > max_slots or
                not np.all(_matrix(masks[selected], n).sum(axis=1) == 1)):
            raise RuntimeError("Solver returned a non-partition")
        return selected, float(c[selected].sum()), float(result.mip_dual_bound)

    x = lp.x[:len(active)]
    if np.all(np.minimum(abs(x), abs(1-x)) < 1e-8) and x.sum() <= max_slots + tol:
        choice = active[x > .5]
        upper = float(c[choice].sum())
        if upper - lb < tol and np.all(_matrix(masks[choice], n).sum(axis=1) == 1):
            return masks[choice].tolist(), dict(info, status="integral", lower=lb, cost=upper)
    if not np.isfinite(cutoff):
        candidate = integer(active)
        if candidate is not None:
            cutoff = candidate[1]
    keep = np.flatnonzero(rc <= cutoff - lb + tol)
    info["retained"] = len(keep)
    best = integer(keep)
    if best is None:
        return None, dict(info, status="excluded" if np.isfinite(cutoff) else "infeasible",
                          lower=float(cutoff) if np.isfinite(cutoff) else None)
    choice, upper, mip_lb = best
    if upper > cutoff + tol:
        return None, dict(info, status="excluded", lower=float(cutoff))
    return masks[choice].tolist(), dict(info, status="integer", cost=upper,
                                        lower=min(mip_lb, cutoff))


def projected(event, core_bit):
    """A replicated schema needs its home only on a core-only request."""
    return (event & ~core_bit) or event


def optimize(factory, workload, budget, max_slots=6, replicas=True,
             storage=.25, extra=512.):
    """workload is [(weight, list of task masks)]. Enumerate the shared schema."""
    cat = factory(None)
    total = sum(w for w, _ in workload)
    if total <= 0 or any(w < 0 or not events for w, events in workload):
        raise ValueError("Invalid workload mixture")
    offset = extra * sum(w * sum(bool(x) for x in es)/len(es) for w, es in workload)/total
    best, incumbent, audit = None, np.inf, []
    for core in [None] + (cat.names if replicas else []):
        c = factory(core)
        bit = c.ids.get(core, 0)
        if any(c.size(i) > budget for i in c.ids.values()):
            audit.append(dict(core=core, status="oversize"))
            continue
        cols = Columns(c, budget)
        hits = sum(w * cols.hits([projected(m, bit) for m in es]) for w, es in workload)/total
        cost = storage * cols.size + (cols.size.astype(float) + extra) * hits
        blocks, result = solve(cols, cost, max_slots, incumbent)
        audit.append(dict(core=core, **result))
        if blocks is not None and result["cost"] < incumbent - 1e-7:
            incumbent = result["cost"]
            best = c.compile(blocks, budget)
            best.update(core=core, objective=incumbent-offset)
    if best is None:
        raise ValueError("No feasible slot layout")
    lower = min(r["lower"] for r in audit if r.get("lower") is not None) - offset
    return best, dict(lower=lower, upper=incumbent-offset, offset=offset,
                      gap=max(0., incumbent-offset-lower), candidates=audit)

