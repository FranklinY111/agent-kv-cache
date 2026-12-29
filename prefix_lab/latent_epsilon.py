"""A bounded, causal expansion of required menus. CPU-only single-slot replay."""
from itertools import permutations, combinations
from operator import index

import numpy as np

from latent_sets import HOME, INPUT, Prefix, catalog, inventory, lcp
from orchestrate_data import DOMAINS, ROOT, read, write


OUT = HOME / "epsilon"
EPSILONS = (0, 128, 256, 512, 1024)
BUDGET = 4096


def epsilon_order(prefix, resident, need, epsilon, focus=True):
    """Minimize THIS transition's fresh static tokens, then extra exposure.

    Arguments are a Prefix, a tuple of resident tool IDs, a tuple of distinct
    required IDs, an integer allowance in schema tokens and the focus flag.
    Optional schemas may appear only within the matched whole-block prefix.
    OverflowError requests a larger slot for the intact mandatory set.
    """
    old = tuple(map(index, resident))
    need = tuple(sorted(map(index, need)))
    epsilon = index(epsilon)
    if (epsilon < 0 or not need or len(set(old)) != len(old) or len(set(need)) != len(need)
            or any(i < 0 or i >= len(prefix.cat.names) for i in old + need)):
        raise ValueError("Invalid token allowance or menu IDs")
    budget = min(prefix.budget, BUDGET)
    base = prefix.size(need)
    if base > budget:
        raise OverflowError("Required menu exceeds the static budget")
    allowance = min(epsilon, budget - base) if focus else 0
    best = prefix.order(old, need)
    if not allowance or not old:
        return best
    # Every attainable expansion consists of the first j optional tools in
    # resident order. Prefix.order chooses the best branch, including the
    # delimiter when either sequence ends. Count the full close on a rewrite.
    best_cost = prefix.fresh(old, best)
    optional = []
    for tool in old:
        if tool in need:
            continue
        allowance -= prefix.weights[tool]
        if allowance < 0:
            break
        optional.append(tool)
        choice = prefix.order(old, need + tuple(optional))
        cost = prefix.fresh(old, choice)
        if cost < best_cost:
            best, best_cost = choice, cost
            if cost == 0:
                break
    return best


def replay(prefix, required, pred, focus, episodes, epsilon):
    """Use only current and previous inputs. No tool labels or future steps."""
    old = ()
    orders, stats = [], []
    for i, (row, top, low) in enumerate(zip(required, pred, focus, strict=True)):
        if i and episodes[i] != episodes[i - 1]:
            old = ()
        need = tuple(row.nonzero()[0].tolist())
        if int(top) not in need:
            raise ValueError("Missing top-1 in required menu")
        new = epsilon_order(prefix, old, need, epsilon, low)
        extra = set(new) - set(need)
        extra_tokens = sum(prefix.weights[j] for j in extra)
        if (not set(need).issubset(new) or not extra.issubset(old[:lcp(old, new)])
                or extra_tokens > (epsilon if low else 0) or prefix.size(new) > BUDGET):
            raise RuntimeError("Prefix expansion violates a constraint")
        fresh = prefix.fresh(old, new)
        stats.append((fresh, prefix.size(new), len(new), len(extra), extra_tokens,
                      bool(old and new != old), bool(extra and old != new), bool(extra and old == new)))
        orders.append(new)
        old = new
    fresh, size, width, extra, tokens, switched, partial, reused = np.asarray(stats, dtype=int).T
    cost = prefix.base_ms + prefix.slope * fresh + prefix.switch * switched
    report = dict(fresh=float(fresh.mean()), static=float(size.mean()), max_static=int(size.max()),
                  width=float(width.mean()), extra_tools=float(extra.mean()),
                  extra_tokens=float(tokens.mean()), max_extra_tokens=int(tokens.max()),
                  changed_with_extra=int(partial.sum()), reused_superset=int(reused.sum()),
                  switched=int(switched.sum()), modeled_prompt_ms=float(cost.mean()))
    return orders, report


def verify(prefix):
    """Exhaustive independent check on four tools, including stops and supersets."""
    tools = (0, 5, 6, 7)
    catalogues = [order for n in range(5) for order in permutations(tools, n)]
    needs = [need for n in range(1, 5) for need in combinations(tools, n)]
    tested = 0
    for old in catalogues:
        for need in needs:
            feasible = []
            for menu in catalogues[1:]:
                if not set(need).issubset(menu):
                    continue
                extra = set(menu) - set(need)
                if not extra.issubset(old[:lcp(old, menu)]) or prefix.size(menu) > prefix.budget:
                    continue
                cost = sum(prefix.weights[j] for j in extra)
                feasible.append((prefix.fresh(old, menu), cost))
            for eps in EPSILONS:
                winner = epsilon_order(prefix, old, need, eps)
                score = prefix.fresh(old, winner), prefix.size(winner) - prefix.size(need)
                if score != min(pair for pair in feasible if pair[1] <= eps):
                    raise AssertionError((old, need, eps, winner, score))
                tested += 1
    return tested


def verify_boundaries(prefix):
    old, need = (0, 5, 6, 7), (5, 7)
    allowance = prefix.size(old) - prefix.size(need)
    # Exact supersets, extra tokens outside focus, and static budget limits.
    assert epsilon_order(prefix, old, need, allowance) == old
    assert epsilon_order(prefix, old, need, allowance - 1) != old
    assert epsilon_order(prefix, old, need, allowance, False) == prefix.order(old, need)
    from copy import copy
    constrained = copy(prefix)
    constrained.budget = prefix.size(need)
    assert set(epsilon_order(constrained, old, need, allowance)) == set(need)
    constrained.budget -= 1
    try:
        epsilon_order(constrained, old, need, allowance)
    except OverflowError:
        pass
    else:
        raise AssertionError("Required menu overflow went unnoticed")
    # Matching a longer optional prefix can forfeit partial schema overlap
    # at the closing boundary. Never stop at the longest feasible prefix.
    x, y = (0,), (1,)
    assert prefix.fresh(x, y) < prefix.fresh(x, x + y)
    assert epsilon_order(prefix, x, y, prefix.weights[0]) == y


def run(domain):
    prefix = Prefix(catalog(*inventory(INPUT / domain)), read(HOME / "bench" / "report.json"), BUDGET)
    verify_boundaries(prefix)
    with np.load(ROOT / "scoped" / domain / "steps.npz") as archive:
        steps = dict(archive)
    if prefix.cat.names != steps["names"].tolist():
        raise ValueError("Tool IDs not aligned")
    with np.load(HOME / "sets" / f"{domain}.npz") as source:
        valid = source["valid"]
        if not np.array_equal(valid, steps["y"] >= 0):
            raise ValueError("Expected complete out-of-fold tool-call replay")
        episodes = steps["episode"][valid]
        report = dict(domain=domain, calls=len(episodes), budget=BUDGET,
                      exhaustive_cases=verify(prefix), levels={})
        for level, suffix in (("90", ""), ("80", "80")):
            required, pred, focus = (source[k + suffix][valid] for k in ("required", "pred", "focus"))
            rows = {}
            for eps in EPSILONS:
                orders, row = replay(prefix, required, pred, focus, episodes, eps)
                # Evaluate after the entire sequence has been decided.
                hit = np.array([y in menu for y, menu in zip(steps["y"][valid], orders, strict=True)])
                row.update(hits=int(hit.sum()), coverage=float(hit.mean()))
                rows[str(eps)] = row
                print(domain, level, eps, round(row["fresh"], 2), round(row["coverage"], 5),
                      round(row["extra_tools"], 3), row["changed_with_extra"], flush=True)
            report["levels"][level] = rows
    write(OUT / f"{domain}.json", report)
    return report


if __name__ == "__main__":
    for domain in DOMAINS:
        run(domain)
