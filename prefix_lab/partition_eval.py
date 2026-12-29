"""Frozen-topology evaluation. Test labels select slots solely for cost accounting."""
import random
import numpy as np


def packing(cat, budget, count, rng=None):
    """Longest-first balanced control or randomized feasible packing."""
    order = sorted(cat.ids.values(), key=lambda x: -cat.size(x))
    if rng:
        rng.shuffle(order)
    groups = [0] * count

    def place(i):
        if i == len(order):
            return all(groups)
        slots = sorted(range(count), key=lambda j: cat.size(groups[j]))
        if rng:
            rng.shuffle(slots)
        empty = groups.count(0)
        visited_empty = False
        for j in slots:
            if groups[j] and empty == len(order) - i:
                continue
            if not groups[j]:
                if visited_empty:
                    continue
                visited_empty = True
            if cat.size(groups[j] | order[i]) <= budget:
                groups[j] |= order[i]
                if place(i + 1):
                    return True
                groups[j] ^= order[i]
        return False
    if not place(0):
        raise ValueError("Cannot pack into the requested number of slots")
    return dict(cat.compile(groups, budget), core=None)


def lexical(cat, schemas, budget, count):
    """Average-link agglomeration of tool/argument names, respecting capacity."""
    def vocabulary(name):
        params = schemas[name]["function"].get("parameters", {}).get("properties", {})
        return {w.lower() for field in [name, *params] for w in field.split("_") if w}
    words = {x: vocabulary(x) for x in schemas}
    sim = {(x, y): len(a & b)/max(1, len(a | b))
           for x, a in words.items() for y, b in words.items()}
    sets = [(name,) for name in sorted(schemas)]
    while len(sets) > count:
        pairs = [(-sum(sim[x, y] for x in a for y in b)/(len(a)*len(b)), a, b)
                 for i, a in enumerate(sets) for b in sets[i+1:]
                 if cat.size(cat.mask(a+b)) <= budget]
        if not pairs:
            raise ValueError("Agglomeration reached capacity before target group count")
        _, a, b = min(pairs)
        sets = sorted([g for g in sets if g not in (a, b)] + [tuple(sorted(a+b))])
    return dict(cat.compile([cat.mask(x) for x in sets], budget), core=None)


def route(plan, actions, causal=False):
    """Return one slot per action. Offline lookahead is deliberately explicit."""
    mapping, core = plan["skill_to_slot"], plan.get("core")
    target = None if causal else next((mapping[x] for x in actions if x != core), None)
    sequence = []
    for t in actions:
        if t != core:
            j = mapping[t]
        elif sequence:
            j = sequence[-1]
        else:
            j = mapping[t] if target is None else target
        if t not in plan["slots"][j]["tools"]:
            raise ValueError(f"Action {t} unavailable in selected slot")
        sequence.append(j)
    return sequence


def evaluate(plan, events, budget, single_length, base):
    lengths = [s["tokens"] for s in plan["slots"]]
    stored = sum(lengths)
    rows = []
    resident = set()
    for a in events:
        required = set(route(plan, a))
        ordered = route(plan, a, causal=True)
        resident.update(ordered)
        rows.append([sum(lengths[j] for j in required), max(0, len(required)-1),
                     sum(lengths[j] for j in set(ordered)), max(0, len(set(ordered))-1),
                     sum(j != k for j, k in zip(ordered, ordered[1:]))])
    rows = np.array(rows, dtype=float)
    cold, fanout, causal, extra, switches = rows.mean(axis=0)
    nonempty = np.array([bool(x) for x in events])
    result = dict(slots=len(lengths), sizes=lengths, fits=max(lengths) <= budget,
                  stored=stored, policy_and_wrapper_copies=(len(lengths)-1)*base,
                  duplicate_schema=stored-single_length-(len(lengths)-1)*base,
                  shared=plan.get("core"), cold=float(cold),
                  cold_nonempty=float(rows[nonempty, 0].mean()) if nonempty.any() else None,
                  additional_slots=int(rows[:, 1].sum()), extra_per_task=float(fanout),
                  multi_slot_tasks=int((rows[:, 1] > 0).sum()),
                  causal_cold=float(causal), causal_extra=float(extra),
                  causal_switches=int(rows[:, 4].sum()),
                  persistent_total=sum(lengths[j] for j in resident),
                  test_score=float(cold + .25*stored + 512*fanout))
    return result, rows


def random_control(cat, events, budget, count):
    rng = random.Random(42)
    draws = []
    for _ in range(100):
        plan = packing(cat, budget, count, rng)
        draws.append(evaluate(plan, events, budget, cat.size(cat.all), cat.base)[0])
    return {key: [float(v) for v in np.percentile([r[key] for r in draws], [5, 50, 95])]
            for key in ("cold", "additional_slots", "causal_switches", "test_score")}


def paired(rows, base):
    diff = rows - base
    rng = np.random.default_rng(42)
    ids = rng.integers(0, len(rows), (5000, len(rows)))
    result = {}
    for i, name in enumerate(("cold", "extra", "causal_cold", "causal_extra", "switches")):
        if i >= diff.shape[1]:
            break
        delta = diff[:, i]
        result[name] = [float(np.mean(delta)), *map(float, np.percentile(
            delta[ids].mean(axis=1), [2.5, 97.5]))]
    return result
