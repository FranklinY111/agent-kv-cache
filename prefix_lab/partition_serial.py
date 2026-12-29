"""Exploratory single-physical-slot layouts for sequential tool workloads.

Prefix = invariant policy trunk + a distinct digit + scoped schemas + user boundary.
A different catalog rewrites the entire branch. Same-branch uses are free here.
"""
from collections import Counter
import numpy as np

from partition import Columns, solve
from partition_eval import packing, paired, route
from partition_run import MAIN, BUDGETS, DOMAINS, read
from partition_tau import (INPUT, OUT, actions, catalog, inventory, dependency_prior, length,
                           tokenizer, write)

GAMMA = 512.
TAG = "Slot "
EXTRA = length(TAG + "0\n")


def workflows(schemas):
    rows = dependency_prior(schemas)
    for row in rows:
        start = sorted(set(row["tools"]) - set(row["direct"]) - {row["target"]})
        yield start + row["direct"] + [row["target"]]


def compiled(cat, plan):
    """Re-emit unreplicated blocks. Verify every exact switch boundary."""
    if plan.get("core") is not None:
        raise ValueError("Serial layout uses disjoint schemas")
    wide = len(plan["slots"]) > 10
    root = cat.open + cat.middle + ("Slot\n" if wide else TAG)
    prefix_ids = tokenizer().encode(root, add_special_tokens=False).ids
    digits, slots = set(), []
    for s in plan["slots"]:
        j = s["slot"]
        suffix = s["prefix"].removeprefix(cat.open + cat.middle)
        text = root + (chr(65+j) if wide else str(j)) + "\n" + suffix
        ids = tokenizer().encode(text, add_special_tokens=False).ids
        if (ids[:len(prefix_ids)] != prefix_ids or ids[len(prefix_ids)] in digits
                or len(ids) != s["tokens"] + EXTRA):
            raise ValueError("Non-additive serial prefix or ambiguous branch")
        digits.add(ids[len(prefix_ids)])
        slots.append(dict(s, prefix=text, tokens=len(ids)))
    return dict(slots=slots, skill_to_slot=plan["skill_to_slot"], trunk=len(prefix_ids),
                core=None, budget=plan["budget"]+EXTRA)


def entries(cols, sequences):
    """Count initial arrivals plus directed transitions from outside each block."""
    first, edges = Counter(), Counter()
    for seq in sequences:
        ids = [cols.cat.ids[x] for x in seq]
        if ids:
            first[ids[0]] += 1
        edges.update(zip(ids, ids[1:]))
    visits = np.zeros(len(cols.m), dtype=float)
    for i, n in first.items():
        visits += n * ((cols.m & i) != 0)
    for (i, j), n in edges.items():
        visits += n * (((cols.m & i) == 0) & ((cols.m & j) != 0))
    return visits / len(sequences)


def fit(cat, sequences, budget, max_slots=6, cut_only=False):
    cols = Columns(cat, budget-EXTRA)
    trunk = length(cat.open + cat.middle + TAG)
    visits = entries(cols, sequences)
    costs = visits if cut_only else (cols.size.astype(float) + EXTRA - trunk + GAMMA) * visits
    choice, cert = solve(cols, costs, max_slots, price_slots=True)
    if choice is None:
        raise ValueError("No serial solution")
    plan = compiled(cat, cat.compile(choice, budget-EXTRA))
    cert["offset_to_add"] = (-1 if cut_only else trunk-GAMMA)*sum(map(bool, sequences))/len(sequences)
    cert["objective"] = cert["cost"] + cert["offset_to_add"]
    return plan, cert


def measure(plan, events):
    sizes = [s["tokens"] for s in plan["slots"]]
    root = plan["trunk"]
    rows = []
    for event in events:
        order = route(plan, event, causal=True)
        runs = [j for i, j in enumerate(order) if not i or j != order[i-1]]
        base = root if runs else 0
        cold = base + sum(sizes[j] - root for j in runs)
        ideal_fork = base + sum(sizes[j] - root for j in set(runs))
        rows.append([cold, max(0, len(runs)-1), ideal_fork])
    data = np.array(rows, dtype=float)
    return dict(sizes=sizes, max_tokens=max(sizes), num_slots=len(sizes), physical=1,
                mean_tokens=float(data[:, 0].mean()), total_tokens=int(data[:, 0].sum()),
                switches=int(data[:, 1].sum()), mean_switches=float(data[:, 1].mean()),
                ideal_fork_tokens=float(data[:, 2].mean()),
                score=float(np.mean(data[:, 0] + GAMMA*data[:, 1]))), data


def build(folder, out):
    schemas, policy = inventory(folder)
    cat = catalog(schemas, policy)
    flows = list(workflows(schemas))
    write(out / "workflows.json", flows)
    for b in BUDGETS:
        plan, cert = fit(cat, flows, b)
        controls = {"serial": plan}
        controls["balanced_k"] = compiled(cat, packing(cat, b-EXTRA, len(plan["slots"])))
        original = read((out.parent if b == MAIN else out.parent / str(b)) / "plans.json")
        for name in ("balanced", "auto"):
            p = original[name]
            if not p.get("core") and max(s["tokens"] for s in p["slots"])+EXTRA <= b:
                controls[name] = compiled(cat, p)
        score, _ = measure(plan, flows)
        if abs(score["score"] - cert["objective"]) > 1e-5:
            raise RuntimeError("Pricing and sequential replay disagree")
        write(out / str(b) / "plans.json", controls)
        write(out / str(b) / "certificate.json", cert)


def score(folder, out):
    events = actions(folder / "tasks_test.py")
    results = {}
    for b in BUDGETS:
        plans = read(out / str(b) / "plans.json")
        rows, stats = {}, {}
        for k, plan in plans.items():
            stats[k], rows[k] = measure(plan, events)
        differences = {}
        for k in stats:
            if k == "serial":
                continue
            d = paired(rows["serial"][:, :2], rows[k][:, :2])
            differences[k] = dict(tokens=d["cold"], switches=d["extra"])
        results[b] = dict(methods=stats, serial_minus_control=differences)
        write(out / str(b) / "per_task.json", {k: v.astype(int).tolist() for k, v in rows.items()})
        print(folder.name, b, {k: (v["sizes"], round(v["mean_tokens"], 1), v["switches"])
                                for k, v in stats.items()})
    write(out / "report.json", results)


if __name__ == "__main__":
    for domain in DOMAINS:
        build(INPUT / domain, OUT / domain / "serial")
    for domain in DOMAINS:
        score(INPUT / domain, OUT / domain / "serial")
