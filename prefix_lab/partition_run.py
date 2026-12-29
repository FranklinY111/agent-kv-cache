"""Compile stable executor slots from an inventory and training requests."""
import argparse
from functools import partial
import json

from partition import optimize
from partition_tau import (INPUT, OUT, actions, catalog, inventory, write, prior,
                           dependency_prior)
from partition_eval import evaluate, paired, random_control, packing

MAIN = 2560
BUDGETS = (MAIN, 2048, 3072, 4096)
DOMAINS = ("retail", "airline")


def smoke():
    path = OUT / "inventory_smoke.json"
    counts = {}
    for folder in sorted(INPUT.iterdir()):
        c = catalog(*inventory(folder))
        counts[folder.name] = dict(tools=len(c.names), base=c.base, mono=c.size(c.all))
    write(path, counts)
    assert path.is_file() and counts
    print(path)



def build(folder, out):
    schemas, policy = inventory(folder)
    factory = partial(catalog, schemas, policy)
    cat = factory(None)
    train = folder / "tasks_train.py"
    history = actions(train) if train.exists() else []
    p, f = prior(schemas, policy), dependency_prior(schemas)
    write(out / "graph.json", dict(lexical=p, inferred_dependencies=f,
          train_tasks=len(history), observed_tools=sorted(set().union(*history))))
    sources = dict(prior=[cat.mask(e["tools"]) for e in p],
                   flow=[cat.mask(e["tools"]) for e in f],
                   history=[cat.mask(a) for a in history])
    mixed = ["prior", "history"] if history else ["prior"]
    for budget in BUDGETS:
        plans, proofs = {}, {}
        path = out if budget == MAIN else out / str(budget)

        def fit(name, source_names, replicas=True):
            workload = [(1, sources[src]) for src in source_names]
            plan, proof = optimize(factory, workload, budget, replicas=replicas)
            plan["sources"] = source_names
            plans[name], proofs[name] = plan, proof

        fit("auto", mixed)
        fit("flow", ["flow"])
        k = len(plans["auto"]["slots"])
        plans["balanced"] = packing(cat, budget, k)
        if budget == MAIN:
            if history:
                fit("history", ["history"])
                fit("prior", ["prior"])
            else:
                plans["prior"], proofs["prior"] = plans["auto"], proofs["auto"]
            fit("flow_mix", ["flow", "prior"])
            fit("no_replica", mixed, False)
            size = cat.size(cat.all)
            plans["mono"] = dict(cat.compile([cat.all], max(budget, size)), core=None)
        write(path / "plans.json", plans)
        write(path / "certificates.json", proofs)
        print(folder.name, budget, {k: (len(v["slots"]), v["core"]) for k, v in plans.items()},
              flush=True)


def read(path):
    return json.loads(path.read_bytes())


def score(folder, out):
    # This is the only point where the reference test actions are opened.
    cat = catalog(*inventory(folder))
    events = actions(folder / "tasks_test.py")
    graph = read(out / "graph.json")
    tools = sorted(set().union(*events))
    if set(tools) - set(cat.names):
        raise ValueError("Unknown tool in reference task")
    write(out / "events.json", events)
    report = dict(tasks=len(events), nonempty=sum(bool(a) for a in events),
                  total_actions=sum(map(len, events)), test_tools=tools, tools=len(cat.names),
                  train_tasks=graph["train_tasks"], train_tools=graph["observed_tools"],
                  shared_context=cat.base, mono_tokens=cat.size(cat.all), budgets={})
    for b in BUDGETS:
        path = out if b == MAIN else out / str(b)
        plans = read(path / "plans.json")
        profiles, samples = {}, {}
        for name, plan in plans.items():
            profiles[name], samples[name] = evaluate(plan, events, b, cat.size(cat.all), cat.base)
            if name != "mono" and not profiles[name]["fits"]:
                raise ValueError("Budget exceeded")
        result = dict(methods=profiles)
        if b == MAIN:
            result.update(difference_from_balanced={k: paired(v, samples["balanced"])
                          for k, v in samples.items() if k != "balanced"},
                          random_p05_p50_p95=random_control(cat, events, b, profiles["auto"]["slots"]))
            write(out / "per_task.json", {k: v.astype(int).tolist() for k, v in samples.items()})
        report["budgets"][str(b)] = result
    write(out / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--compile-only", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        return smoke()
    if not args.evaluate_only:
        for d in DOMAINS:
            build(INPUT / d, OUT / d)
    if not args.compile_only:
        write(OUT / "report.json", {d: score(INPUT / d, OUT / d) for d in DOMAINS})
        print(OUT / "report.json")


if __name__ == "__main__":
    main()
