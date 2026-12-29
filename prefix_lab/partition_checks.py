"""Post-hoc stress tests. Source task IDs are read only when scoring."""
import ast
from collections import Counter
import random
import numpy as np

from partition_eval import packing, lexical
from partition_run import DOMAINS, MAIN, read
from partition_serial import compiled, EXTRA, fit, measure, workflows
from partition_tau import INPUT, OUT, catalog, inventory, write


def user_clusters(path):
    tree = ast.parse(path.read_bytes())
    tasks, = [x.value for x in tree.body if isinstance(x, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id.startswith("TASKS") for t in x.targets)]
    return [ast.literal_eval(next(k.value for k in t.keywords if k.arg == "user_id"))
            for t in tasks.elts]


def clustered(users, diff):
    ids, labels = np.unique(users, return_inverse=True)
    n = len(ids)
    idx = np.random.default_rng(42).integers(n, size=(5000, n))
    denominator = np.bincount(labels)[idx].sum(axis=1)
    sums = np.bincount(labels, weights=diff)
    means = sums[idx].sum(axis=1)/denominator
    return [float(diff.mean()), *map(float, np.percentile(means, [2.5, 97.5]))]


def check(d):
    schemas, policy = inventory(INPUT / d)
    cat = catalog(schemas, policy)
    flows = list(workflows(schemas))
    out = OUT / d / "serial"
    plans = read(out / str(MAIN) / "plans.json")
    extra, certs = {}, {}
    for name, k, cut in (("uncapped", len(schemas), False), ("switch_only", 6, True)):
        p, c = fit(cat, flows, MAIN, max_slots=k, cut_only=cut)
        metric = "mean_switches" if cut else "score"
        assert abs(c["objective"] - measure(p, flows)[0][metric]) < 1e-5
        extra[name], certs[name] = p, c
    plans.update(extra)
    plans["lexical"] = compiled(cat, lexical(cat, schemas, MAIN-EXTRA, len(plans["serial"]["slots"])))
    plans["per_tool"] = compiled(cat, cat.compile(list(cat.ids.values()), MAIN-EXTRA))
    plans["balanced_open"] = compiled(cat, packing(cat, MAIN-EXTRA, len(extra["uncapped"]["slots"])))
    write(out / "ablation_plans.json", extra)
    write(out / "lexical.json", plans["lexical"])
    write(out / "ablation_certificates.json", certs)
    users = user_clusters(INPUT / d / "tasks_test.py")
    events = read(OUT / d / "events.json")
    assert len(users) == len(events)
    result = dict(users=len(set(users)), tasks=len(users), methods={}, stress={})
    samples = {}
    for k, plan in plans.items():
        result["methods"][k], samples[k] = measure(plan, events)
    delta = samples["serial"] - samples["balanced_k"]
    result["paired_by_user"] = {metric: clustered(users, delta[:, i])
                                for i, metric in enumerate(["tokens", "switches"])}
    result["paired_by_user"]["score"] = clustered(users, delta[:, 0] + 512*delta[:, 1])
    ids = read(OUT / d / "per_task.json")
    first = np.array(ids["auto"]) - np.array(ids["balanced"])
    result["original_pinned_by_user"] = clustered(users, first[:, 0])
    random_events = [e.copy() for e in events]
    rng = random.Random(42)
    for row in random_events:
        rng.shuffle(row)
    for tag, rows in (("reverse", [e[::-1] for e in events]), ("shuffle", random_events)):
        result["stress"][tag] = {name: measure(plans[name], rows)[0]
                                 for name in ("serial", "balanced_k")}
    rng = random.Random(42)
    k = len(plans["serial"]["slots"])
    records = [measure(compiled(cat, packing(cat, MAIN-EXTRA, k, rng)), events)[0]
               for _ in range(100)]
    result["random_p05_p50_p95"] = {m: list(np.percentile([v[m] for v in records], [5, 50, 95]))
                                      for m in ("mean_tokens", "switches", "score")}
    path = OUT / "serial_probe" / "requests.jsonl"
    if path.is_file():
        import json
        series = Counter()
        for line in path.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            if r["domain"] == d:
                series[r["task"], r["method"]] += r["wall_ms"]
        times = np.array([series[i, "serial"] - series[i, "balanced_k"] for i in range(len(users))])
        result["paired_by_user"]["request_wall_ms"] = clustered(users, times)
    write(out / "checks.json", result)
    print(d, result["paired_by_user"], result["random_p05_p50_p95"])
    for k in ("uncapped", "switch_only", "per_tool", "balanced_open"):
        print(k, result["methods"][k])


if __name__ == "__main__":
    for domain in DOMAINS:
        check(domain)
