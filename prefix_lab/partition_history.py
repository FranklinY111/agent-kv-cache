"""Read-only replay of upstream agent actions using layouts already on disk."""
from collections import Counter
from pathlib import Path
import numpy as np

from partition_checks import clustered
from partition_eval import packing
from partition_run import read, MAIN, DOMAINS
from partition_serial import measure, compiled, EXTRA
from partition_tau import OUT, INPUT, inventory, catalog, write


def extract(records, allowed):
    tasks, rows, unknown, seen = [], [], Counter(), set()
    for r in records:
        identity = (r["task_id"], r["trial"])
        if identity in seen:
            raise ValueError(f"Duplicate trial {identity}")
        seen.add(identity)
        seq = [m["name"] for m in r["traj"] if m["role"] == "tool"]
        submitted = [call["function"]["name"] for m in r["traj"] if m["role"] == "assistant"
                     for call in (m.get("tool_calls") or [])]
        if seq != submitted:
            raise ValueError(f"Calls and observations disagree for {identity}")
        if set(seq) - allowed:
            unknown.update(set(seq) - allowed)
            continue
        tasks.append(r["task_id"])
        rows.append(seq)
    return tasks, rows, dict(unknown)


def replay(d, path):
    folder = OUT / d / "serial"
    plans = read(folder / str(MAIN) / "plans.json")
    plans.update(read(folder / "ablation_plans.json"))
    plans["lexical"] = read(folder / "lexical.json")
    cat = catalog(*inventory(INPUT / d))
    plans["per_tool"] = compiled(cat, cat.compile(list(cat.ids.values()), MAIN-EXTRA))
    plans["balanced_open"] = compiled(cat, packing(cat, MAIN-EXTRA, len(plans["uncapped"]["slots"])))
    data = read(path)
    ids, rows, unknown = extract(data, set(cat.names))
    counts = Counter(ids)
    result = dict(log=path.name, trajectories=len(rows), excluded=len(data)-len(rows),
                  unknown=unknown, tasks=len(counts), trials_per_task=sorted(set(counts.values())),
                  empty=rows.count([]), calls=sum(map(len, rows)), methods={}, contrasts={})
    metrics = {}
    for name, plan in plans.items():
        result["methods"][name], metrics[name] = measure(plan, rows)
    for a, b in [("serial", "balanced_k"), ("serial", "lexical"),
                 ("uncapped", "balanced_open"), ("uncapped", "per_tool")]:
        diff = metrics[a] - metrics[b]
        stats = {k: clustered(ids, diff[:, j]) for j, k in enumerate(["tokens", "switches"])}
        stats["percent_saved"] = list(100*(1-metrics[a][:, :2].sum(axis=0)/metrics[b][:, :2].sum(axis=0)))
        result["contrasts"][a + "_minus_" + b] = stats
    print(path.name, len(rows), result["calls"], result["contrasts"]["serial_minus_balanced_k"])
    return result


def main():
    folder = OUT.parent / "partition_inputs" / "history"
    sources = read(folder / "PROVENANCE.json")
    report = {}
    for entry in sources["files"]:
        file = folder / Path(entry["path"]).name
        domain, = [d for d in DOMAINS if file.stem.endswith("-"+d)]
        if file.stat().st_size != entry["size"]:
            raise ValueError(f"Size mismatch: {file.name}")
        report[file.stem] = replay(domain, file)
    write(OUT / "historical.json", report)


if __name__ == "__main__":
    main()
