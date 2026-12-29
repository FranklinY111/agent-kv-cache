"""Single-slot replay of held-out orchestration paths. No tools or simulator."""
from collections import Counter
import json
import time

import numpy as np

from native import server
from orchestrate_data import DOMAINS, HISTORY, OUT, read, write
from partition_probe import GRAMMAR, SUFFIXES, prepare

METHODS = ("fixed_ce", "selected")
TIMINGS = ("input_n", "prompt_n", "cache_n", "predicted_n", "prompt_ms",
           "predicted_ms", "ttft_ms", "wall_ms")


def sample(domain):
    """Recover trial identifiers in Dataset order, then sample by numeric task ID."""
    keys = ("episode", "teacher", "task", "step", "fold") + METHODS
    with np.load(OUT / domain / "paths.npz") as archive:
        paths = {k: archive[k] for k in keys}
    offset = 0
    episodes = []
    for source in sorted(HISTORY.glob("*-" + domain + ".json")):
        teacher = source.stem.removesuffix("-" + domain)
        raw = read(source)
        tasks = sorted({r["task_id"] for r in raw})[:8]
        for task in tasks:
            (episode, row), = [(i, r) for i, r in enumerate(raw, offset)
                               if r["task_id"] == task and r["trial"] == 0]
            idx = np.flatnonzero(paths["episode"] == episode)
            steps = sum(m["role"] == "assistant" for m in row["traj"])
            if (not np.array_equal(paths["step"][idx], np.arange(steps))
                    or not np.all(paths["task"][idx] == task)
                    or not np.all(paths["teacher"][idx] == int(teacher != "gpt-4o"))):
                raise ValueError(f"Path metadata mismatch: {domain}, {teacher}, {task}")
            fold, = np.unique(paths["fold"][idx])
            meta = dict(domain=domain, teacher=teacher, task=task, trial=0,
                        episode=episode, fold=int(fold), steps=steps)
            episodes.append((meta, {m: paths[m][idx].tolist() for m in METHODS}))
        offset += len(raw)
    if len(episodes) != 16 or offset != len(np.unique(paths["episode"])):
        raise ValueError("Unexpected episode count")
    return episodes


def compile_fold(api, domain, fold):
    folder = OUT / domain / f"fold_{fold}"
    model = read(folder / "model.json")
    if model["test_fold"] != fold:
        raise ValueError("Mismatched held-out fold")
    plans = {"fixed_ce": read(folder / "plans.json")["fixed"], "selected": model["layout"]}
    compiled = {m: (p["trunk"], prepare(api, p)) for m, p in plans.items()}
    lengths = {len(ids) - n for _, slots in compiled.values()
               for n, pair in slots.values() for ids in pair.values()}
    if len(lengths) != 1:
        raise ValueError("Probe suffix lengths differ")
    return compiled


def replay(api, stream, meta, method, route, trunk, slots):
    api.erase(0)
    counts = Counter(episodes=1, steps=len(route), skipped_replies=route.count(-1))
    last, previous = None, []
    for step, slot in enumerate(route):
        if slot == -1:
            continue
        n, pair = slots[slot]
        phase = "warm" if counts["calls"] % 2 else "cold"
        ids = pair[phase]
        expected = 0 if last is None else n if slot == last else trunk
        lcp = next((i for i, (a, b) in enumerate(zip(previous, ids)) if a != b),
                   min(len(previous), len(ids)))
        if expected != lcp:
            raise ValueError(f"Layout differs from tokenized LCP: {expected} vs {lcp}")
        result = api.run(ids, GRAMMAR, n=3, slot=0, cache=True)
        if result["text"] != "1":
            raise RuntimeError(result)
        diff = result["cache_n"] - lcp
        suffix = len(ids) - n
        row = dict(**meta, method=method, step=step, logical_slot=slot, phase=phase,
                   static=n, suffix_n=suffix, expected_cache=lcp, cache_error=diff, **result)
        stream.write(json.dumps(row) + "\n")
        counts.update(calls=1, switches=int(last is not None and slot != last),
                      expected_static=n-lcp, observed_static=result["prompt_n"]-suffix,
                      suffix_n=suffix, abs_error=abs(diff), mismatches=int(diff != 0),
                      **{k: result[k] for k in TIMINGS})
        last, previous = slot, ids
    return counts


def main():
    out = OUT / "probe"
    out.mkdir(parents=True, exist_ok=True)
    report = dict(scope="Replay of OOF dispatches only. No tool execution or task scoring.",
                  protocol="First 8 sorted task IDs per teacher and domain, trial 0. "
                           "Alternate method order each episode. Erase before each path. "
                           "Skip replies. Timings sum completion requests only, excluding warmup.",
                  physical_slots=1, grammar=GRAMMAR, suffixes=SUFFIXES, domains={}, episodes=[])
    start = time.perf_counter()
    with server(out, slots=1) as api, (out / "requests.jsonl").open("w", encoding="utf8") as stream:
        api.run(api.tokens("Reply only 1."), GRAMMAR, n=3, slot=0)
        for domain in DOMAINS:
            episodes = sample(domain)
            folds = {f: compile_fold(api, domain, f) for f in sorted({x["fold"] for x, _ in episodes})}
            totals = {m: Counter() for m in METHODS}
            for i, (meta, paths) in enumerate(episodes):
                order = METHODS[::-1] if i % 2 else METHODS
                report["episodes"].append(dict(**meta, order=order))
                for m in order:
                    totals[m].update(replay(api, stream, meta, m, paths[m], *folds[meta["fold"]][m]))
                stream.flush()
            report["domains"][domain] = totals
            print(domain, totals, flush=True)
    report["elapsed_s_including_startup"] = time.perf_counter() - start
    write(out / "report.json", report)


if __name__ == "__main__":
    main()
