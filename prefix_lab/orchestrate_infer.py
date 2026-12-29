"""CPU inference, optional review flag and independent replay of the saved policies."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from orchestrate_data import OUT, DOMAINS, HISTORY, State, read, write, prefix, matrix
from orchestrate_model import probabilities, layout, group_probs, choose, advance


class Router:
    def __init__(self, domain, fold):
        home = OUT / domain / f"fold_{fold}"
        r = read(home / "model.json")
        self.plan, self.beta, self.names = r["layout"], r["beta"], r["names"]
        self.mapping, self.sizes = layout(self.plan, self.names)
        with np.load(home / "weights.npz", allow_pickle=False) as w:
            self.mode = (w["gate_w"], w["gate_b"])
            self.tools = (w["tool_w"], w["tool_b"])
        self.threshold = read(home / "threshold.json")["threshold"] if (home / "threshold.json").exists() else None
        self.rank_threshold = (read(home / "rank_threshold.json")["threshold"]
                               if (home / "rank_threshold.json").exists() else None)

    def decide(self, state, resident=-1, trigger=False):
        if not -1 <= resident < len(self.sizes):
            raise ValueError("Invalid current logical group")
        x = matrix([state.features()])
        call = float(probabilities(x, self.mode)[0, 1])
        tool = probabilities(x, self.tools)
        grouped = group_probs(tool, self.mapping, len(self.sizes))[0]
        slot = choose(grouped, 1. if trigger else call, resident, self.sizes, self.beta)
        prob = float(grouped[slot] if trigger else 1-call if slot < 0 else call*grouped[slot])
        cutoff = self.rank_threshold if trigger else self.threshold
        after, tokens, _ = advance(resident, slot, self.sizes, self.plan["trunk"])
        options = self.plan["slots"][slot]["tools"] if slot >= 0 else []
        return dict(mode="reply" if slot < 0 else "route", slot=slot, tools=options,
                    predicted_call=call, confidence=prob,
                    review=None if cutoff is None else prob < cutoff,
                    proposed_resident=after, static_prefill=tokens,
                    conditional_tool_top3=[self.names[j] for j in np.argsort(-tool[0], kind="stable")[:3]])


def threshold(conf, ok):
    for i in range(50, 100):
        t = i/100
        mask = conf >= t
        if mask.sum() >= 50 and ok[mask].mean() >= .9:
            return t
    return 1.01


def diagnostic(domain):
    home = OUT / domain
    report = read(home / "report.json")
    split = {task:f for f, tasks in enumerate(report["tasks_by_fold"]) for task in tasks}
    records = [r for p in sorted(HISTORY.glob("*-"+domain+".json")) for r in read(p)]
    routers = [Router(domain, f) for f in range(5)]
    with np.load(home / "paths.npz", allow_pickle=False) as arrays:
        routes = arrays["selected"]
        epids = arrays["episode"]
        ys = arrays["y"]
        fold = arrays["fold"]
    counters = Counter()
    trace = np.empty((len(routes), 4))
    elapsed = []
    held_idx = 0
    cal = [[] for _ in range(5)]
    for ep, record in enumerate(records):
        held = split[record["task_id"]]
        val = (held-1)%5
        s = State()
        resident = {held:-1, val:-1}
        for m in record["traj"]:
            if m["role"] == "assistant":
                for i in (held, val):
                    router = routers[i]
                    start = time.perf_counter_ns()
                    out = router.decide(s, resident[i])
                    duration = (time.perf_counter_ns()-start)/1e6
                    resident[i] = out["proposed_resident"]
                    calls = m.get("tool_calls") or []
                    label = router.names.index(calls[0]["function"]["name"]) if calls else -1
                    correct = out["slot"] == (router.mapping[label] if label >= 0 else -1)
                    if i == held:
                        assert epids[held_idx] == ep and fold[held_idx] == held and ys[held_idx] == label
                        if routes[held_idx] != out["slot"]:
                            raise ValueError(f"Saved policy mismatch at {held_idx}")
                        elapsed.append(duration)
                        trace[held_idx] = (out["confidence"], correct, label >= 0, out["slot"] >= 0)
                        counters["tokens"] += out["static_prefill"]
                        held_idx += 1
                    else:
                        cal[i].append((out["confidence"], correct))
            s.advance(m)
    assert held_idx == len(routes) and counters["tokens"] == report["methods"]["selected"]["route_tokens"]
    thresholds = []
    for i, items in enumerate(cal):
        conf, ok = np.asarray(items).T
        t = threshold(conf, ok)
        mask = conf >= t
        stats = dict(threshold=t, calibration_n=len(ok), accepted=int(mask.sum()),
                     accuracy=float(ok[mask].mean()) if mask.any() else None)
        thresholds.append(t)
        write(home / f"fold_{i}" / "threshold.json", stats)
    keep = trace[:, 0] >= np.array(thresholds)[fold]
    result = dict(thresholds=thresholds, decisions=len(routes), exact_path=True, tokens=counters["tokens"],
                  cpu_ms_p50_p95_p99=np.percentile(elapsed, [50,95,99]).tolist())
    for part, mask in (("all", np.ones(len(keep),dtype=bool)), ("actual_calls",trace[:,2]>0),
                       ("predicted_routes", trace[:,3]>0), ("predicted_replies",trace[:,3]==0)):
        chosen = keep & mask
        result[part] = dict(total=int(mask.sum()), accepted=int(chosen.sum()),
                            coverage=float(chosen.sum()/max(1, mask.sum())),
                            accuracy=float(trace[chosen,1].mean()) if chosen.any() else None)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--domain", choices=DOMAINS, default="retail")
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--resident", type=int, default=-1)
    parser.add_argument("--trigger", action="store_true", help="An upstream planner explicitly requests a tool")
    parser.add_argument("--history", type=Path, help="JSON array of visible messages, before the decision")
    args = parser.parse_args()
    if args.verify:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            results = {d:diagnostic(d) for d in DOMAINS}
        write(OUT / "diagnostic.json", results)
        print(json.dumps(results, indent=2))
    else:
        if not args.history:
            parser.error("Supply --history or --verify")
        r = Router(args.domain, args.fold)
        print(json.dumps(r.decide(prefix(read(args.history)), args.resident, args.trigger), indent=2))


if __name__ == "__main__":
    main()
