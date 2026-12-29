"""Compare real inference under layered agent prompts and fixed slot budgets."""

import json
from statistics import median

from trace_pilot.agent import run_case
from trace_pilot.agent_cache import AGENT_POLICIES, AgentSlotEngine
from trace_pilot.agent_flow import AgentStep
from trace_pilot.context_engine import ContextEngine
from trace_pilot.grading import grade


def inference_summary(queries):
    input_n = sum(q["input_n"] for q in queries)
    cache_n = sum(q["cache_n"] for q in queries)
    prefill_n = sum(q["prompt_n"] + q.get("trim_prefill_n", 0) for q in queries)
    ttft = [q["effective_ttft_ms"] for q in queries if q["effective_ttft_ms"] is not None]
    return {"queries": len(queries), "input_tokens": input_n, "cache_tokens": cache_n,
            "public_cache_tokens": sum(q.get("public_cache_n", min(q["cache_n"], q["public_n"])) for q in queries),
            "prefill_tokens_including_trim": prefill_n, "weighted_cache_hit_rate": cache_n / input_n if input_n else None,
            "prefill_savings_rate": (input_n - prefill_n) / input_n if input_n else None,
            "prefill_including_trim_median_ms": (median(q["prompt_ms"] + q.get("trim_prefill_ms", 0) for q in queries)
                                                 if queries else None),
            "effective_ttft_median_ms": median(ttft) if ttft else None,
            "trim_requests": sum(bool(q.get("trimmed_public_n")) for q in queries),
            "evictions": sum(q.get("evicted_agent") is not None for q in queries)}


def _condition(cases, defaults, args, name):
    layered = name != "legacy_dialog"
    engine = AgentSlotEngine(args.port, args.slots) if layered else ContextEngine(args.port)
    traces, scores = [], []
    with (args.out / f"{name}.jsonl").open("x", encoding="utf8") as out:
        for case, visible in cases:
            trace = run_case(visible, engine, agent_flow=layered, policy=name if layered else "dialog")
            score = grade(case, trace, defaults)
            out.write(json.dumps({"score": score, "trace": trace}, ensure_ascii=False) + "\n")
            out.flush()
            traces.append(trace)
            scores.append(score)

    turns = [turn for score in scores for turn in score["turns"]]
    queries = [q for trace in traces for q in trace["queries"]]
    summary = {"sessions": len(traces), "session_pass": sum(score["task_pass"] for score in scores),
               "turns": len(turns), "turn_pass": sum(turn["task_pass"] for turn in turns),
               "tool_match": sum(turn["tools_match"] for turn in turns),
               "unexpected_successful_writes": sum(turn["unexpected_successful_writes"] for turn in turns),
               "turn_median_ms": median(turn["elapsed_ms"] for trace in traces for turn in trace["turns"]),
               **inference_summary(queries)}
    print(f"{name}: {summary['session_pass']}/{summary['sessions']} sessions, {summary['queries']} requests", flush=True)
    return summary, traces


def _compare_trajectories(reference, cached):
    def prompts(trace):
        return [(q["prompt_hash"], q["grammar"]) for q in trace["queries"]]

    def decisions(trace):
        return [q["text"] for q in trace["queries"]]

    def results(trace):
        keys = ("skills", "outcome", "calls", "guards", "after", "answer")
        return [tuple(turn[key] for key in keys) for turn in trace["turns"]]

    pairs = list(zip(reference, cached, strict=True))
    return {"prompt_match_sessions": sum(prompts(a) == prompts(b) for a, b in pairs),
            "decision_match_sessions": sum(decisions(a) == decisions(b) for a, b in pairs),
            "outcome_match_sessions": sum(results(a) == results(b) for a, b in pairs)}


def _replay_pass(sequence, args, policy, trial):
    engine = AgentSlotEngine(args.port, args.slots)
    queries = []
    for index, (case_id, source) in enumerate(sequence):
        distances = {}
        for distance, (_, upcoming) in enumerate(sequence[index:]):
            distances.setdefault(upcoming["agent"], distance)
        step = AgentStep(source["agent"], source["public_system"], distances)
        q = engine.plan_agent(step, source["messages"], f"replay-{trial}-{index}", policy,
                              grammar=source["grammar"], max_tokens=source["max_tokens"])
        if q["prompt_hash"] != source["prompt_hash"]:
            raise RuntimeError("Replay changed a source prompt")
        q.update(trial=trial, index=index, source_case=case_id, source_decision=source["text"])
        queries.append(q)
    return queries


def _replay(traces, args):
    samples = {}
    for trace in traces:
        for q in trace["queries"]:
            samples.setdefault(q["agent"], (trace["id"], q))
    if args.slots < 2 or len(samples) <= args.slots:
        return {"status": "skipped", "reason": "Replay needs at least two slots and more distinct agents than slots"}

    # Fill the cache, invoke an intervening agent, then revisit the first one.
    # The step graph for this controlled run is given in advance.
    anchor = "navigation" if "navigation" in samples else next(iter(samples))
    others = [agent for agent in samples if agent != anchor][:args.slots]
    flow = [anchor, *others, anchor]
    sequence = [samples[agent] for agent in flow]
    queries = {"lru": [], "kvflow": []}
    rounds = 8
    with (args.out / "replay.jsonl").open("x", encoding="utf8") as out:
        for trial in range(rounds):
            order = ("lru", "kvflow") if trial % 2 == 0 else ("kvflow", "lru")
            for name in order:
                batch = _replay_pass(sequence, args, name, trial)
                queries[name].extend(batch)
                for q in batch:
                    out.write(json.dumps(q, ensure_ascii=False) + "\n")
                out.flush()

    return {"status": "complete", "roles": flow, "rounds": rounds,
            "decision_match_pairs": sum(a["text"] == b["text"] for a, b in zip(*queries.values(), strict=True)),
            "conditions": {name: {"all_requests": inference_summary(rows),
                                  "revisit": inference_summary([q for q in rows if q["index"] == len(flow) - 1])}
                           for name, rows in queries.items()}}


def run_agent_benchmark(cases, defaults, suite_hash, args):
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"suite_sha256": suite_hash, "split": args.split, "case_ids": [case["id"] for case, _ in cases],
               "slots": args.slots, "conditions": {}}
    traces = {}
    for name in ("legacy_dialog", *AGENT_POLICIES):
        summary["conditions"][name], traces[name] = _condition(cases, defaults, args, name)
    summary["paired_vs_agent_none"] = {name: _compare_trajectories(traces["none"], traces[name])
                                       for name in ("lru", "kvflow")}
    summary["replay"] = _replay(traces["none"], args)
    with (args.out / "summary.json").open("x", encoding="utf8") as out:
        json.dump(summary, out, ensure_ascii=False, indent=2)
        out.write("\n")
