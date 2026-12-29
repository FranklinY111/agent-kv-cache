"""Local τ-bench prefix-only diagnostic. No tool execution or task scoring."""
from collections import Counter
import json
from pathlib import Path
import time

from native import server
from partition import dispatch


ROOT = Path(__file__).resolve().parent / "results" / "partition"
DOMAINS = ("retail", "airline")
METHODS = ("mono", "balanced", "prior", "auto")
SUFFIXES = {
    phase: tag + " | Reply only 1.<|im_end|>\n<|im_start|>assistant\n"
    for phase, tag in (("cold", "A"), ("warm", "B"))
}
GRAMMAR = 'root ::= "1"'


def prepare(api, plan):
    """Verify token boundaries on llama.cpp, including the changed first user token."""
    pairs = {}
    for slot in plan["slots"]:
        k, prefix = slot["slot"], slot["prefix"]
        if k in pairs or not 0 <= k < 6:
            raise ValueError(f"Invalid or duplicate slot {k}")
        static = api.tokens(prefix)
        pair = {p: api.tokens(prefix + s) for p, s in SUFFIXES.items()}
        n = slot["tokens"]
        if len(static) != n or any(ids[:n] != static for ids in pair.values()):
            raise ValueError(f"Compiled prefix differs from server tokenizer at slot {k}")
        if pair["cold"][n] == pair["warm"][n]:
            raise ValueError("Probe suffixes must diverge on their first token")
        pairs[k] = n, pair
    return pairs


def measure(api, domain, plans, events, stream):
    selected = [(i, actions) for i, actions in enumerate(events) if actions][:8]
    if not selected:
        raise ValueError(f"No nonempty reference tasks in {domain}")
    pairs = {m: prepare(api, plans[m]) for m in METHODS}
    totals = {m: {p: Counter() for p in SUFFIXES} for m in METHODS}
    for order, (task, actions) in enumerate(selected):
        start = order % len(METHODS)
        for method in METHODS[start:] + METHODS[:start]:
            for k in dispatch(plans[method], actions):
                n, pair = pairs[method][k]
                api.erase(k)
                for phase, ids in pair.items():
                    r = api.run(ids, GRAMMAR, n=3, slot=k, cache=True)
                    if r["text"] != "1" or (phase == "cold" and r["cache_n"]):
                        raise RuntimeError(f"Unexpected probe response: {r}")
                    suffix_n = len(ids) - n
                    observed = r["prompt_n"] - suffix_n if phase == "cold" else r["cache_n"]
                    row = dict(domain=domain, task_index=task, method=method, slot=k,
                               phase=phase, expected_prefix_n=n, suffix_n=suffix_n,
                               observed_prefix_n=observed, delta_n=observed - n, **r)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    totals[method][phase].update(
                        calls=1, expected_prefix_n=n, observed_prefix_n=observed,
                        abs_error_n=abs(observed - n), suffix_n=suffix_n,
                        **{key: r[key] for key in ("input_n", "cache_n", "prompt_n",
                                                  "prompt_ms", "wall_ms", "predicted_n")})
        stream.flush()
    return dict(task_indices=[i for i, _ in selected], totals=totals)


def main():
    out = ROOT / "probe"
    out.mkdir(parents=True, exist_ok=True)
    report = dict(
        scope="Prefix-only diagnostic. Reference tool IDs select slots after compilation. "
              "No tool calls, user simulation, routing evaluation or success measurement.",
        protocol="First 8 nonempty tasks in file order per domain. Methods rotate per task. "
                 "Serial cold/warm pair per distinct slot in first-use order. Reset before "
                 "each pair. Cold observed prefix = prompt_n minus suffix_n. Warm observed "
                 "prefix = cache_n. wall_ms sums request durations only.",
        grammar=GRAMMAR, suffixes=SUFFIXES, physical_slots=6, domains={})
    start = time.perf_counter()
    with server(out, slots=6) as api, (out / "requests.jsonl").open("w", encoding="utf8") as f:
        # Exclude the engine's first completion from all method timings.
        api.run(api.tokens("Reply only 1."), GRAMMAR, n=3, slot=0)
        for domain in DOMAINS:
            plans = json.loads((ROOT / domain / "plans.json").read_bytes())
            events = json.loads((ROOT / domain / "events.json").read_bytes())
            report["domains"][domain] = measure(api, domain, plans, events, f)
    report["elapsed_s_including_startup"] = time.perf_counter() - start
    path = out / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()
