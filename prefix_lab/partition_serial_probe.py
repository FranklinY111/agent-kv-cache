"""Physical replay of catalog switches. Forced output, no simulator calls."""
from collections import Counter
import json

from native import server
from partition_probe import prepare, GRAMMAR, ROOT, DOMAINS
from partition_eval import route

METHODS = ("serial", "balanced_k")


def run(api, domain, stream):
    folder = ROOT / domain
    plans = json.loads((folder / "serial/2560/plans.json").read_bytes())
    events = json.loads((folder / "events.json").read_bytes())
    pairs = {m: prepare(api, plans[m]) for m in METHODS}
    counts = {m: Counter() for m in METHODS}
    for i, names in enumerate(events):
        if not names:
            continue
        for method in METHODS[::1 if i % 2 else -1]:
            plan, last = plans[method], None
            api.erase(0)
            for step, j in enumerate(route(plan, names, causal=True)):
                n, pair = pairs[method][j]
                ids = pair["warm" if step % 2 else "cold"]
                expected = 0 if last is None else n if last == j else plan["trunk"]
                result = api.run(ids, GRAMMAR, n=3, slot=0, cache=True)
                if result["text"] != "1":
                    raise RuntimeError(result)
                diff = result["cache_n"] - expected
                row = dict(domain=domain, method=method, task=i, step=step, logical_slot=j,
                           static=n, expected_cache=expected, cache_error=diff, **result)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[method].update(calls=1, switches=int(last is not None and last != j),
                                      expected_static=n-expected,
                                      observed_static=result["prompt_n"]-(len(ids)-n),
                                      abs_error=abs(diff), **{k:result[k] for k in
                                      ("prompt_n", "cache_n", "prompt_ms", "wall_ms")})
                last = j
        stream.flush()
    return counts


def main():
    out = ROOT / "serial_probe"
    out.mkdir(exist_ok=True, parents=True)
    report = {"scope":"One physical slot. Forced-token action-prefix replay only.",
              "domains":{}}
    with server(out, slots=1) as api, (out / "requests.jsonl").open("w", encoding="utf8") as f:
        api.run(api.tokens("Reply only 1."), GRAMMAR, n=3, slot=0)
        for domain in DOMAINS:
            report["domains"][domain] = run(api, domain, f)
            print(domain, report["domains"][domain], flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
