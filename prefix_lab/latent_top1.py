"""Post-hoc, paired all-steps top-1 baseline for latent_exec. Reuse identical requests."""
from pathlib import Path
import json
import random
import sys

from latent_exec import (BUDGET, EXE, MODEL, OUT as BASE, SEED, cases, digest, dump,
                         interval, read, request, score, server, sha, write)

OUT = BASE / "top1"


def load():
    report = read(BASE / "report.json")
    assert sha(BASE / "rows.jsonl") == report["rows_sha256"]
    assert sha(Path(__file__).with_name("latent_exec.py")) == report["script_sha256"]
    assert sha(MODEL) == report["model_sha256"] and sha(EXE) == report["server_sha256"]
    return {(r["domain"], r["index"]):r for r in
            map(json.loads, (BASE / "rows.jsonl").read_text(encoding="utf8").splitlines())}


def tasks(rows):
    data = list(cases())
    random.Random(SEED).shuffle(data)
    assert len(data) == len(rows) == 114
    for c in data:
        m = c["common"]
        prev = rows[m["domain"], m["index"]]
        assert m == {k:v for k,v in prev.items() if k != "arms"}
        # Always render the low-entropy single-tool prompt, even for high entropy.
        shown, req = request(dict(c, common=dict(m, focus=True)), "single")
        assert shown == [m["top"]]
        key = digest(dump(req))
        former = prev["arms"]["single"] if m["focus"] else None
        assert not former or former["request_hash"] == key
        yield c, shown, req, key, former


def run(rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with server(OUT, slots=1) as api, (OUT / "rows.jsonl").open("w", encoding="utf8") as log:
        api.run(api.tokens("Give the integer one."), 'root ::= "1"', n=3)
        for case, shown, req, key, former in tasks(rows):
            if former:
                result = former
            else:
                system, tail, grammar = req
                ids = api.tokens(api.template(system, tail))
                api.erase()
                metrics = api.run(ids, grammar, n=BUDGET)
                assert metrics["cache_n"] == 0
                scores = score(case, shown, metrics.pop("text"), metrics["predicted_n"])
                result = dict(request_hash=key, **scores, **metrics)
            m = case["common"]
            log.write(dump(dict(domain=m["domain"], index=m["index"], reused=bool(former),
                                top1=result)) + "\n")
            log.flush()


def summary(rows):
    out = dict(n=len(rows), users=len(set(r["user_hash"] for r in rows)))
    for arm in ("top1", "gated"):
        out[arm] = {k:sum(int(r["arms"][arm][k]) for r in rows) for k in
                    ("target_offered", "name_match", "exact", "valid", "abstain", "budget_hit", "expand")}
    for k in ("name_match", "exact"):
        delta = [int(r["arms"]["gated"][k]) - int(r["arms"]["top1"][k]) for r in rows]
        out["gated_minus_top1_" + k] = dict(wins=delta.count(1), losses=delta.count(-1),
            delta=sum(delta)/len(delta), ci95=interval(rows, "top1", "gated", k))
    return out


def analyze(rows):
    extra = list(map(json.loads, (OUT / "rows.jsonl").read_text(encoding="utf8").splitlines()))
    for (case, shown, req, key, former), r in zip(tasks(rows), extra, strict=True):
        m, rec = case["common"], r["top1"]
        assert (m["domain"], m["index"]) == (r["domain"], r["index"])
        assert bool(former) == r["reused"] and (not former or rec == former)
        assert rec["request_hash"] == key and rec["offered"] == 1 and rec["cache_n"] == 0
        assert rec["target_offered"] == m["top_correct"] and not rec["execution_authorized"]
        assert rec["name_match"] == (rec["proposal"] == m["target"])
        assert not rec["exact"] or rec["name_match"]
        rows[m["domain"], m["index"]]["arms"]["top1"] = rec
    data = list(rows.values())
    groups = {"all":summary(data)}
    for d in ("retail", "airline"):
        groups[d] = summary([r for r in data if r["domain"] == d])
    for flag, label in ((True, "focus"), (False, "open")):
        groups[label] = summary([r for r in data if r["focus"] == flag])
    return dict(new_requests=sum(not r["reused"] for r in extra), groups=groups,
                script_sha256=sha(Path(__file__)), rows_sha256=sha(OUT / "rows.jsonl"),
                paired_report_sha256=sha(BASE / "report.json"),
                note="Post-hoc comparison. Same prompt as single, applied regardless of entropy.")


if __name__ == "__main__":
    original = load()
    verify = "--verify" in sys.argv
    if not verify:
        run(original)
    report = analyze(original)
    if verify:
        assert report == read(OUT / "report.json")
    else:
        write(OUT / "report.json", report)
    print(report["groups"]["all"])
