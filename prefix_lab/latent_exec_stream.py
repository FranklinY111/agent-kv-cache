"""Teacher-forced, paired next-call proposals using incrementally computed routing states.

Old completions are reused only for a matching sample, exact serialized request
(system, user, GBNF), model, server, seed and generation budget. No tool execution.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np

from latent_exec import (ARMS, BUDGET, EXE, MODEL, OUT as BASE, REVIEW, SEED, cases, digest,
                         dump, interval, read, request, score, server, sha, write)

OUT = BASE / "stream"
VARIANTS = ("stream", "stream_fusion")
DOMAINS = ("retail", "airline")
METHODS = ("full", *VARIANTS)


def index(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    by_step = {(r["domain"], r["index"]):r for r in records}
    assert len(by_step) == len(records) == 114
    return by_step


def previous():
    old, single = read(BASE / "report.json"), read(BASE / "top1" / "report.json")
    for folder, report, script in ((BASE, old, "latent_exec.py"),
                                   (BASE / "top1", single, "latent_top1.py")):
        assert report["rows_sha256"] == sha(folder / "rows.jsonl")
        assert report["script_sha256"] == sha(Path(__file__).with_name(script))
    assert single["paired_report_sha256"] == sha(BASE / "report.json")
    assert old["seed"] == SEED == 42 and old["budget"] == BUDGET and old["temperature"] == 0
    assert old["model_sha256"] == sha(MODEL) and old["server_sha256"] == sha(EXE)
    return index(BASE / "rows.jsonl"), index(BASE / "top1" / "rows.jsonl")


def archived(case, old, single):
    """Reconstruct even the alternate arms before using their stored scores."""
    assert case["common"] == {k:v for k,v in old.items() if k != "arms"}
    records = {}
    for arm in (*ARMS, "top1"):
        if arm == "top1":
            focus = dict(case, common=dict(case["common"], focus=True))
            shown, prompt = request(focus, "single")
            rec = single["top1"]
        else:
            shown, prompt = request(case, arm)
            rec = old["arms"][arm]
        key = digest(dump(prompt))
        assert key == rec["request_hash"] and rec["offered"] == len(shown)
        assert not rec["execution_authorized"] and rec["cache_n"] == 0
        assert rec["prompt_n"] == rec["input_n"]
        if key in records:
            known = records[key][1]
            assert all(known[k] == rec[k] for k in ("output_hash", "sha256", "exact", "name_match"))
        else:
            records[key] = ("archive/" + arm, {k:v for k,v in rec.items() if k != "shared_with"})
    return records


def routes(domain, variant):
    with np.load(BASE.parent / variant / (domain + ".npz")) as z:
        data = {k:z[k] for k in ("valid", "focus", "pred", "mask", "order")}
    with np.load(BASE.parent.parent / "scoped" / domain / "steps.npz") as steps:
        assert np.array_equal(data["valid"], steps["y"] >= 0)
        names = steps["names"].tolist()
        assert data["focus"].shape == data["pred"].shape == steps["y"].shape
        assert data["mask"].dtype == data["focus"].dtype == bool
        assert data["mask"].shape == data["order"].shape == (len(steps["y"]), len(names))
    return names, data


def project(case, route):
    names, data = route
    assert sorted(case["schemas"]) == names
    i = case["common"]["index"]
    order = data["order"][i]
    idx = order[order >= 0].tolist()
    pred = int(data["pred"][i])
    assert data["valid"][i] and pred in idx and sorted(idx) == np.flatnonzero(data["mask"][i]).tolist()
    best, chosen, focus = names[pred], [names[j] for j in idx], bool(data["focus"][i])
    meta = dict(case["common"], focus=focus, top=best, set_size=len(chosen),
                covered=case["common"]["target"] in chosen, top_correct=best == case["common"]["target"])
    return dict(case, common=meta, best=best, chosen=chosen)


def prepare(domains):
    past, top1 = previous()
    loaded = {(d,v): routes(d,v) for d in domains for v in VARIANTS}
    tasks = []
    for c in cases():
        m = c["common"]
        if m["domain"] not in domains:
            continue
        key = m["domain"], m["index"]
        cache = archived(c, past[key], top1[key])
        options = {}
        for arm in METHODS:
            p = c if arm == "full" else project(c, loaded[m["domain"], arm])
            shown, prompt = request(p, "full" if arm == "full" else "gated")
            fingerprint = digest(dump(prompt))
            options[arm] = (p, shown, prompt, fingerprint)
            if arm == "full":
                assert cache[fingerprint][0] == "archive/full"
        shared = {k:v for k,v in m.items() if k not in ("focus", "top", "top_correct", "set_size", "covered")}
        tasks.append((shared, options, cache))
    random.Random(SEED).shuffle(tasks)
    assert len(tasks) == (114 if domains == DOMAINS else 50)
    return tasks


def counts(tasks):
    used, fresh = Counter(), set()
    for _, arms, cache in tasks:
        for _, _, _, fingerprint in arms.values():
            if fingerprint in cache:
                used[cache[fingerprint][0]] += 1
            else:
                fresh.add(fingerprint)
    return dict(steps=len(tasks), archived=dict(sorted(used.items())), unique_new=len(fresh),
                new_shared=len(tasks)*len(METHODS) - sum(used.values()) - len(fresh))


def annotate(arm, p, shown, scores, source):
    r = dict(scores, source=source)
    assert r["offered"] == len(shown)
    if arm == "full":
        r.pop("changed_top")
    else:
        r.update(top=p["best"], focus=p["common"]["focus"], top_correct=p["common"]["top_correct"],
                 changed_top=r["proposal"] in shown and r["proposal"] != p["best"])
    return r


def run(tasks):
    OUT.mkdir(exist_ok=True, parents=True)
    rng = random.Random(SEED)
    generated = {}
    with server(OUT, slots=1) as api, (OUT / "rows.jsonl").open("w", encoding="utf8") as log:
        api.run(api.tokens("Give the integer one."), 'root ::= "1"', n=3)
        for shared, options, cache in tasks:
            outputs = {}
            arms = list(METHODS)
            rng.shuffle(arms)
            for arm in arms:
                p, shown, prompt, key = options[arm]
                if key in cache:
                    source, rec = cache[key]
                else:
                    if key not in generated:
                        system, tail, grammar = prompt
                        ids = api.tokens(api.template(system, tail))
                        api.erase()
                        response = api.run(ids, grammar, n=BUDGET)
                        assert response["cache_n"] == 0
                        generated[key] = response.pop("text"), response
                        source = "generated"
                    else:
                        source = "shared"
                    text, metrics = generated[key]
                    rec = dict(request_hash=key, **metrics, **score(p, shown, text, metrics["predicted_n"]))
                outputs[arm] = annotate(arm, p, shown, rec, source)
            log.write(dump(dict(**shared, arms=outputs)) + "\n")
            log.flush()
    assert len(generated) == counts(tasks)["unique_new"]


def compare(rows, method, reference, measure):
    diff = [int(r["arms"][method][measure]) - int(r["arms"][reference][measure]) for r in rows]
    return dict(wins=diff.count(1), losses=diff.count(-1), delta=sum(diff)/len(diff),
                ci95=interval(rows, reference, method, measure))


def summarize(rows):
    group = dict(n=len(rows), users=len({r["user_hash"] for r in rows}))
    if not rows:
        return group
    for arm in METHODS:
        items = [r["arms"][arm] for r in rows]
        metrics = ("name_match", "exact", "target_offered", "valid", "abstain", "expand",
                   "parse_failure", "budget_hit", "auth_gap", "nonread_proposal")
        if arm != "full":
            metrics += ("focus", "top_correct", "changed_top")
        group[arm] = {k:sum(int(x[k]) for x in items) for k in metrics}
        group[arm]["mean_offered"] = sum(x["offered"] for x in items) / len(items)
        group[arm]["mean_input_n"] = sum(x["input_n"] for x in items) / len(items)
        group[arm]["missing_id_steps"] = sum(bool(x["missing_ids"]) for x in items)
        if arm != "full":
            for k in ("name_match", "exact"):
                group[arm][k + "_vs_full"] = compare(rows, arm, "full", k)
                if arm == "stream_fusion":
                    group[arm][k + "_vs_stream"] = compare(rows, arm, "stream", k)
    return group


def analyze(tasks):
    records = index(OUT / "rows.jsonl")
    fresh = {}
    for shared, options, cache in tasks:
        row = records[shared["domain"], shared["index"]]
        assert {k:v for k,v in row.items() if k != "arms"} == shared
        for arm, (p, shown, prompt, key) in options.items():
            r = row["arms"][arm]
            assert r["request_hash"] == key and r["offered"] == len(shown)
            if key in cache:
                origin, rec = cache[key]
                assert r == annotate(arm, p, shown, rec, origin)
            else:
                assert r["source"] in ("generated", "shared")
                existing = fresh.setdefault(key, [r["output_hash"], r["sha256"], 0])
                assert existing[:2] == [r["output_hash"], r["sha256"]]
                existing[2] += int(r["source"] == "generated")
            if arm != "full":
                assert r["focus"] == p["common"]["focus"] and r["top"] == p["best"]
                assert r["top_correct"] == (p["best"] == shared["target"])
            assert r["name_match"] == (r["proposal"] == shared["target"])
            assert r["abstain"] == (r["proposal"] == REVIEW)
            assert r["target_offered"] == (shared["target"] in shown)
            assert r["proposal"] in [None, REVIEW, *shown]
            assert not r["exact"] or r["name_match"]
            assert not r["execution_authorized"] and r["cache_n"] == 0
            assert r["prompt_n"] == r["input_n"]
    assert all(x[2] == 1 for x in fresh.values())
    rows = list(records.values())
    groups = {"all":summarize(rows)}
    for d in DOMAINS:
        groups[d] = summarize([r for r in rows if r["domain"] == d])
    for arm in VARIANTS:
        for flag, label in ((True, "focus"), (False, "open")):
            groups[arm + "_" + label] = summarize([r for r in rows if r["arms"][arm]["focus"] == flag])
    return dict(**counts(tasks), groups=groups, script_sha256=sha(Path(__file__)),
                archives={v + "/" + d:sha(BASE.parent/v/(d + ".npz")) for v in VARIANTS for d in DOMAINS},
                rows_sha256=sha(OUT / "rows.jsonl"), baseline_sha256=sha(BASE / "report.json"),
                note="Incremental router states. Conditional on historical call steps. Full policy. No tool execution.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--prepare-airline", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    jobs = prepare(("airline",) if args.prepare_airline else DOMAINS)
    print(counts(jobs), flush=True)
    if not args.prepare and not args.prepare_airline:
        if not args.verify:
            run(jobs)
        report = analyze(jobs)
        if args.verify:
            assert report == read(OUT / "report.json")
        else:
            write(OUT / "report.json", report)
        print(report["groups"]["all"])
