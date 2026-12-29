"""Separate forced-choice control using identical Qwen input IDs from scoped_probe."""
from collections import Counter
import argparse
import json
import numpy as np
from scoped_probe import (ROOT, OUT as PROBE, COUNTS, SEED, inputs, output, jobs_for, record_or_check,
                          read, write, dump, classify, paired, sha, MODEL, EXE, server)

OUT = ROOT/"scoped"/"constrained"
METHODS = ("full","routed","random_routed")


def grammar(shown):
    assert len(set(shown))==len(shown)>0
    return 'root ::= " "? ('+' | '.join(json.dumps(t) for t in shown)+')'


def requests(data,method):
    path = output("schema",method)/"outputs.jsonl"
    previous = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]
    for job,old in zip(jobs_for(data,method,"schema"),previous,strict=True):
        meta,context,shown,schemas,system = job
        assert all(old[k]==v for k,v in meta.items()) and shown==old["shown"]
        yield meta,context,shown,schemas,system,old


def measure(data):
    previous = read(PROBE/"report.json")
    assert sha(MODEL)==previous["model_sha256"] and sha(EXE)==previous["server_sha256"]
    OUT.mkdir(parents=True,exist_ok=True)
    with server(OUT,slots=1) as api, (OUT/"outputs.jsonl").open("w",encoding="utf8") as log:
        for method in METHODS:
            api.erase()
            n = Counter()
            for i,(meta,context,shown,schemas,system,old) in enumerate(requests(data,method)):
                ids = api.tokens(api.template(system,context))
                result = api.run(ids,grammar(shown),n=20)
                if result["sha256"]!=old["prompt_sha256"]:
                    raise ValueError("Prompt token IDs changed")
                raw = result["text"]
                if raw not in shown and not (raw.startswith(" ") and raw[1:] in shown):
                    raise ValueError("Constrained response outside grammar: "+repr(raw))
                grade = classify(raw,shown,schemas,meta["expected"])
                assert grade in ("correct","other_shown")
                row = dict(**meta,method=method,shown=shown,covered=meta["expected"] in shown,
                           grade=grade,original=old["grade"],**result)
                log.write(dump(row)+"\n")
                log.flush()
                n[grade]+=1
                if i%40==0 or i+1==sum(COUNTS.values()):
                    print(method,i+1,n,flush=True)


def verify(data,check=False):
    rows = [json.loads(x) for x in (OUT/"outputs.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(rows)==len(METHODS)*sum(COUNTS.values())
    direct, people, route = {}, {}, {}
    for domain in COUNTS:
        path = ROOT/"scoped"/domain
        route[domain]=read(path/"routes.json")
        with np.load(path/"steps.npz") as archive:
            people[domain] = archive["user"]
        for fold in range(5):
            with np.load(path/f"fold{fold}.npz") as archive:
                for i,t in zip(archive["test"], archive["q"].argmax(axis=1)):
                    assert int(t)==route[domain]["pred"][int(i)]
                    direct[domain,int(i)]=int(t)
    report = dict(seed=SEED,model=MODEL.name,model_sha256=sha(MODEL),server_sha256=sha(EXE),
                  matched_prompts=len(rows),grammar='root ::= " "? (<one exact visible name>)',
                  scope="Conditional tool choice. Invalid names impossible by construction.", domains={})
    for method in METHODS:
        block = [r for r in rows if r["method"]==method]
        for r,(meta,_,shown,schemas,_,old) in zip(block,requests(data,method),strict=True):
            assert all(r[k]==v for k,v in meta.items()) and r["shown"]==shown
            assert r["sha256"]==old["prompt_sha256"] and r["input_n"]==old["input_tokens"]
            assert r["grade"]==classify(r["text"],shown,schemas,r["expected"])
            assert r["grade"] in ("correct","other_shown")
            assert r["covered"]==(r["expected"] in shown)
    for domain in (*COUNTS,"pooled"):
        grouped = {m:[r for r in rows if r["method"]==m and domain in (r["domain"],"pooled")]
                   for m in METHODS}
        users = [str(r["domain"])+"/"+str(people[r["domain"]][r["index"]]) for r in grouped["full"]]
        reference = [dict(grade="correct" if direct[r["domain"],r["index"]]==r["y"] else "other_shown")
                     for r in grouped["full"]]
        value = dict(n=len(users),users=len(set(users)),direct=sum(r["grade"]=="correct" for r in reference),
                     methods={})
        for name,group in grouped.items():
            right = sum(r["grade"]=="correct" for r in group)
            covered = sum(r["covered"] for r in group)
            value["methods"][name] = dict(correct=right,other_shown=len(group)-right,
                  accuracy=right/len(group),covered=covered,accuracy_if_covered=right/covered,
                  vs_direct=paired(group,reference,("grade",),users)["grade"])
        for name in ("full","random_routed"):
            value["routed_minus_"+name] = paired(grouped["routed"],grouped[name],("grade",),users)["grade"]
        report["domains"][domain]=value
        print(domain,"direct",value["direct"],{k:v["correct"] for k,v in value["methods"].items()},
              value["routed_minus_full"],value["routed_minus_random_routed"])
    record_or_check(OUT/"report.json",report,check)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    data=inputs(check=args.verify)
    if not args.verify:
        measure(data)
    verify(data,check=args.verify)
