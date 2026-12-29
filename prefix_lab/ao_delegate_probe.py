"""Single-stage allocation ablation inspired by AOrchestra. No action execution."""
import argparse
import json
from string import ascii_uppercase
import numpy as np
from scoped_probe import (inputs, prompt, server, read, write, dump, MODEL, EXE,
                          ROOT, COUNTS, paired, sha, record_or_check)
from scoped_constrained import grammar

OUT = ROOT/"ao_compare"/"delegate"
OLD = ROOT/"scoped"/"constrained"
UPPER = ("You are a coordinator. The next step requires one tool. Delegate to an executor "
         "by selecting the THREE different tools most likely to be useful for that immediate step. "
         "Rank the best first. Return only three tool letters separated by commas.")
TEXT = UPPER.replace("tool letters","exact function names")


def names_rule(names):
    rules=[]
    for i,a in enumerate(names):
        for j,b in enumerate(names):
            if i==j:
                continue
            rules.append(f"last{i}x{j} ::= "+" | ".join(json.dumps(x) for x in names if x not in (a,b)))
        rules.append(f"mid{i} ::= "+" | ".join(
            f'"{b}," " "? last{i}x{j}' for j,b in enumerate(names) if j!=i))
    rules.insert(0,'root ::= " "? ('+" | ".join(f'"{a}," " "? mid{i}' for i,a in enumerate(names))+")")
    return "\n".join(rules)


def allocator(names, schemas, policy):
    ids = ascii_uppercase[:len(names)]
    assert 3 <= len(ids) == len(names)
    lines = []
    for c,k in zip(ids,names):
        f=schemas[k]["function"]
        args=", ".join(f.get("parameters",{}).get("properties",{}))
        lines.append(f'{c} {k}({args}) | {f.get("description","")}')
    rule='root ::= " "? ('+" | ".join(
        f'"{c}," ('+" | ".join(f'"{d}," ['+"".join(e for e in ids if e not in (c,d))+"]"
                                  for d in ids if d!=c)+")" for c in ids)+")"
    return UPPER+"\n\nPOLICY\n"+policy.strip()+"\n\nPOOL\n"+"\n".join(lines),rule


def examples():
    for d,(schemas,policy,data,samples) in inputs(check=True).items():
        home=ROOT/"scoped"/d
        names=sorted(schemas)
        upper,rule=allocator(names,schemas,policy)
        scores={}
        for f in range(5):
            with np.load(home/f"fold{f}.npz") as fdata:
                scores.update(zip(fdata["test"], fdata["q"]))
        for m,context in samples:
            rank=[names[j] for j in np.argsort(-scores[m["index"]],kind="stable")[:3]]
            hist=context.rsplit("\n\nWhich available function",1)[0]
            assert len(hist)<len(context)
            yield m,context,schemas,policy,rank,upper,hist+"\n\n"+UPPER,rule


def run(jobs,names_only=False):
    old=read(OLD/"report.json")
    assert old["model_sha256"]==sha(MODEL) and old["server_sha256"]==sha(EXE)
    folder=OUT/"names" if names_only else OUT
    folder.mkdir(exist_ok=True,parents=True)
    selections=[]
    with server(folder,slots=1) as api,(folder/"outputs.jsonl").open("w",encoding="utf8") as log:
        for step in (("delegate","qwen") if names_only else ("delegate","qwen","linear")):
            api.erase()
            hit=covered=0
            for i,(m,ctx,schemas,policy,rank,upper,hist,rule) in enumerate(jobs):
                if step=="delegate":
                    if names_only:
                        upper=upper.replace(UPPER,TEXT)
                        hist=hist.removesuffix(UPPER)+TEXT
                        rule=names_rule(sorted(schemas))
                    ids=api.tokens(api.template(upper,hist))
                    resp=api.run(ids,rule,n=(48 if names_only else 10))
                    shown=[c.strip() if names_only else sorted(schemas)[ascii_uppercase.index(c)]
                           for c in resp["text"].strip().split(",")]
                    assert set(shown)<=set(schemas)
                    selections.append(shown)
                    chosen=shown[0]
                else:
                    shown=selections[i] if step=="qwen" else rank
                    system=prompt(policy,schemas,sorted(shown),"schema")
                    ids=api.tokens(api.template(system,ctx))
                    resp=api.run(ids,grammar(sorted(shown)),n=20)
                    chosen=resp["text"].strip()
                assert len(shown)==len(set(shown))==3 and chosen in shown
                covered+=int(m["expected"] in shown)
                hit+=int(m["expected"]==chosen)
                log.write(dump(dict(domain=m["domain"],index=m["index"],context_sha256=m["context_sha256"],
                     step=step,tools=shown,chosen=chosen,**resp))+"\n")
                log.flush()
                if i%30==0 or i+1==len(jobs):
                    print(step,i+1,covered,hit,flush=True)


def verify(jobs,check,names_only=False):
    folder=OUT/"names" if names_only else OUT
    rows=[json.loads(x) for x in (folder/"outputs.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(rows)==(2 if names_only else 3)*len(jobs)
    steps={s:[r for r in rows if r["step"]==s] for s in ("delegate","qwen","linear")}
    if names_only:
        prior=[json.loads(x) for x in (OUT/"outputs.jsonl").read_text(encoding="utf8").splitlines()]
        steps["linear"]=[r for r in prior if r["step"]=="linear"]
        steps["letters"]=[r for r in prior if r["step"]=="qwen"]
    old=[json.loads(x) for x in (OLD/"outputs.jsonl").read_text(encoding="utf8").splitlines()]
    steps["compiled"]=[dict(r,tools=r["shown"],chosen=r["text"].strip()) for r in old if r["method"]=="routed"]
    people={}
    for d in COUNTS:
        with np.load(ROOT/"scoped"/d/"steps.npz") as data:
            people[d]=data["user"]
    report=dict(model=MODEL.name,model_sha256=sha(MODEL),server_sha256=sha(EXE),
                requests=len(rows), scope="One delegated next-tool decision, no execution or feedback.",
                domains={})
    for step,group in steps.items():
        for i,(r,job) in enumerate(zip(group,jobs,strict=True)):
            m,_,schemas,_,rank,*_=job
            assert all(r[k]==m[k] for k in ("domain","index","context_sha256"))
            assert r["input_n"]==r["cache_n"]+r["prompt_n"]
            if step!="compiled":
                assert len(set(r["tools"]))==len(r["tools"])==3
                assert set(r["tools"]) <= set(schemas)
                if step=="delegate":
                    assert r["tools"]==[c.strip() if names_only else sorted(schemas)[ascii_uppercase.index(c)]
                                        for c in r["text"].strip().split(",")]
                    assert r["chosen"]==r["tools"][0]
                elif step=="letters":
                    assert r["text"].strip()==r["chosen"]
                else:
                    assert r["tools"]==(rank if step=="linear" else steps["delegate"][i]["tools"])
                    assert r["text"].strip()==r["chosen"]
            assert r["chosen"] in r["tools"]
            r["accuracy"]="correct" if r["chosen"]==m["expected"] else "miss"
            r["coverage"]="correct" if m["expected"] in r["tools"] else "miss"
            r["first"]="correct" if r["tools"][0]==m["expected"] else "miss"
    for domain in (*COUNTS,"pooled"):
        grouped={k:[r for r in steps[k] if domain in (r["domain"],"pooled")] for k in steps if k!="delegate"}
        users=[r["domain"]+"/"+str(people[r["domain"]][r["index"]]) for r in grouped["qwen"]]
        result={"n":len(users),"users":len(set(users))}
        for k,g in grouped.items():
            result[k]=dict(covered=sum(r["coverage"]=="correct" for r in g),
                correct=sum(r["accuracy"]=="correct" for r in g),
                first=sum(r["first"]=="correct" for r in g) if k!="compiled" else None,
                mean_tools=float(np.mean([len(r["tools"]) for r in g])))
        result["qwen_minus_linear"]=paired(grouped["qwen"],grouped["linear"],("coverage","accuracy"),users)
        if names_only:
            result["names_minus_letters"]=paired(grouped["qwen"],grouped["letters"],("coverage","accuracy"),users)
        print(domain,result,flush=True)
        report["domains"][domain]=result
    assert report["domains"]["pooled"]["compiled"]["correct"]==76
    assert report["domains"]["pooled"]["linear"]["first"]==87
    record_or_check(folder/"report.json",report,check)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--names",action="store_true")
    args=parser.parse_args()
    jobs=list(examples())
    if not args.verify:
        run(jobs,args.names)
    verify(jobs,args.verify,args.names)
