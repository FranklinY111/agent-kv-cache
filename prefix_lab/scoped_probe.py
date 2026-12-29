"""Local Qwen, next function name only. Never invokes or executes generated text."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np

from native import server
from data import MODEL, EXE, dump, sha, write
from orchestrate_layout import INPUT, inventory

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "scoped"/"probe"
SEED = 42
COUNTS = {"retail":64, "airline":50}
METHODS = ("full", "oracle", "random_oracle", "routed", "random_routed")
LABELS = ("correct", "other_shown", "not_shown", "unknown", "malformed")
RULE = ("You select a single function for the next step of a customer support conversation. "
        "A tool call is required now. Use the policy and the available functions. "
        "Output only the exact function name, without arguments, JSON, punctuation or explanation.")


def read(p):
    return json.loads(p.read_bytes())


def cut(text, cap):
    s = " ".join(str(text or "").split())
    if len(s) <= cap:
        return s
    return s[:cap*3//4]+" [...] "+s[-cap//4:]


def history(messages):
    """Past only. Skip the system message and free-form text accompanying old calls."""
    lines = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            continue
        if role == "tool":
            lines.append("Result "+msg["name"]+": "+cut(msg["content"], 640))
        elif msg.get("tool_calls"):
            call, = msg["tool_calls"]
            f = call["function"]
            args = f["arguments"]
            lines.append("Called "+f["name"]+" "+cut(args if isinstance(args,str) else dump(args), 300))
        elif role in ("user", "assistant"):
            lines.append(role.title()+": "+cut(msg["content"], 500))
        else:
            raise ValueError(role)
    if len(lines)>13:
        lines = [lines[0], "[...]", *lines[-12:]]
    text = "\n".join(lines)
    if len(text)>4500:
        text = text[:500]+"\n[...]\n"+text[-4000:]
    return ("Conversation so far:\n"+text+"\n\nWhich available function should be called immediately next? "
            "Output only its exact name.")


def sample(domain, names):
    with np.load(ROOT/"orchestration"/domain/"paths.npz") as f:
        data = {k:f[k] for k in ("episode","step","y","task","teacher","fold")}
    files = sorted((ROOT/"partition_inputs"/"history").glob("*-"+domain+".json"))
    rows = [(t, p.stem.removesuffix("-"+domain), r) for t,p in enumerate(files) for r in read(p)]
    rng = random.Random(SEED)
    available = np.flatnonzero(data["y"]>=0)
    tasks = sorted(set(map(int,data["task"][available])))
    result = []
    for task in sorted(rng.sample(tasks, COUNTS[domain])):
        idx = int(rng.choice(available[data["task"][available] == task]))
        meta = {k:int(a[idx]) for k,a in data.items()}
        teacher, model, row = rows[meta["episode"]]
        assert task == row["task_id"] and teacher == meta["teacher"]
        pos = [i for i,m in enumerate(row["traj"]) if m["role"]=="assistant"][meta["step"]]
        expected = names[meta["y"]]
        call, = row["traj"][pos]["tool_calls"]
        assert call["function"]["name"] == expected
        context = history(row["traj"][:pos])
        result.append((dict(domain=domain, index=idx, **meta, model=model, trial=int(row["trial"]),
                            expected=expected, context_sha256=hashlib.sha256(context.encode()).hexdigest()),
                       context))
    return data, result


def prompt(policy, schemas, shown, style):
    # Same order for shared candidates in all arms. Full policy is kept intact.
    def describe(name):
        f = schemas[name]["function"]
        if style == "schema":
            return dump(f)
        keys = ", ".join(f.get("parameters",{}).get("properties",{}))
        return name+" | "+f.get("description","")+" | Inputs: "+(keys or "none")
    return (RULE+"\n\nPOLICY\n"+policy.strip()+"\n\nAVAILABLE FUNCTIONS\n"+
            "\n".join(describe(t) for t in sorted(shown))+"\n\n"+RULE)


def classify(raw, shown, names, target):
    name = raw.strip()
    if not re.fullmatch("[A-Za-z_][A-Za-z_0-9]*",name):
        return "malformed"
    if name not in names:
        return "unknown"
    if name not in shown:
        return "not_shown"
    return "correct" if name == target else "other_shown"


def run(api, system, user):
    ids = api.tokens(api.template(system,user))
    if len(ids) > 8140:
        raise ValueError("Prompt exceeds context")
    start = time.perf_counter()
    r = api.http("/completion", dict(prompt=ids,id_slot=0,cache_prompt=True,temperature=0.,
                                     seed=SEED,n_predict=20,stream=False))
    wall = (time.perf_counter()-start)*1000
    tm = r["timings"]
    assert tm["prompt_n"]+tm["cache_n"] == len(ids)
    return dict(raw=r["content"], wall_ms=wall, input_tokens=len(ids),
                prompt_sha256=hashlib.sha256(dump(ids).encode()).hexdigest(),
                **{k:tm[k] for k in ("prompt_n","cache_n","predicted_n","prompt_ms","predicted_ms")})


def options(method, domain, names, data, samples):
    if method == "full":
        return [names for _ in samples]
    route = read(ROOT/"scoped"/domain/"routes.json")
    assert route["names"] == names
    for k in ("episode","step","y","fold"):
        np.testing.assert_array_equal(data[k],route[k])
    result = []
    for item,_ in samples:
        idx,fold = item["index"],item["fold"]
        kind = "oracle" if method.endswith("oracle") else "routed"
        group = route[kind][idx]
        assert group >= 0
        shown = sorted(route["folds"][fold]["groups"][group])
        assert len(shown) == len(set(shown)) and set(shown) <= set(names)
        assert route["pred"][idx] >= 0
        anchor = item["expected"] if kind == "oracle" else names[route["pred"][idx]]
        if kind == "oracle":
            assert anchor in shown
        if method == "random_routed" and anchor not in shown:
            raise ValueError("Prediction outside the routed group. Cannot match random control.")
        if method.startswith("random_"):
            rng = random.Random(f"{SEED}/{domain}/{idx}")
            shown = sorted([anchor,*rng.sample([t for t in names if t!=anchor], len(shown)-1)])
        result.append(shown)
    return result


def inputs(check=False):
    if not check:
        OUT.mkdir(parents=True, exist_ok=True)
    result, locked = {}, []
    for d in COUNTS:
        schemas, policy = inventory(INPUT/d)
        data, samples = sample(d, sorted(schemas))
        locked.extend(meta for meta,_ in samples)
        result[d] = schemas, policy, data, samples
    path = OUT/"sample.json"
    if path.exists() or check:
        assert read(path)==locked
    else:
        write(path,locked)
    return result


def jobs_for(inputs,method,style):
    for d,(schemas,policy,data,samples) in inputs.items():
        names = sorted(schemas)
        for (meta,context), shown in zip(samples,options(method,d,names,data,samples)):
            yield meta,context,shown,schemas,prompt(policy,schemas,shown,style)


def output(style,method):
    return OUT/(method if style == "schema" else "text_"+method)


def measure(inputs, methods, styles):
    cases = [(style,method,list(jobs_for(inputs,method,style)))
             for style in styles for method in methods]
    base = output(*cases[0][:2])
    base.mkdir(parents=True,exist_ok=True)
    with server(base,slots=1) as api:
        for style,method,jobs in cases:
            folder = output(style,method)
            folder.mkdir(parents=True,exist_ok=True)
            api.erase()
            with (folder/"outputs.jsonl").open("w",encoding="utf8") as stream:
                counts = Counter()
                for i,(meta,context,shown,schemas,system) in enumerate(jobs):
                    r = run(api,system,context)
                    grade = classify(r["raw"], shown, schemas, meta["expected"])
                    row = dict(**meta,method=method,shown=shown,covered=meta["expected"] in shown,grade=grade,**r)
                    stream.write(dump(row)+"\n")
                    stream.flush()
                    counts[grade]+=1
                    if i%40==0 or i+1==len(jobs):
                        print(style,method,i+1,counts,flush=True)


def extract(raw):
    """Recover a single leading name only. Never inspect the expected label or whitelist."""
    s = raw.strip()
    m = re.match(r'^([A-Za-z_][A-Za-z_0-9]*)\s*(?=$|[({])',s)
    if m:
        return m[1]
    m = re.match(r'^\{\s*"(?:name|function)"\s*:\s*"([A-Za-z_][A-Za-z_0-9]*)"',s)
    return m[1] if m else ""


def aggregate(rows, key):
    counts = Counter(r[key] for r in rows)
    assert set(counts) <= set(LABELS)
    stats = {k:counts[k] for k in LABELS}
    stats["accuracy"] = counts["correct"]/len(rows)
    stats["correct_if_covered"] = counts["correct"]/max(1,sum(r["covered"] for r in rows))
    return stats


def paired(rows, ref, labels, people):
    draw_names, index = np.unique(people,return_inverse=True)
    draw = np.random.default_rng(SEED).integers(len(draw_names),size=(5000,len(draw_names)))
    values = {}
    for key in labels:
        delta = np.array([int(a[key]=="correct")-int(b[key]=="correct") for a,b in zip(rows,ref)])
        sample = np.bincount(index,weights=delta)[draw].sum(1)/np.bincount(index)[draw].sum(1)
        values[key] = dict(difference=float(delta.mean()),ci95=np.percentile(sample,[2.5,97.5]).tolist(),
                           gained=int(sum(delta>0)), lost=int(sum(delta<0)))
    return values


def record_or_check(path,content,check):
    if check:
        if read(path)!=content:
            raise ValueError(f"Saved scores or environment differ from {path}")
    else:
        write(path,content)


def verify(inputs,check=False):
    rows = read(OUT/"sample.json")
    by_user, by_pred = {}, {}
    for domain in COUNTS:
        files = sorted((ROOT/"partition_inputs"/"history").glob("*-"+domain+".json"))
        raw = [row for p in files for row in read(p)]
        routes = ROOT/"scoped"/domain/"routes.json"
        route = read(routes) if routes.exists() else None
        for meta in rows:
            if meta["domain"]==domain:
                record = raw[meta["episode"]]
                by_user[domain,meta["task"]] = domain+"/"+str(record["info"]["task"]["user_id"])
                if route is not None:
                    i = meta["index"]
                    assert int(route["y"][i])==meta["y"] and int(route["pred"][i])>=0
                    by_pred[domain,i] = int(route["pred"][i])==meta["y"]
    report = dict(model=MODEL.name,model_sha256=sha(MODEL),server_sha256=sha(EXE),
                  seed=SEED,sample_counts=COUNTS,styles={})
    for style in ("schema","text"):
        groups = {}
        for method in METHODS:
            path = output(style,method)/"outputs.jsonl"
            if not path.exists():
                continue
            loaded = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
            assert len(loaded)==len(rows)
            for raw,(meta,_,shown,schemas,_) in zip(loaded,jobs_for(inputs,method,style)):
                assert all(raw[k]==v for k,v in meta.items())
                assert raw["shown"]==shown and raw["method"]==method
                assert raw["covered"] == (meta["expected"] in shown)
                raw["strict"] = classify(raw["raw"],shown,schemas,meta["expected"])
                assert raw["grade"]==raw["strict"]
                raw["extracted_name"] = extract(raw["raw"])
                raw["parsed"] = classify(raw["extracted_name"],shown,schemas,meta["expected"])
                if raw["strict"]!="malformed":
                    assert raw["strict"]==raw["parsed"]
            groups[method] = loaded
            record_or_check(path.parent/"scored.json",[dict(domain=r["domain"],index=r["index"],
                  expected=r["expected"],raw=r["raw"],strict=r["strict"],extracted_name=r["extracted_name"],
                  parsed=r["parsed"]) for r in loaded],check)
        if not groups:
            continue
        for key in (*COUNTS,"pooled"):
            records = {k:[r for r in v if r["domain"]==key or key=="pooled"] for k,v in groups.items()}
            people = [by_user[r["domain"],r["task"]] for r in records["full"]]
            out = dict(users=len(set(people)), tasks=len(people), arms={})
            if len(by_pred)==len(rows):
                direct = [dict.fromkeys(("strict","parsed"),
                               "correct" if by_pred[r["domain"],r["index"]] else "other_shown")
                          for r in records["full"]]
                out["direct_top1"] = sum(r["strict"]=="correct" for r in direct)
            report["styles"].setdefault(style,{})[key] = out
            for method,block in records.items():
                out["arms"][method] = result = dict(n=len(block),covered=sum(r["covered"] for r in block),
                        mean_tools=float(np.mean([len(r["shown"]) for r in block])),
                        mean_input_tokens=float(np.mean([r["input_tokens"] for r in block])),
                        strict=aggregate(block,"strict"),parsed=aggregate(block,"parsed"))
                for ref in ("full","random_"+method):
                    if ref in records and ref!=method:
                        result["vs_"+ref]=paired(block,records[ref],("strict","parsed"),people)
                if method=="routed":
                    result["vs_direct"]=paired(block,direct,("strict","parsed"),people)
                print(style,key,method,result["covered"],"strict",result["strict"]["correct"],
                      "parsed",*[result["parsed"][k] for k in LABELS])
    record_or_check(OUT/"report.json",report,check)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="+",choices=[*METHODS,"verify"])
    parser.add_argument("--style", choices=["schema","text","both"],default="schema")
    args = parser.parse_args()
    selected = [m for m in args.methods if m != "verify"]
    data = inputs(check=not selected)
    if selected:
        measure(data,selected,("schema","text") if args.style=="both" else [args.style])
    verify(data,check=not selected)
