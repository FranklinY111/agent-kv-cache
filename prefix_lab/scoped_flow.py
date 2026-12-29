"""Offline evidence of argument provenance and possible read independence.

The original tau-bench protocol allows at most one tool per step.  These pairs
are features for a partitioner.  They never authorize a call or a reorder.
No tool source is imported.  Only names, positions and aggregates are saved.
"""
import ast
from collections import Counter
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent / "results"
HISTORY = ROOT / "partition_inputs" / "history"
ENV = ROOT / "partition_inputs" / "tau" / "tau_bench" / "envs"
OUT = ROOT / "scoped" / "flow"
DOMAINS = ("retail", "airline")
# Explicit control metadata taken from the two checked-in wiki.md files.
# The generic code requires a gate before every retail read and excludes the
# two alternative flight-search branches when paired with each other.
GATES = {"retail": {"find_user_id_by_email","find_user_id_by_name_zip"}, "airline": set()}
ALTERNATIVES = {"retail": set(), "airline": {"search_direct_flight","search_onestop_flight"}}
IF = re.compile(r"\b(if|unless|otherwise|depending|until|instead|because|since|after|"
                r"before|then|once|whether|based on|in case|only when|provided that|"
                r"so that|as long as|first|according to|as a result|shows?|found|"
                r"looks like|i see|i can see|there (is|are)|unable|no available|"
                r"no direct|therefore|now that|however|i notice|but|else)\b", re.I)
TOKEN = re.compile(r"[#a-z0-9_]+(?:[-.][a-z0-9_]+)*", re.I)
IDENTIFIER = re.compile(r"(?:^|_)(ids?|numbers?)$")
CODE = re.compile(r"(?:[#a-z0-9_-]{5,})",re.I)


def read_candidate(fn):
    """Conservative AST filter for the bundled JSON-based Python adapters only.

    Permit copies assembled in local fresh dicts/lists. Reject unknown calls,
    writes through aliases of inputs, global side effects and control stubs.
    Assumes JSON values and the ordinary Python builtins of the inspected files.
    This syntax check is not a permission system.
    """
    nodes = list(ast.walk(fn))
    if any(isinstance(n,(ast.AugAssign, ast.Delete, ast.Global, ast.Nonlocal,
                        ast.With, ast.Import, ast.ImportFrom, ast.NamedExpr,
                        ast.Yield, ast.YieldFrom, ast.Await, ast.Raise, ast.Try,
                        ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.AnnAssign))
           for n in nodes):
        return False
    if sum(isinstance(n,ast.FunctionDef) for n in nodes) != 1:
        return False
    writes = Counter(n.id for n in nodes if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store))
    fresh_dicts, fresh_lists = set(), set()
    for n in nodes:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            name = n.targets[0].id
            if writes[name] == 1 and name not in {a.arg for a in fn.args.args}:
                if isinstance(n.value,(ast.Dict, ast.DictComp)):
                    fresh_dicts.add(name)
                if isinstance(n.value,ast.List) and not n.value.elts:
                    fresh_lists.add(name)
    def local_list(node):
        return isinstance(node,ast.Name) and node.id in fresh_lists

    def local_dict(node):
        return ((isinstance(node,ast.Name) and node.id in fresh_dicts)
                or (isinstance(node,ast.Subscript) and local_list(node.value)))

    visible_read = False
    for node in nodes:
        if isinstance(node,ast.Subscript):
            if isinstance(node.ctx,ast.Store) and not local_dict(node.value):
                return False
            if isinstance(node.value,ast.Name) and node.value.id == "data":
                visible_read = True
        if isinstance(node,ast.Attribute) and isinstance(node.ctx,ast.Store):
            return False
        if not isinstance(node,ast.Call):
            continue
        f = node.func
        if isinstance(f,ast.Name) and f.id in {"dict","sorted","zip","int","len","str"}:
            continue
        if not isinstance(f,ast.Attribute):
            return False
        if isinstance(f.value,ast.Name) and f.value.id == "json" and f.attr == "dumps":
            visible_read = True
            continue
        if f.attr in {"items","values","keys","lower","get"}:
            continue
        if f.attr == "append" and local_list(f.value) and len(node.args)==1:
            # Only allow mutation of appended objects that are fresh copies.
            if isinstance(node.args[0],(ast.Dict,ast.DictComp,ast.List)):
                continue
        if f.attr == "update" and local_dict(f.value):
            continue
        return False
    return visible_read


def reads(domain):
    info = {}
    for p in sorted((ENV/domain/"tools").glob("*.py")):
        if p.name.startswith("_"):
            continue
        tree = ast.parse(p.read_bytes())
        invoke, = [n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="invoke"]
        api, = [n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="get_info"]
        schema, = [ast.literal_eval(n.value) for n in ast.walk(api) if isinstance(n,ast.Return)]
        name = schema["function"]["name"]
        if read_candidate(invoke):
            info[name] = set(schema["function"]["parameters"].get("required", []))
    if not (GATES[domain] | ALTERNATIVES[domain]) <= set(info):
        raise ValueError("Control metadata and adapter signatures disagree")
    return info


def scalars(x,key="",include_keys=False):
    if isinstance(x,dict):
        for k,v in x.items():
            if include_keys:
                yield "", k
            yield from scalars(v,k,include_keys)
    elif isinstance(x,list):
        for v in x:
            yield from scalars(v,key,include_keys)
    elif x is not None and not isinstance(x,bool):
        yield key, str(x).strip()


def as_output(x):
    if isinstance(x,str):
        if x.lower().strip().startswith(("error", "invalid", "failed", "failure")):
            return None
        try:
            x = json.loads(x)
        except ValueError:
            x = x.strip()
    if isinstance(x,dict) and ("error" in x or x.get("success") is False):
        return None
    return x if x else None


def identifiers(params):
    for key,value in scalars(params):
        # Exact strings only, including six-letter reservation codes and
        # long numeric product IDs. Do not match names, booleans or prices.
        if IDENTIFIER.search(key) and CODE.fullmatch(value) and (
                any(c.isdigit() for c in value) or (value.isupper() and len(value)>=6)):
            yield value


def evidence_inputs(params, required):
    if set(params) != required or any(isinstance(v,(list,dict,bool)) or v is None
                                     for v in params.values()):
        return None
    values = {v for k,v in scalars(params)}
    if any(len(v)<3 for v in values):
        return None
    return values


def blocks(a,b,alternative):
    # Only adjacent, uninterrupted successful reads with every argument
    # observed before either call. Known authorization and fallback barriers
    # take priority even when the literal inputs appear independent.
    if a["step"]+1 != b["step"] or a["turn"] != b["turn"]:
        return "turn_or_reply"
    if not (a["ok"] and b["ok"]):
        return "failed_or_empty"
    if not (a["read"] and b["read"]):
        return "effect_or_unknown"
    if not (a["authorized"] and b["authorized"]):
        return "authentication"
    if a["name"] != b["name"] and {a["name"],b["name"]} <= alternative:
        return "alternative"
    if a["control"] or b["control"] or b["narrated"]:
        return "control"
    if a["inputs"] is None or b["inputs"] is None:
        return "unknown_signature"
    if not (a["ready"] and b["ready"]):
        return "missing_evidence"
    if a["name"]==b["name"] and a["inputs"]==b["inputs"]:
        return "duplicate"
    if b["inputs"] & a["output"]:
        return "possible_value_flow"
    return None


def extract(traj, domain, ep, read_info, excluded):
    gate = GATES[domain]
    authorized = not gate
    # First observation fixes a literal's source. A user mention, prior
    # argument or a tool echo cannot create a new producer.
    provenance, visible = {}, set()
    calls, dependencies, parallel, repeated = [], [], [], []
    pending = None
    turn, step = -1, -1
    conditional = False
    for m in traj:
        role = m["role"]
        if pending is not None and role != "tool":
            raise ValueError("missing receipt")
        if role == "user":
            turn += 1
            text = m.get("content") or ""
            conditional = bool(IF.search(text))
            for w in TOKEN.findall(text):
                visible.add(w)
                provenance.setdefault(w,None)
        elif role == "assistant":
            step += 1
            tool_calls = m.get("tool_calls") or []
            if not tool_calls:
                # A reply may already have proposed a literal.
                for w in TOKEN.findall(m.get("content") or ""):
                    provenance.setdefault(w,None)
                continue
            call, = tool_calls
            fn = call["function"]
            name, params = fn["name"], fn["arguments"]
            if isinstance(params,str):
                params = json.loads(params)
            if not isinstance(params,dict):
                raise ValueError("invalid arguments")
            j = len(calls)
            sources = {provenance[v] for v in identifiers(params) if provenance.get(v) is not None}
            dependencies.extend([i,j] for i in sorted(sources))
            for _,v in scalars(params):
                provenance.setdefault(v,None)
            inputs = evidence_inputs(params, read_info.get(name,set()))
            narrative = (m.get("content") or "").split("<antml")[0].split("<function_calls")[0]
            pending = dict(name=name,step=step,turn=turn,inputs=inputs,
                           read=name in read_info, authorized=authorized and name not in gate,
                           ready=inputs is not None and inputs <= visible,
                           # Uninterpreted narration before the second request
                           # can summarize or branch on the first response.
                           narrated=bool(narrative.strip()),
                           control=conditional or bool(IF.search(narrative)))
        elif role == "tool":
            if pending is None or pending["name"] != m["name"]:
                raise ValueError("call and receipt disagree")
            obj = as_output(m.get("content"))
            values = {v for _,v in scalars(obj, include_keys=True)}
            pending.update(ok=obj is not None,output=values)
            if pending["name"] in gate:
                authorized = obj is not None
            j = len(calls)
            if j:
                a, b = calls[-1], pending
                reason = blocks(a,b,ALTERNATIVES[domain])
                if reason:
                    excluded[reason] += 1
                elif a["name"] == b["name"]:
                    repeated.append([j-1,j])
                else:
                    parallel.append([j-1,j])
            for v in values:
                provenance.setdefault(v,j)
            visible.update(values)
            calls.append(pending)
            pending = None
        elif role != "system":
            raise ValueError("unknown role")
    if pending:
        raise ValueError("unterminated call")
    return dict(episode=ep,tools=[x["name"] for x in calls],steps=[x["step"] for x in calls],
                dependency=dependencies, parallel=parallel, repeat_parallel=repeated)


def aggregate(rows,field):
    counts = Counter((r["tools"][i], r["tools"][j]) for r in rows for i,j in r[field])
    totals = dict(edges=sum(counts.values()), episodes=sum(bool(r[field]) for r in rows),
                  pairs=[[a,b,n] for (a,b),n in sorted(counts.items(),key=lambda p:(-p[1],p[0]))])
    if field != "dependency":
        totals["disjoint_pairs"] = sum(disjoint_count(r[field]) for r in rows)
    return totals


def disjoint_count(pairs):
    """Maximum matching on adjacent positions, via earliest finishing first."""
    last, number = -1, 0
    for i,j in sorted(pairs):
        if i < 0 or i+1 != j:
            raise ValueError("expected adjacent calls")
        if i>last:
            last = j
            number += 1
    return number


def build(domain):
    read_info = reads(domain)
    rows = []
    excluded = Counter()
    for p in sorted(HISTORY.glob("*-"+domain+".json")):
        for r in json.loads(p.read_bytes()):
            rows.append(extract(r["traj"],domain,len(rows),read_info,excluded))
    totals = {k:aggregate(rows,k) for k in ("dependency","parallel","repeat_parallel")}
    return dict(domain=domain, scope="Offline pair evidence only. Serial tool calls required.",
                read_tools=sorted(read_info), control_tools=sorted(GATES[domain]),
                alternatives=sorted(ALTERNATIVES[domain]), excluded=dict(excluded),
                totals=dict(episodes=len(rows), calls=sum(len(r["tools"]) for r in rows),
                            adjacent_value_edges=sum(i+1==j for r in rows for i,j in r["dependency"]),
                            disjoint_any=sum(disjoint_count(r["parallel"]+r["repeat_parallel"]) for r in rows),
                            **totals),
                episodes=rows)


def load_flow(domain):
    if domain not in DOMAINS:
        raise ValueError("unknown domain")
    p = OUT/(domain+".json")
    return (json.loads(p.read_bytes()) if p.exists() else build(domain))["episodes"]


def verify(report):
    import numpy as np
    root = ROOT/"orchestration"/report["domain"]
    names = json.loads((root/"report.json").read_bytes())["names"]
    with np.load(root/"paths.npz") as a:
        mask = a["y"]>=0
        expected = list(zip(a["episode"][mask],a["step"][mask],a["y"][mask]))
    aligned = [(ep,s,names.index(t)) for ep,r in enumerate(report["episodes"])
               for s,t in zip(r["steps"],r["tools"])]
    assert aligned==expected
    candidate = 0
    all_adjacent = 0
    for ep,r in enumerate(report["episodes"]):
        assert r["episode"] == ep and len(r["steps"])==len(r["tools"])
        all_adjacent += max(len(r["tools"])-1,0)
        for k in ("parallel","repeat_parallel","dependency"):
            assert len(set(map(tuple,r[k])))==len(r[k])
            for i,j in r[k]:
                assert 0<=i<j<len(r["tools"])
                if k!="dependency":
                    assert j==i+1 and r["steps"][i]+1==r["steps"][j]
                    assert [i,j] not in r["dependency"]
                    assert (r["tools"][i]==r["tools"][j])==(k=="repeat_parallel")
                    assert {r["tools"][i],r["tools"][j]} <= set(report["read_tools"])-set(report["control_tools"])
                    candidate += 1
    assert candidate+sum(report["excluded"].values())==all_adjacent


def self_test():
    def invoke(code):
        return read_candidate(ast.parse("def invoke(data):\n    "+code.replace("\n","\n    ")).body[0])
    assert invoke("return json.dumps(data['records'])")
    assert not invoke("alias=data['records']\nalias[0]='changed'\nreturn alias")
    assert not invoke("data['records'].append('changed')\nreturn data['records']")
    assert not invoke("return unknown(data['records'])")
    assert not invoke("return 'Transfer successful'")
    assert disjoint_count([[3,4],[0,1],[1,2],[2,3]])==2

    def user(text):
        return dict(role="user",content=text)
    def call(name,arg,out,narrative=""):
        fn = dict(name=name,arguments=arg)
        return [dict(role="assistant",content=narrative, tool_calls=[dict(function=fn)]),
                dict(role="tool",name=name,content=out)]
    def demo(a,b,known="U12345 X12345",info=None,domain="airline"):
        return extract([user(known),*a,*b],domain,0,
                       info or {"one":{"user_id"},"two":{"item_id"}}, Counter())
    a = call("one",{"user_id":"U12345"}, '{"other":"X12345"}')
    b = call("two",'{"item_id":"X12345"}','{"ok":true}')
    assert demo(a,b,known="U12345")["dependency"]==[[0,1]]
    assert not demo(a,b)["dependency"]  # prior user evidence
    assert not demo(a,b)["parallel"]  # exclude ambiguous echoes
    a = call("one",{"user_id":"U12345"},'{"ok":true}')
    assert demo(a,b)["parallel"]==[[0,1]]
    assert not demo(a,b,known="If U12345 X12345")["parallel"]
    assert not demo(a,b,known="U12345")["parallel"]
    assert not demo(a,b,domain="retail")["parallel"]  # no authentication
    assert not demo(a+[user("again")],b)["parallel"]
    assert not demo(a,b,info={"two":{"item_id"}})["parallel"]
    assert not demo(a,call("two",{"item_id":"X12345"},"Error: no result"))["parallel"]
    assert not demo(a,call("two",{"item_id":"X12345"},"ok","Found one."))["parallel"]
    assert not demo(a,a)["repeat_parallel"]


def main():
    self_test()
    OUT.mkdir(parents=True,exist_ok=True)
    for d in DOMAINS:
        info = build(d)
        verify(info)
        raw = json.dumps(info,ensure_ascii=False,separators=(",",":"))+"\n"
        path = OUT/(d+".json")
        path.write_text(raw,encoding="utf8")
        assert load_flow(d)==info["episodes"]
        summary = {k:v for k,v in info.items() if k!="episodes"}
        print(summary)


if __name__=="__main__":
    main()

