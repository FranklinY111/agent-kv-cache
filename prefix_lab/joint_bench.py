"""Compare matched four-domain requests with real TTFT, wall, cache and answer checks."""
import argparse
from collections import Counter
import json
import random
from time import perf_counter
from joint_tree import Tree,HOME,DOMAINS,NAV,TAIL,ASK,END,ROOT,tokens,LCP,digest
from joint_runtime import start,CONFIGS
from joint_workload import Router
from orchestrate_data import write,read
from data import dump,sha
from pathlib import Path
from latent_exec import GBNF,canonical,strict_object


ARMS=("full","tools","domain","plain","joint","clause")
LIMIT=96
# Exact same grammar for every condition, no answer list or candidate IDs.
GRAMMAR=r'''root ::= "{\"domain\":\"" domain "\",\"name\":\"" fn "\",\"arguments\":" object "}"
domain ::= "retail" | "airline" | "telecom" | "car"
fn ::= [a-zA-Z_] [a-zA-Z0-9_]{0,62}
''' + GBNF[GBNF.index("object ::="):]
SMALL=(*DOMAINS[:3],*NAV,"ambient-light-color")


def scope_for(tree,scale):
    if scale=="all":
        return tuple(tree.docs)
    if scale=="small":
        return SMALL
    if scale not in ("mid","large"):
        raise ValueError(scale)
    target={"mid":61000,"large":96000}[scale]
    chosen=list(SMALL)
    for doc in sorted(set(tree.docs)-set(chosen)):
        proposed=chosen+[doc]
        if len(tree.compile_ids(tree.path(proposed,[],"full")))<=target:
            chosen=proposed
    return tuple(chosen)


def requests():
    data=read(HOME/"workload"/"cases.json")
    # Same shortlist for every catalog size. No selection on predicted routes or scores.
    groups={d:[r for r in data if r["domain"]==d and set(r["docs"])<=set(SMALL)] for d in DOMAINS}
    return [groups[d][i] for i in range(4) for d in DOMAINS]


def parse(text):
    try:
        a=json.loads(text,object_pairs_hook=strict_object)
        return a["domain"],a["name"],a["arguments"]
    except (ValueError,TypeError,KeyError):
        return None,None,None


def suite(tree,scope,rows,router):
    # Offline materialization. The measured path still computes the routing and selects IDs.
    # No lookahead through the held-out requests to build a cache of multi-document subsets.
    base=tree.path(scope,[],"full")
    for arm in ARMS:
        for doc in scope:
            ids=tree.compile_ids(tree.path(scope,[doc],arm))
            assert ids
    for key in tree.paths:
        if key.split("#")[0] in scope:
            tree.compile_ids(tree.paths[key])
    ids=tree.compile_ids(base)
    summary=dict(scope=scope,full=len(ids),requests=[r["id"] for r in rows],
                 max_tail=max(len(tokens(TAIL+r["text"]+ASK)) for r in rows),
                 source_tokens=sum(len(tokens(tree.docs[x][1])) for x in scope),
                 n_tools=len(tree.catalog(scope,len(scope)==len(tree.docs))))
    return summary


def prepared(tree,scope,arm,row,router):
    before=perf_counter()
    predicted=router.route(row["text"]) if arm!="full" else list(scope)
    routed=perf_counter()
    fallback=not predicted or not set(predicted)<=set(scope)
    docs=list(scope) if fallback else predicted
    path=tree.path(scope,docs,arm,row["text"])
    static=tree.compile_ids(path)
    tail=tokens(TAIL+row["text"]+ASK)
    ids=static+tail
    t=perf_counter()
    return dict(path=path,predicted=predicted,fallback=fallback,static=len(static),tail=len(tail),
                routing_ms=1000*(routed-before),prepare_ms=1000*(t-before)),ids


def one(api,tree,router,scope,arm,row,prev,slot,repeat):
    before=perf_counter()
    p,ids=prepared(tree,scope,arm,row,router)
    prep=1000*(perf_counter()-before)
    text,tm=api.generate(ids,GRAMMAR,LIMIT)
    elapsed=1000*(perf_counter()-before)
    d,n,args=parse(text)
    path=p.pop("path")
    names={k[2:] for k in path if k.startswith("t:")}
    spans={k for k in path if k.startswith("p:")}
    target=row["domain"]+"."+row["tool"]
    expected=set(k for doc in row["docs"] for part in tree.units[doc] for k in part)
    match=(d,n)==(row["domain"],row["tool"])
    exact=match and canonical(args)==canonical(row["args"])
    offered=(str(d)+"."+str(n)) in names
    common=LCP(prev,ids)
    # A previous answer may start identically to an extension of its own prompt.
    if not prev and tm["cache_n"]:
        raise ValueError("Cold slot contained cached tokens")
    if tm["cache_n"]>common and common<len(prev):
        raise ValueError("Impossible prefix reuse")
    entry=dict(case=row["id"],domain=row["domain"],arm=arm,slot=slot,repeat=repeat,
        output_hash=digest(text),proposal=(d,n),parse_ok=n is not None,exhausted=tm["predicted_n"]>=LIMIT,
        name_match=match,exact=exact,review=n=="REVIEW",offered=offered,visible=target in names,
        all_source=expected<=spans,ref_span_recall=len(spans&expected)/len(expected),
        blocks=len(spans),tools=len(names),path_id=digest(dump(path)),possible_lcp=common,
        app_ttft_ms=tm["ttft_ms"]+prep,app_wall_ms=elapsed,**p,**tm)
    return entry,ids


def plan(arms,rows,mode,seed):
    rng=random.Random(seed)
    if mode=="cold":
        ids=list(range(0,len(rows)))
        rng.shuffle(ids)
        for i in ids:
            order=list(arms)
            rng.shuffle(order)
            for a in order:
                yield a,[rows[i]]
    else:
        order=list(arms)
        rng.shuffle(order)
        for a in order:
            yield a,rows


def run(args):
    tree=Tree()
    check=tree.validate()
    if check!=read(HOME/"inventory.json"):
        raise ValueError("Regenerate graph and manifest first")
    router=Router()
    rows=requests()
    if args.count:
        rows=rows[:args.count]
    scope=scope_for(tree,args.scale)
    info=suite(tree,scope,rows,router)
    config=args.config or ("native" if args.scale=="small" else "wide")
    limit=CONFIGS[config][0]
    assert info["full"]+info["max_tail"]+LIMIT+16<limit
    folder=HOME/"runs"/args.run
    folder.mkdir(exist_ok=True,parents=True)
    info.update(config=config,scale=args.scale,mode=args.mode,arms=args.arms,seed=args.seed,
                version=sha(Path(__file__)),inventory_hash=sha(HOME/"tree.json"),
                data_hash=sha(HOME/"workload"/"cases.json"),grammar=GRAMMAR,limit=LIMIT)
    print(args.run,info["full"],info["max_tail"],info["requests"],flush=True)
    path=folder/"rows.jsonl"
    if args.prepare:
        for arm in args.arms:
            choices=[prepared(tree,scope,arm,r,router)[0] for r in rows]
            print(arm,[x["static"] for x in choices],flush=True)
        return
    if path.exists() and path.stat().st_size:
        raise FileExistsError("Choose a fresh --run name")
    write(folder/"plan.json",info)
    with start(config,folder) as api,path.open("w",encoding="utf8") as log:
        # Confirm the local tokenizer and the server agree on the static and tail join.
        example=rows[0]["text"]
        branch=tree.path(scope,[scope[0]],"joint")
        prompt=ROOT+"".join(tree.nodes[k]["text"] for k in branch)+END+TAIL+example+ASK
        if api.tokens(prompt)!=tree.compile_ids(branch)+tokens(TAIL+example+ASK):
            raise ValueError("Server and frontend tokenizer disagree")
        api.generate(api.tokens("Dry run. Respond with a proposal."),GRAMMAR,32)
        for j,(arm,seq) in enumerate(plan(args.arms,rows,args.mode,args.seed)):
            api.erase()
            previous=[]
            for i,r in enumerate(seq):
                e,previous=one(api,tree,router,scope,arm,r,previous,j,i)
                log.write(dump(e)+"\n")
                log.flush()
                print(arm,i,e["case"],e["input_n"],e["cache_n"],e["predicted_n"],
                      round(e["app_ttft_ms"]),round(e["app_wall_ms"]),int(e["name_match"]),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--scale",choices=("small","mid","large","all"),default="small")
    a.add_argument("--config",choices=CONFIGS)
    a.add_argument("--mode",choices=("trace","cold"),default="trace")
    a.add_argument("--count",type=int,choices=range(1,17))
    a.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    a.add_argument("--run",required=True)
    a.add_argument("--seed",type=int,default=42)
    a.add_argument("--prepare",action="store_true")
    run(a.parse_args())
