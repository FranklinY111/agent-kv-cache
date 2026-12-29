"""Public JSON API. No inference calls. Does not grant tool execution permissions."""
import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from scoped_plan import Compiler, Prices, similarity, statistics, distances
from partition_serial import workflows
from orchestrate_data import ROOT, read, write

OUT=ROOT/"scoped"


def parse_traces(traces,names):
    ids={k:i for i,k in enumerate(names)}
    actual,top,episodes,deps,parallel=[],[],[],[],[]
    for ep,t in enumerate(traces):
        truth=[ids[k] for k in t["tools"]]
        guess=[ids[k] for k in t.get("pred",t["tools"])]
        if len(truth)!=len(guess):
            raise ValueError("Every call must have a corresponding prediction")
        actual.extend(truth)
        top.extend(guess)
        episodes.extend([ep]*len(truth))
        for key,target in (("dependency",deps),("parallel",parallel)):
            for i,j in t.get(key,[]):
                if not 0<=i<j<len(truth):
                    raise ValueError("Edges require earlier/later call positions in the same episode")
                target.append((truth[i],truth[j]))
    return statistics(len(names),actual,top,episodes,deps,parallel)


def zones(schemas,names,stats):
    """Average-link clustering with a cap for pricing large catalogs."""
    if len(names)<=16:
        return [list(range(len(names)))]
    den=np.sqrt(np.maximum(np.outer(stats.f,stats.f),1e-12))
    directed=stats.T+stats.D+stats.M
    affinity=similarity(schemas,names)+np.minimum(1,(directed+directed.T)/den)
    clusters=[[i] for i in range(len(names))]
    while True:
        best=None
        for i,a in enumerate(clusters):
            for j in range(i+1,len(clusters)):
                b=clusters[j]
                if len(a)+len(b)>14:
                    continue
                key=(-float(affinity[np.ix_(a,b)].mean()),i,j)
                if best is None or key<best:
                    best=key
        if best is None:
            return clusters
        _,i,j=best
        clusters[i]=sorted(clusters[i]+clusters.pop(j))


def compile_tools(request):
    sequence=request["tools"]
    schemas={v["function"]["name"]:v for v in sequence}
    if not schemas or len(schemas)!=len(sequence):
        raise ValueError("Missing or duplicate tools")
    names=sorted(schemas)
    allowed=set(request.get("read_tools",[]))
    if allowed-set(names):
        raise ValueError("Unknown read tool")
    prices=Prices(**request.get("prices",{}))
    if not all(np.isfinite(x) and x>=0 for x in asdict(prices).values()):
        raise ValueError("Prices must be finite and nonnegative")
    provided=request.get("traces")
    traces=provided or [dict(tools=row) for row in workflows(schemas)]
    stats=parse_traces(traces,names)
    blocks=zones(schemas,names,stats)
    groups,owner,proofs=[],{},[]
    for z,idx in enumerate(blocks):
        subset={names[i]:schemas[names[i]] for i in idx}
        zone=f"Zone {z}\n" if len(blocks)>1 else ""
        engine=Compiler(subset,request.get("policy",""),sorted(allowed&set(subset)),
                        request.get("budget",2560),zone)
        local=SimpleNamespace(f=stats.f[idx],cold=0.,
             **{k:getattr(stats,k)[np.ix_(idx,idx)] for k in ("T","M","D","P")})
        plan=engine.optimize(local,prices)
        offset=len(groups)
        owner.update({k:v+offset for k,v in plan["owner"].items()})
        for g in plan["groups"]:
            groups.append(dict(g,zone=z,parent=str(z)+"/"+str(g["parent"])))
        proof=plan["proof"]
        proofs.append(dict(tools=sorted(subset),candidate_count=proof["variants"],
            local_gap=proof["cost"]-proof["lower"]))
    if sorted(owner)!=names or any(k not in groups[v]["owned"] for k,v in owner.items()):
        raise ValueError("Ownership failed")
    return dict(owner=owner,groups=groups,read_tools=sorted(allowed),
                traces=len(traces),route_labels=sum("pred" in x for x in traces),
                prior_only=not bool(provided),prices=asdict(prices),zones=proofs,
                solver_scope="all families" if len(blocks)==1 else "bounded neighborhoods",
                execution_authorized=False)


def replay(plan,streams,key="prefix"):
    groups=plan["groups"]
    dist=distances([g[key] for g in groups])
    tokens=calls=switches=episodes=shown=0
    for row in streams:
        prev=-1
        episodes+=int(bool(row))
        for tool in row:
            g=plan["owner"][tool]
            calls+=1
            tokens+=int(dist[prev,g])
            shown+=len(groups[g]["tools"])
            switches+=int(prev!=-1 and prev!=g)
            prev=g
    return dict(episodes=episodes,calls=calls,tokens=tokens,tokens_per_episode=tokens/max(1,episodes),
                switches=switches,visible=shown/max(1,calls))


def car():
    from data import TOOLS, refs, ROOT as HERE
    split=read(ROOT/"split.json")
    assert not set(split["dev"]) & set(split["pool"])
    def rows(key):
        return [[c["name"] for turn in t["turns"] for c in turn["calls"]]
                for t in refs(set(split[key])).values()]
    permissions=read(HERE/"CockpitAgent"/"trace_pilot"/"simulator"/"car_bench_tools.json")
    reads=[k for k,v in permissions.items() if k in TOOLS and v["kind"]=="read"
           and all(v.get(t)==TOOLS[k]["function"].get(t) for t in ("description","parameters"))]
    req=dict(tools=list(TOOLS.values()),policy="Only propose calls. Never execute any actions.",
             read_tools=reads,traces=[dict(tools=r) for r in rows("dev")])
    learned=compile_tools(req)
    prior=compile_tools({k:v for k,v in req.items() if k!="traces"})
    test=rows("pool")
    results={}
    for name,plan in (("schema",prior),("dev",learned)):
        write(OUT/"car"/f"{name}.json",plan)
        results[name]=dict(leaves=len(plan["groups"]),tools=len(plan["owner"]),
            copies=sum(len(g["tools"]) for g in plan["groups"])-len(TOOLS),
            zones=len(plan["zones"]),peak=max(g["tokens"] for g in plan["groups"]),
            held=replay(plan,test),early=replay(plan,test,"flat"))
    write(OUT/"car"/"report.json",results)
    print(results)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--car",action="store_true")
    parser.add_argument("--input",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.car:
        car()
    elif args.input and args.out:
        plan=compile_tools(read(args.input))
        write(args.out,plan)
        print(len(plan["groups"]),plan["solver_scope"])
    else:
        parser.error("Supply --input and --out or --car")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
