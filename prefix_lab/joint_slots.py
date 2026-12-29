"""One model, four explicit server slots sharing the same KV token budget."""
import argparse
from time import perf_counter
import numpy as np
from joint_bench import (HOME,Tree,requests,Router,scope_for,prepared,suite,GRAMMAR,LIMIT,
                          start,write,read,canonical,dump,LCP,parse,digest,CONFIGS)
from joint_check import compare

ARMS=("full","plain","joint","clause")
N=4


class Pool:
    """Only past prompts that actually ran occupy slots. Reserve before calling the server."""
    def __init__(self,capacity,n=N):
        self.cap=capacity
        self.slots=[None]*n

    def choose(self,ids,step):
        # Do not overwrite an unrelated slot just to reuse the common role header.
        lcp=[LCP(v[0],ids) if v else 0 for v in self.slots]
        winner=int(np.argmax(lcp))
        if lcp[winner]<128:
            winner=min(range(len(lcp)),key=lambda j:self.slots[j][2] if self.slots[j] else -1)
        others=sorted((j for j,v in enumerate(self.slots) if j!=winner and v),key=lambda j:self.slots[j][2])
        need=sum(self.slots[j][1] for j in others)+len(ids)+LIMIT+32
        evicted=[]
        while need>self.cap:
            if not others:
                raise ValueError("Request would exceed the pool")
            j=others.pop(0)
            evicted.append(j)
            need-=self.slots[j][1]
            self.slots[j]=None
        self.slots[winner]=(ids,len(ids)+LIMIT+32,step)
        return winner,lcp[winner],evicted,need


def measure(config,run):
    tree=Tree()
    router=Router()
    scale="small" if config=="native" else "all"
    scope=scope_for(tree,scale)
    rows=requests()
    info=suite(tree,scope,rows,router)
    folder=HOME/"runs"/run
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"rows.jsonl"
    if path.exists() and path.stat().st_size:
        raise FileExistsError(path)
    write(folder/"plan.json",dict(info,config=config,scale=scale,slots=N,arms=ARMS,grammar=GRAMMAR,limit=LIMIT))
    with start(config,folder,slots=N) as api,path.open("w",encoding="utf8") as log:
        api.generate(api.tokens("Propose a call."),GRAMMAR,32)
        for arm in ARMS:
            for j in range(N):
                api.erase(j)
            pool=Pool(api.capacity)
            for i,r in enumerate(rows):
                t=perf_counter()
                p,ids=prepared(tree,scope,arm,r,router)
                slot,expected,evict,need=pool.choose(ids,i)
                for j in evict:
                    api.erase(j)
                before=(perf_counter()-t)*1e3
                text,tm=api.generate(ids,GRAMMAR,LIMIT,slot=slot)
                elapsed=(perf_counter()-t)*1e3
                assert tm["cache_n"]==expected,(tm["cache_n"],expected,arm,i,slot)
                d,n,args=parse(text)
                true=d==r["domain"] and n==r["tool"]
                route=p.pop("path")
                ts={k[2:] for k in route if k.startswith("t:")}
                spans={k for k in route if k.startswith("p:")}
                required={k for doc in r["docs"] for part in tree.units[doc] for k in part}
                record=dict(case=r["id"],domain=r["domain"],arm=arm,slot=slot,repeat=i,evicted=evict,
                    reserved=need,expected=expected,app_ttft_ms=tm["ttft_ms"]+before,app_wall_ms=elapsed,
                    output_hash=digest(text),proposal=(d,n),name_match=true,
                    exact=true and canonical(args)==canonical(r["args"]),review=n=="REVIEW",parse_ok=n is not None,
                    exhausted=tm["predicted_n"]>=LIMIT,offered=(str(d)+"."+str(n)) in ts,
                    visible=r["domain"]+"."+r["tool"] in ts,tools=len(ts),blocks=len(spans),
                    ref_span_recall=len(spans&required)/len(required),all_source=required<=spans,**p,**tm)
                log.write(dump(record)+"\n")
                log.flush()
                print(arm,i,slot,evict,len(ids),expected,int(elapsed),flush=True)
    verify(run)


def verify(run):
    import json
    tree,router=Tree(),Router()
    folder=HOME/"runs"/run
    meta=read(folder/"plan.json")
    engine=read(folder/"engine.json")
    assert engine["config"]==meta["config"] and engine["ctx"]==CONFIGS[meta["config"]][0]
    scope=scope_for(tree,meta["scale"])
    assert list(scope)==meta["scope"]
    data=requests()
    grouped={k:[] for k in ARMS}
    states={k:Pool(engine["ctx"]) for k in ARMS}
    for line in (folder/"rows.jsonl").read_text(encoding="utf8").splitlines():
        r=json.loads(line)
        k=r["arm"]
        i=len(grouped[k])
        x=data[i]
        assert r["case"]==x["id"]
        info,ids=prepared(tree,scope,k,x,router)
        slot,prefix,evictions,reserve=states[k].choose(ids,i)
        assert (slot,prefix,evictions,reserve)==(r["slot"],r["cache_n"],r["evicted"],r["reserved"])
        assert reserve<=engine["ctx"] and r["input_n"]==len(ids)==r["cache_n"]+r["prompt_n"]
        assert info["static"]==r["static"] and r["app_ttft_ms"]<=r["app_wall_ms"]+.01
        grouped[k].append(r)
    assert all(len(v)==len(data) for v in grouped.values())
    result=dict(n_slots=N,global_budget=engine["ctx"],scale=meta["scale"],all=compare(grouped),
                after_cycle=compare({k:r[4:] for k,r in grouped.items()}),
                evictions={k:sum(len(z["evicted"]) for z in r) for k,r in grouped.items()})
    write(folder/"verified.json",result)
    print(result["all"]["ratios"]["full_over_joint"])


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--config",choices=CONFIGS,default="native")
    a.add_argument("--run",required=True)
    a.add_argument("--verify",action="store_true")
    args=a.parse_args()
    if args.verify:
        verify(args.run)
    else:
        measure(args.config,args.run)
