"""Extract causal boundary embeddings only. Resumable by episode batches, no labels as inputs."""
from __future__ import annotations
import argparse
from time import perf_counter as clock
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from integrated_shared import Prefix,SharedWorker,Native,SHARED,KEY,FAMILIES,ms,Transcript,MAX_STATIC
from integrated_history import msg,as_message,action_of,documents,encode,GEN,CAP,grammar_for
from integrated_data import episodes,steps,DOMAINS,HISTORY
from integrated_live import save_contract
from integrated_teacher import monitor
from integrated_ledger import current_scope,append_definitions
from integrated_plan import ROOT
from data import write,dump,MODEL,EXE,sha

CHUNK=20

def source(d,kind):
    return SHARED/"features"/kind/d

def sig(d,family):
    files=[MODEL,EXE.parent/"llama.dll",ROOT/"scoped"/d/"steps.npz",*sorted(HISTORY.glob("*-"+d+".json"))]
    files+=[Path(__file__).with_name(n+".py") for n in ("integrated_shared","integrated_shared_embed",
        "integrated_data","integrated_history","integrated_ledger","integrated_kv","latent_native")]
    return dict(domain=d,family=family,chunk=CHUNK,
                route="Previous observed invocations registered only after observing the current hidden vector",
                hashes={x.name:sha(x) for x in files})

def address(d,family,j):
    return source(d,family)/f"part{j:04d}.npz"

def chunks(d):
    es=episodes(d)
    for j in range(0,len(es),CHUNK):
        yield j,es[j:j+CHUNK]

def load_x(d,family):
    y=steps(d)["y"]
    x=np.empty((len(y),2048),np.float32)
    cursor=0
    for j,es in chunks(d):
        with np.load(address(d,family,j)) as a:
            assert int(a["start"])==cursor==es[0].start
            assert int(a["end"])==es[-1].end
            assert a["x"].shape==(es[-1].end-es[0].start,2048)
            assert np.all(np.isfinite(a["x"]))
            x[cursor:es[-1].end]=a["x"]
            cursor=es[-1].end
    assert cursor==len(x)
    return x

def guard_budget(d):
    names=documents(d)[1]
    from integrated_shared import root_ids
    from integrated_history import suffix
    current=current_scope(d,tuple(range(len(names))))
    sizes={f:len(root_ids(d,f)) for f in FAMILIES}
    worst=sum(len(append_definitions(d,(i,))) for i in range(len(names)))+sizes["register"]
    estimate=worst+len(current)+max(len(suffix(s,True)) for s in names)
    if estimate>MAX_STATIC:raise ValueError(("Check header capacity",estimate))
    return sizes,estimate

def check_native(b,w):
    """Compare the final hidden state with an independently prefetched embedding-only context."""
    checks=[]
    for d in DOMAINS:
        names=documents(d)[1]
        for f in FAMILIES:
            w.reset("append")
            q=Prefix(d,f)
            tr=Transcript()
            tr.add(dict(role="user",content="Can you help with my reservation or order?"))
            for j in range(2):
                p=q.stage(tr)
                pre=w.observe_prefix(p,len(q.header))
                b.begin()
                for i in range(0,len(p)-1,b.limit):
                    part=p[i:-1][:b.limit]
                    b.push(part,list(range(len(part))),read_vectors=False)
                h=b.push([p[-1]],[0])[0]
                cosine=float(pre.state@h/(np.linalg.norm(h)*np.linalg.norm(pre.state)))
                assert cosine>.99,(d,f,j,cosine)
                order=(0,1)
                req=q.complete(order,None,True)
                text,s=w.generate(*req.context.args(),grammar_for(tuple(names[x] for x in order),"call"),limit=8)
                pre.annotate(s)
                req.annotate(s)
                assert s["fresh"]==s["total"]-s["match"]
                if j==1:assert s["match"]==last
                last=s["after"]
                checks.append(dict(domain=d,family=f,step=j,similarity=cosine,
                              previous=pre.original_match,fresh=s["fresh"],ids=len(p),generation=s["generated"]))
                tr.add(as_message("respond",{"content":"Could you tell me more?"}))
                tr.add(dict(role="user",content="I need to change a travel date or delivery address."))
    write(SHARED/"physical.json",dict(checks=checks,bounds={d:list(guard_budget(d)) for d in DOMAINS}))
    print("boundary native control",len(checks),min(q["similarity"] for q in checks),flush=True)

def extract_one(w,d,family,j,es):
    start,end=es[0].start,es[-1].end
    x=np.empty((end-start,w.dim),np.float32)
    sizes=np.empty((len(x),4),np.int32)
    fingerprint=hashlib.sha256()
    names=documents(d)[1]
    cursor=0
    for ep in es:
        w.reset("append")
        state=Prefix(d,family)
        tr=Transcript()
        for i,new,action in ep.decisions():
            assert i==cursor+start
            for m in new:tr.add(m)
            p=state.stage(tr)
            # The assistant message has not yet been read. Insert no forecasts,
            # ground-truth scopes or future tool definitions before this boundary.
            pre=w.observe_prefix(p,len(state.header))
            x[cursor]=pre.state
            sizes[cursor]=(pre.end,pre.original_match,len(state.shown),int(state.rebased))
            fingerprint.update(np.asarray(p,dtype="<i4").tobytes())
            n,_=action_of(action)
            state.register((names.index(n),) if n and family=="register" else ())
            cursor+=1
    assert cursor==len(x) and np.all(np.isfinite(x))
    out=address(d,family,j)
    temp=out.with_suffix(".incomplete")
    with temp.open("wb") as stream:
        np.savez(stream,x=x,counts=sizes,start=start,end=end,inputs=fingerprint.hexdigest())
    temp.replace(out)
    return int((sizes[:,0]-sizes[:,1]).sum())

def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--domains",nargs="+",default=list(DOMAINS))
    p.add_argument("--families",nargs="+",choices=FAMILIES,default=["register","signature","complete"])
    p.add_argument("--check-only",action="store_true")
    a=p.parse_args()
    SHARED.mkdir(parents=True,exist_ok=True)
    with Native(ctx=8192,batch=1024) as b,SharedWorker(b) as w:
        check_native(b,w)
        if a.check_only:return
        for family in a.families:
            for d in a.domains:
                save_contract(source(d,family),sig(d,family))
                with (source(d,family)/"progress.jsonl").open("a",encoding="utf8") as file:
                    t=clock()
                    for j,es in chunks(d):
                        if address(d,family,j).exists():continue
                        start=clock()
                        tokens=extract_one(w,d,family,j,es)
                        sec=clock()-start
                        info=dict(episode=j,end=es[-1].end,tokens=tokens,seconds=sec)
                        if j%100==0:info["hardware"]=monitor()
                        file.write(dump(info)+"\n")
                        file.flush()
                        print(family,d,j,es[-1].end,tokens,round(sec,2),round(clock()-t,2),flush=True)
                features=load_x(d,family)
                print("verified",d,family,features.shape,flush=True)

if __name__=="__main__":main()
