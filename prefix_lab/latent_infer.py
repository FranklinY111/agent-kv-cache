"""Zero-generation, dry-run router. The executor needs a different KV sequence."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch
from scipy.special import softmax
from orchestrate_data import read, write, DOMAINS, HISTORY, prefix, matrix
from orchestrate_model import probabilities as lexical
from latent_native import Native, ROOT, cosine
from latent_embed import trace, run_seq, history_ids
from latent_train import load_probe, load_docs
from latent_sets import probabilities, required, Prefix, catalog, inventory, INPUT
from latent_policy import Compiler, load, normalize, top_mass


class Router:
    """The resident argument refers to tool IDs in a full-policy executor slot.
    No state is mutated until the caller accepts a proposed placement.
    """
    def __init__(self,domain,fold,level="90",variant="sets"):
        if variant not in ("sets","stream","fusion","stream_fusion"):
            raise ValueError("Unknown score backend")
        self.variant=variant
        if variant.endswith("fusion"):
            with np.load(ROOT.parent/"scoped"/domain/f"fold{fold}.npz") as prior:
                self.lexical=(prior["w"],prior["b"])
            self.coeff=read(ROOT/"diagnostics.json")[domain]["weights_hidden_hash"][fold]
        self.net=load_probe(domain,fold)
        with torch.no_grad():
            t,p,raw=load_docs(domain)
            self.keys=self.net.keys(t,p)
        with np.load(ROOT/domain/f"fold{fold}.npz") as z:
            self.link=normalize(z["link"])
        self.compiler=Compiler(load(domain))
        settings=read(ROOT/variant/(domain+".json"))
        info=settings["folds"][str(fold)]
        self.temp=info["temperature"]
        self.cutoff=info[level]["calibration"]["threshold"]
        self.tau=info[level]["gate"]["threshold"]
        self.names=raw["names"]
        self.slot=Prefix(catalog(*inventory(INPUT/domain)),settings["cost"],settings["budget"])
        if self.slot.cat.names!=self.names or self.compiler.names!=self.names:
            raise ValueError("Incompatible tools")

    @torch.inference_mode()
    def head(self,h,history=None):
        z=self.net(torch.as_tensor(h,dtype=torch.float32).reshape(1,-1),self.keys)
        top,mode,policy=(a.numpy() for a in z)
        if self.variant.endswith("fusion"):
            if history is None:
                raise ValueError("The fusion model also needs the visible history")
            x=matrix([prefix(history).features()])
            p=lexical(x,self.lexical)
            top=self.coeff[0]*top.astype(float)+self.coeff[1]*np.log(p.clip(min=1.e-30))
        return top,mode,policy

    def plan(self,logits,resident=(),*,known_call=False,epsilon=None):
        top,mode,clauses=logits
        s,h=probabilities(top.astype(float),self.temp)
        pred=int(s.argmin())
        result=dict(mode="call" if mode.argmax()==1 else "reply",known_call=known_call,
                    call_score=float(softmax(mode[0])[1]),top_tool=self.names[pred],
                    entropy=float(h[0]),focus=False,execution_authorized=False)
        if not known_call and result["mode"]=="reply":
            return result
        need=required(s,self.cutoff)[0]
        focus=bool(h[0]<=self.tau)
        if epsilon is None or self.slot.size(need)>self.slot.budget:
            order,size,new,_=self.slot.transition(resident,need,focus,False)
        else:
            from latent_epsilon import epsilon_order
            order=epsilon_order(self.slot,resident,need,epsilon,focus)
            size,new=self.slot.size(order),self.slot.fresh(resident,order)
        over=size>self.slot.budget
        menu=list(order)
        p=softmax(top[0,menu].astype(float))
        projected=p@self.link[menu]
        weights=normalize((softmax(clauses[0].astype(float))+projected)@self.compiler.membership)
        units=top_mass(weights,.80)
        result.update(focus=focus,mandatory=[self.names[i] for i in need],
                      tools=[self.names[i] for i in menu],order=menu,sections=units,
                      static_tokens=size,fresh_static_tokens=size if over else new,
                      static_overflow=over,full_set_fallback=self.cutoff is None,
                      instruction=("Check evidence and policy before filling arguments for "
                         +self.names[pred]+". If unsupported, request REVIEW." if focus else
                         "Compare the candidates. If evidence or scope is insufficient, request REVIEW."))
        return result

    def compile(self,plan,history,budget=8192,previous=()):
        """Return the proposal and complete-check layouts, never a write permission."""
        if not plan.get("tools"):
            raise ValueError("Reply decision has no tool path")
        tail="<|im_start|>user\n"+json.dumps(history,ensure_ascii=False)+"\n"+plan["instruction"]+"<|im_end|>\n"
        return self.compiler.render(plan["order"],plan["sections"],history=tail,budget=budget,previous=previous)


def stream_history(native,history):
    """Match the inference backend used during incremental recalibration."""
    tokens,spots,_=trace(history+[dict(role="assistant",content="")])
    if len(tokens)>native.capacity or tokens!=history_ids(history):
        raise ValueError("Invalid history or slot overflow")
    native.begin()
    start=0
    for j in spots:
        new=tokens[start:j+1]
        if len(new)>native.limit:
            raise ValueError("Increment exceeds the calibrated batch size")
        h=native.push(new,[len(new)-1])[0]
        start=j+1
    return h


def stats(x):
    return dict(zip(("p50","p95","mean"),map(float,(*np.percentile(x,[50,95]),np.mean(x)))))


def bench(native,domain):
    routers=[Router(domain,i) for i in range(5)]
    with np.load(ROOT.parent/"scoped"/domain/"steps.npz") as f:
        fold,episode=f["fold"],f["episode"]
    saved=np.load(ROOT/domain/"hidden.npy",mmap_mode="r")
    history=[r["traj"] for p in sorted(HISTORY.glob("*-"+domain+".json")) for r in read(p)]
    sample=np.linspace(0,len(history)-1,14,dtype=int)
    latency=[]
    # A steady-state CPU pass with no decode, no tokenizer and no model loading.
    for i in np.linspace(0,len(saved)-1,550,dtype=int):
        router=routers[fold[i]]
        h=saved[i].astype(np.float32)
        a=perf_counter_ns()
        logits=router.head(h)
        b=perf_counter_ns()
        router.plan(logits,known_call=True)
        c=perf_counter_ns()
        latency.append([(b-a)/1e6,(c-a)/1e6])
    times=np.array(latency[50:])
    rows=[]
    for j in sample:
        ids,spots,_=trace(history[j])
        indices=np.flatnonzero(episode==j)
        assert len(indices)==len(spots)
        cursor=0
        resident=()
        native.begin()
        for i,end in zip(indices,spots):
            router=routers[fold[i]]
            new=ids[cursor:end+1]
            a=perf_counter_ns()
            z=native.push(new,[len(new)-1])[0]
            b=perf_counter_ns()
            out=router.head(z)
            plan=router.plan(out,resident)
            c=perf_counter_ns()
            if "order" in plan:
                resident=() if plan["static_overflow"] else tuple(plan["order"])
            ref=saved[i].astype(np.float32)
            baseline=router.head(ref)
            rows.append(dict(i=int(i),first=not cursor,added=len(new),prefill=(b-a)/1e6,
                             head_and_plan=(c-b)/1e6,total=(c-a)/1e6,similarity=cosine(z,ref),
                             tool_same=bool(out[0].argmax()==baseline[0].argmax()),
                             mode_same=bool(out[1].argmax()==baseline[1].argmax())))
            cursor=end+1
    report=dict(episodes=len(sample),steps=len(rows),min_cosine=min(r["similarity"] for r in rows),
                tool_agree=sum(r["tool_same"] for r in rows),mode_agree=sum(r["mode_same"] for r in rows),
                cpu_n=len(times),head_ms=stats(times[:,0]),head_and_plan_ms=stats(times[:,1]))
    for key,part in (("first",True),("incremental",False),("all",None)):
        selected=[r for r in rows if part is None or r["first"]==part]
        report[key]={k:stats([r[k] for r in selected]) for k in ("added","prefill","head_and_plan","total")}
        report[key]["n"]=len(selected)
    write(ROOT/domain/"stream.json",rows)
    return report


def run(args):
    torch.set_num_threads(1)
    with Native(ctx=8192,batch=1024,seqs=1) as native:
        if args.bench:
            run_seq(native,[100]*100,[99])
            out={d:bench(native,d) for d in DOMAINS}
            write(ROOT/"latency.json",out)
            print(json.dumps(out,indent=2))
            return
        router=Router(args.domain,args.fold,args.level,args.variant)
        history=read(args.history) if args.history else [dict(role="user",content=args.text)]
        if not isinstance(history,list) or not history or history[-1].get("role") not in ("user","tool"):
            raise ValueError("Expected a JSON array of messages ending with the current user or tool")
        ids=history_ids(history)
        if len(ids)>native.capacity:
            raise ValueError("History exceeds the router slot")
        z=stream_history(native,history)
        plan=router.plan(router.head(z,history),known_call=args.known_call,epsilon=args.epsilon)
        plan["variant"]=args.variant
        if "order" in plan:
            layouts=router.compile(plan,history)
            plan["layouts"]={k:dict(path=layouts[k]["path"],tokens=len(layouts[k]["ids"]))
                             for k in ("proposal","check")}
            plan["abstain"]=layouts["abstain"]
            plan["missing_for_full_check"]=layouts["missing"]
        print(json.dumps(plan,indent=2,ensure_ascii=False))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--bench",action="store_true")
    a.add_argument("--domain",choices=DOMAINS,default="retail")
    a.add_argument("--fold",type=int,choices=range(5),default=0)
    a.add_argument("--level",choices=["80","90"],default="90")
    a.add_argument("--variant",choices=["stream","stream_fusion"],default="stream")
    a.add_argument("--known-call",action="store_true")
    a.add_argument("--epsilon",type=int,choices=[0,128,256,512,1024],help="Cap extra resident schema tokens")
    g=a.add_mutually_exclusive_group()
    g.add_argument("--history",type=Path)
    g.add_argument("--text",default="I need help with my order. My email is alex@example.com.")
    run(a.parse_args())
