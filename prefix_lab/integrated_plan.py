"""Compile the user's current topology per held-out fold, and use the same policy online and offline."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.special import softmax
import torch

from latent_subagent import (SubagentRouter, ROOT as LATENT, DOMAINS, INPUT, inventory, read, write,
    build_block_tokenizer_tables,certify_prefix_layouts,select_cal_routing_params)
from latent_infer import Router
from latent_sets import probabilities,required
from data import sha

ROOT=LATENT.parent
OUT=ROOT/"integrated"
PLANS=OUT/"plans"
ALL=("full","partition","scoped","top3","prototype","compact","balanced","flat","expanded","conformal")
 
def fixed_plan(names,owned,orders,tables,**fields):
    convert=lambda groups:[[names.index(t) for t in row] for row in groups]
    cores=convert(owned)
    assert sorted(sum(cores,[]))==list(range(len(names)))
    order=convert(orders)
    assert all(set(c)<=set(s) and len(s)==len(set(s)) for c,s in zip(cores,order))
    _,_,dist=certify_prefix_layouts(dict(enumerate(order)),tables,4096)
    return dict(cores=cores,orders=order,dist=dist.tolist(),**fields)

def compile_one(domain,fold):
    torch.set_num_threads(1)
    schemas,policy=inventory(INPUT/domain)
    tb=build_block_tokenizer_tables(schemas,policy)
    names=tb["names"]
    with np.load(ROOT/"scoped"/domain/"steps.npz") as z:
        y,ep,folds,users=(z[k] for k in ("y","episode","fold","user"))
        assert names==z['names'].tolist()
    cal=np.flatnonzero((y>=0)&(folds==(fold+1)%5))
    with np.load(LATENT/"stream_fusion"/domain/f"fold{fold}.npz") as z:
        assert set(z["cal"])>=set(cal)
        assert not np.intersect1d(users[z["train"]],users[z["test"]]).size
        p=softmax(z["tool"][cal],axis=1)
    part=[v["tools"] for v in read(ROOT/"partition"/domain/"serial"/"2560"/"plans.json")["serial"]["slots"]]
    sc=read(ROOT/"scoped"/domain/f"plan{fold}.json")["groups"]
    cfg=dict(mode="owner_only")
    plans=dict(partition=fixed_plan(names,part,part,tb,params=cfg),
               scoped=fixed_plan(names,[g["owned"] for g in sc],[g["tools"] for g in sc],tb,params=cfg))
    for preset in ("balanced","compact"):
        new=SubagentRouter(domain,fold,preset=preset)
        b=new.built
        assert names==b["names"]
        policy_params=select_cal_routing_params(b,y[cal],ep[cal],p)
        plans[preset]=dict(cores=[list(map(int,x)) for x in b["cores"]],
            orders=[list(map(int,b["orders"][i])) for i in range(new.K)],
            dist=b["dist"].tolist(),params=policy_params,prototypes=b["E_core"].tolist())
        if preset=="balanced":
            for q in np.eye(96)[:8]:
                assert new.route_from_query_vector(q)["agent_id"]==int(np.argmax(b["E_core"]@q))
    return dict(domain=domain,fold=fold,names=names,plans=plans,
                tokenizer=sha(INPUT/domain/"wiki.md"),model=sha(LATENT/domain/f"model{fold}.pt"),
                topology_code=sha(Path(__file__).with_name("latent_subagent.py")))

def build_all(check=False):
    for d in DOMAINS:
        for f in range(5):
            path=PLANS/d/f"fold{f}.json"
            out=compile_one(d,f)
            if check or path.exists():
                assert out==read(path),path
            else:
                write(path,out)
            b=out["plans"]["balanced"]
            print(d,f,len(b["orders"]),b["params"],flush=True)


@dataclass(frozen=True)
class Decision:
    logits:tuple
    top:int
    call:float
    focus:bool
    required:tuple
    proto:int

@dataclass(frozen=True)
class Menu:
    order:tuple=()
    leaf:int=-1

class Routing:
    def __init__(self,domain,fold):
        a=read(PLANS/domain/f"fold{fold}.json")
        assert a["domain"]==domain and a["fold"]==fold
        assert a["model"]==sha(LATENT/domain/f"model{fold}.pt")
        assert a["topology_code"]==sha(Path(__file__).with_name("latent_subagent.py"))
        self.domain,self.fold,self.names=domain,fold,a["names"]
        self.schemas,self.policy=inventory(INPUT/domain)
        self.all=tuple(range(len(self.names)))
        self.banks=a["plans"]
        self.owned={k:{t:i for i,grp in enumerate(bank["cores"]) for t in grp} for k,bank in self.banks.items()}
        self.visible={}
        for k,bank in self.banks.items():
            v=np.zeros((len(bank["orders"]),len(self.names)),dtype=bool)
            for a,s in enumerate(bank["orders"]):
                v[a,s]=True
            self.visible[k]=v
        self.proto=np.array(self.banks["balanced"]["prototypes"])
        self.router=Router(domain,fold,variant="stream_fusion")
        self.T=build_block_tokenizer_tables(self.schemas,self.policy)

    @torch.inference_mode()
    def step(self,h,past):
        r=self.router
        z,mode,clause=r.head(h,past)
        net=r.net
        x=torch.as_tensor(h,dtype=torch.float32).reshape(1,-1)
        q=torch.nn.functional.normalize(net.query(((x-net.mean)/net.scale).clamp(-6,6)))
        q1=torch.nn.functional.normalize(q+.25*(torch.tensor(clause).softmax(-1)@r.keys[1]))
        proto=int(np.argmax(self.proto@q1.numpy()[0]))
        s,entropy=probabilities(z.astype(float),r.temp)
        return Decision(tuple(z[0].tolist()),int(z[0].argmax()),float(softmax(mode[0])[1]),
                         bool(entropy[0]<=r.tau),tuple(map(int,required(s,r.cutoff)[0])),proto)

    def choose(self,variant,decision,prev=Menu()):
        """No ground-truth arguments, task IDs or future events are accepted here."""
        if variant=="full":
            return Menu(self.all)
        d=decision
        if variant=="top3":
            return Menu(tuple(sorted(map(int,np.argsort(-np.asarray(d.logits),kind="stable")[:3]))))
        if variant=="conformal":
            return Menu(tuple(sorted(d.required)))
        if variant=="prototype":
            return Menu(tuple(self.banks["balanced"]["orders"][d.proto]),d.proto)
        bank=variant if variant in self.banks else "balanced"
        spec=self.banks[bank]
        params=spec["params"]
        mode=params["mode"]
        top=d.top
        own=self.owned[bank][top]
        a=own
        if mode!="owner_only":
            prob=self.visible[bank]@softmax(d.logits)
            old=prev.leaf
            if old>=0 and self.visible[bank][old,top] and prob[own]-prob[old]<=params["stay_delta"]:
                a=old
            elif mode=="cache_aware" and variant!="expanded":
                # For a matched flat-vs-tree ablation, freeze the selected sequence of leaves.
                a=max(np.flatnonzero(self.visible[bank][:,top]).tolist(),
                      key=lambda x:prob[x]+.15*(x==own)-.02*len(spec["orders"][x])
                        -params["kv_beta"]*spec["dist"][old][x]/1000.)
        order=tuple(spec["orders"][a])
        if variant=="flat":
            order=tuple(sorted(order,key=lambda i:i not in spec["cores"][a]))
        elif variant=="expanded":
            need=set(d.required)|{d.top}
            if need<=set(prev.order) and (d.focus or len(prev.order)==len(self.all)):
                return prev
            miss=sorted(need-set(order))
            if miss and not d.focus:
                target=set(order)|need
                kept=[]
                for t in prev.order:
                    if t not in target:break
                    kept.append(t)
                rest=[x for x in (*order,*miss) if x not in kept]
                if len(kept)<len(prev.order) and rest:
                    front=max(rest,key=lambda t:self.T["overlap"][prev.order[len(kept)]][t])
                    rest.remove(front)
                    rest.insert(0,front)
                order=tuple(kept+rest)
                a=-1
            if len(self.T["root_ids"])+len(self.T["close_ids"])+sum(self.T["tool_lens"][t] for t in order)>4096:
                order=tuple(sorted(need))
                a=-1
        elif variant not in self.banks:
            raise ValueError(variant)
        return Menu(order,a)


@lru_cache(maxsize=10)
def routing(domain,fold):
    return Routing(domain,fold)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--check",action="store_true")
    build_all(a.parse_args().check)
