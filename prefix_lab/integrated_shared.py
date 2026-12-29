"""One physical KV for hidden-state routing and generation, using the pinned llama.cpp ABI."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter as clock
from pathlib import Path
import json

import numpy as np
from integrated_plan import Menu,Decision,OUT
from integrated_history import (Transcript,documents,catalog,encode,msg,suffix,grammar_for,parse,
           GEN,CAP,RESERVE,HISTORY_CAP,PREAMBLE,TOOLS,CLOSE,MAX_STATIC)
from integrated_ledger import append_definitions,current_scope,Request
from integrated_agent import Context,ms,sha_request
from integrated_kv import Worker,Native,Entry,Book,lcp,Capacity
from latent_native import bind,P,I,B,V
from data import dump

SHARED=OUT/"shared"
KEY=("executor",)
FAMILIES=("complete","signature","register")

def compact_type(x):
    if "enum" in x:return x["enum"]
    kind=x.get("type","any")
    if kind=="object" and x.get("properties"):
        req=set(x.get("required",()))
        return {k+("" if k in req else "?"):compact_type(v) for k,v in x["properties"].items()}
    if kind=="array":return [compact_type(x.get("items",{}))]
    return kind

def signature(schema):
    f=schema["function"]
    args=f.get("parameters",{})
    return dump(dict(name=f["name"],arguments=compact_type(args) if args.get("properties") else {}))

@lru_cache(maxsize=6)
def root_ids(domain,family):
    policy,names,schemas=documents(domain)
    if family=="complete":
        return catalog(domain,tuple(range(len(names))))
    if family=="signature":
        lines="\n".join(signature(json.loads(s)) for s in schemas)
        text="<|im_start|>system\n"+PREAMBLE+policy+"\n\nParameter types follow. A trailing ? marks an optional parameter."+TOOLS+lines+CLOSE
    elif family=="register":
        # No dynamic tool definition precedes a previously committed dialogue.
        text=("<|im_start|>system\n"+PREAMBLE+policy+
              "\n\nTool definitions are supplied as needed in this conversation. "
              "Use only currently enabled tools.\n<tools>"+CLOSE)
    else:raise KeyError(family)
    return tuple(encode(text))

class Prefix:
    def __init__(self,domain,family):
        self.domain=domain
        self.family=family
        self.header=root_ids(domain,family)
        self.history=()
        self.shown=() if family=="register" else tuple(range(len(documents(domain)[1])))
        self.committed=self.header
        self.spans=((0,len(self.header)),)
        self.awaiting=False
        self.rebased=False

    def stage(self,tr):
        if self.awaiting:raise RuntimeError("Missing scope registration")
        hist,self.meta=tr.view()
        self.rebased=hist[:len(self.history)]!=self.history
        if self.rebased:
            old=append_definitions(self.domain,self.shown) if self.family=="register" else ()
            self.prefix=self.header+old+hist
            self.spans=((0,len(self.header)+len(old)),)
        else:
            self.prefix=self.committed+hist[len(self.history):]
        self.history=hist
        self.awaiting=True
        if len(self.prefix)>=CAP-RESERVE:raise Capacity("Shared stage overflow")
        return self.prefix

    def register(self,order):
        """Only called after the hidden state for the current observation has been read."""
        if not self.awaiting:raise RuntimeError("No committed observation")
        new=tuple(i for i in order if i not in self.shown)
        if new:
            if self.family!="register":raise RuntimeError("Unexpected declaration")
            increment=append_definitions(self.domain,new)
            self.committed=self.prefix+increment
            self.spans+=((len(self.prefix),len(self.committed)),)
            self.shown+=new
        else:self.committed=self.prefix
        self.awaiting=False
        return new

    def complete(self,order,focus,known):
        new=self.register(order)
        note=current_scope(self.domain,order) if self.family=="register" and len(order)<len(self.shown) else ()
        ids=self.committed+note+suffix(focus,known)
        if len(ids)+RESERVE>CAP:raise Capacity("Shared completion overflow")
        prompt=Context(KEY,ids,len(self.header),len(self.committed),0,self.meta)
        return Request(prompt,order,self.shown,self.spans,new,0,self.rebased)

@dataclass
class Prepared:
    state:np.ndarray
    original_match:int
    end:int
    cache_ms:float
    prefill_ms:float

    def annotate(self,stats):
        # The second operation saw a hit on the entire staged sequence. Charge
        # the first operation here as well, exactly once, on the same token axis.
        assert stats["match"]==self.end
        n=self.end-self.original_match
        stats.update(match=self.original_match,fresh=stats["fresh"]+n,boundary=self.end,
                     boundary_tokens=n,boundary_ms=self.prefill_ms,probe_n=0,
                     cache_ms=stats["cache_ms"]+self.cache_ms,
                     prefill_ms=stats["prefill_ms"]+self.prefill_ms,
                     first_ms=stats["first_ms"]+self.prefill_ms+self.cache_ms,
                     infer_ms=stats["infer_ms"]+self.prefill_ms+self.cache_ms)
        assert stats["fresh"]==stats["total"]-stats["match"]

class SharedWorker(Worker):
    """Read one last embedding in the current context. No sequence copy or second prefill."""
    def __init__(self,base,capacity=CAP,slots=4):
        super().__init__(base,capacity,slots)
        self.dim=base.dim
        self.emb=bind(self.lib,"llama_get_embeddings_ith",V,P,I)
        self.set_emb=bind(self.lib,"llama_set_embeddings",None,P,B)

    def observe_prefix(self,prefix,root):
        t=clock()
        if self.book.mode!="append" or self.book.slots!=1:
            raise RuntimeError("Requires a single append-only executor")
        assert 0<root<len(prefix)<self.capacity
        previous=self.book.entries.get(0)
        match=lcp(previous.tokens,prefix) if previous else 0
        # Normally a new tool or user message was appended. On an exact retry,
        # re-evaluate just the final token so an embedding is actually available.
        match=min(match,len(prefix)-1)
        self.cut(0,match)
        self.used=match
        prepared=ms(t)
        self.issue(0,prefix[match:-1])
        self.set_emb(self.ctx,True)
        try:
            state=self.push([prefix[-1]],[0])[0].copy()
            self.sync(self.ctx)
        finally:
            self.set_emb(self.ctx,False)
        self.check_pos(0,len(prefix))
        self.book.step+=1
        self.book.cursor=len(prefix)
        self.book.prev=KEY
        self.book.entries={0:Entry(KEY,prefix,root,[(0,len(prefix))],self.book.step)}
        return Prepared(state,match,len(prefix),prepared,ms(t)-prepared)

@dataclass(frozen=True)
class Unit:
    family:str
    menu:str="balanced"
    gate:str="soft"
    focus:bool=True
    model:str="fusion"
    kv:str="append"

UNITS={
    "sharedfull":Unit("complete"),
    "sharedsig":Unit("signature"),
    "sharedreg":Unit("register"),
    "sharedreg3":Unit("register","top3"),
    "sharedreghard":Unit("register",gate="hard"),
    "sharedsighard":Unit("signature",gate="hard"),
    "sharedall":Unit("complete","full"),
    "sharedsigall":Unit("signature","full"),
    "sharedregpure":Unit("register",model="hidden"),
    "sharedsignone":Unit("signature",menu="full",gate="none",focus=False,model="none"),
}

class SharedAgent:
    def __init__(self,worker,router,unit):
        from integrated_shared_train import learned
        self.r=router
        self.s=unit
        self.worker=worker
        self.worker.reset("append")
        self.decoder=learned(router.domain,router.fold,unit.family) if unit.model!="none" else None
        self.tr=Transcript()
        self.state=Prefix(self.r.domain,unit.family)
        self.incoming=[]
        self.prev=Menu()
    def observe(self,m):self.incoming.append(m)
    def act(self,known=False,limit=GEN,route_only=False):
        t=clock()
        for m in self.incoming:self.tr.add(m)
        self.incoming.clear()
        ingest=ms(t)
        if route_only:
            # Only actual executor invocations require selecting a scope. The next
            # call will append the intervening transcript in its entirety.
            return None,None,dict(ingest_ms=ingest,agent_ms=ms(t),probe_n=0)
        prefix=self.state.stage(self.tr)
        stage_time=ms(t)
        pre=None
        d=None
        stats={}
        if self.decoder is not None:
            pre=self.worker.observe_prefix(prefix,len(self.state.header))
            t1=clock()
            d=self.decoder.decision(pre.state,self.tr.visible,self.s.model)
            stats.update(head_ms=ms(t1),call_score=d.call,top=d.top,confident=d.focus,proto=d.proto)
        else:t1=clock()
        scope=self.r.choose(self.s.menu,d,self.prev)
        kind="call" if known else "both"
        if self.s.gate=="hard" and not known:
            kind="call" if d.call>=.5 else "chat"
            if kind=="chat" and self.prev.order:scope=self.prev
        focus=None
        if d and self.s.focus and (known or d.call>=.5) and d.focus and d.top in scope.order:
            focus=self.r.names[d.top]
        self.prev=scope
        route_ms=ms(t1)
        req=self.state.complete(scope.order,focus,known)
        names=tuple(self.r.names[x] for x in req.active)
        grammar=grammar_for(names,kind)
        before=ms(t)
        text,a=self.worker.generate(*req.context.args(),grammar,limit)
        ttft=before+a["first_ms"]
        if pre is not None:pre.annotate(a)
        req.annotate(a)
        name,args=parse(text)
        if (name not in names and name!="respond") or (kind=="call" and name=="respond") or (a["exhausted"] and name!="respond"):
            name,args=None,None
        total=ms(t)
        boundary=(pre.cache_ms+pre.prefill_ms) if pre else 0.
        stats.update(a,**req.context.history,ingest_ms=ingest,route_ms=route_ms,
                     render_ms=before-route_ms-ingest-boundary,ttft_ms=ttft,agent_ms=total,
                     order=list(scope.order),active=list(req.active),shown=list(req.shown),
                     activated=list(req.new),leaf=scope.leaf,focus=focus,kind=kind,
                     output_hash=sha_request(text),action=name,dynamic_tools=0)
        return name,args,stats
