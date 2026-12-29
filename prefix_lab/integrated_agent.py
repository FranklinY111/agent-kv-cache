"""Causal shared-weight inference. The Agent has no handle to the task, user simulator or scorer."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from time import perf_counter as clock
from functools import lru_cache
import hashlib
import json

from integrated_plan import Menu, ALL, routing
from integrated_history import (Transcript, catalog, documents, suffix, msg, ASSIST, TOOLS, CLOSE,
                                PREAMBLE, grammar_for, parse, GEN, MAX_STATIC, as_message)
from integrated_kv import Worker, Native, Capacity, Book
from latent_embed import message, encode, NEXT, ROOT_TEXT, history_ids
from latent_exec import canonical


@dataclass(frozen=True)
class Spec:
    menu:str="balanced"
    kv:str="branch"
    hist:str="exact"
    gate:str="soft"
    focus:bool=True
    layout:str="front"

ARMS={k:Spec(menu=k) for k in ALL}
ARMS.update(full=Spec("full","append",gate="none",focus=False),
            hint=Spec("full","append"),
            single=Spec(kv="append"), static=Spec(kv="static"),
            cold=Spec(kv="cold"), nofocus=Spec(focus=False),
            window=Spec(hist="window"), checkpoint=Spec(hist="checkpoint"),
            anchors=Spec(hist="anchors"), hard=Spec(gate="hard"),
            mask=Spec(kv="append",layout="mask"),
            late=Spec(kv="append",layout="late"),
            fullcold=Spec("full","cold",gate="none",focus=False),
            fullstatic=Spec("full","static",gate="none",focus=False),
            fullhard=Spec("full","append",gate="hard"))
ARMS['prototype']=Spec(menu="prototype",focus=False)

def sha_request(text):
    return hashlib.sha256(text.encode("utf-8",errors="replace")).hexdigest()

def ms(t):
    return (clock()-t)*1000


@lru_cache(maxsize=8192)
def display(domain,order,style):
    policy,names,schemas=documents(domain)
    if style=="front":
        return order,catalog(domain,order),()
    if style=="mask":
        full=tuple(range(len(names)))
        return full,catalog(domain,full),()
    if style=="late":
        policy_ids=tuple(encode(msg("system",PREAMBLE+policy)))
        tools=tuple(encode("<|im_start|>system\n"+TOOLS.lstrip()+"\n".join(schemas[t] for t in order)+CLOSE))
        if len(policy_ids)+len(tools)>MAX_STATIC:raise ValueError("Split catalog over budget")
        return ("late",),policy_ids,tools
    raise ValueError(style)


@dataclass(frozen=True)
class Context:
    key:tuple
    ids:tuple
    static:int
    commit:int
    dynamic_tools:int
    history:dict
    def args(self):
        return self.key,self.ids,self.static,self.commit

def assemble(domain,transcript,spec,menu,focus=None,known=False):
    key,header,tail=display(domain,menu.order,spec.layout)
    history,meta=transcript.view(spec.hist)
    ids=header+history+tail+suffix(focus,known)
    return Context(key,ids,len(header),len(header)+len(history),len(tail),meta)


class ProbeState:
    def __init__(self,native,router,verify=False):
        self.base=native
        self.router=router
        self.seen=0
        self.verify=verify
        self.tokens=[]
        self.base.begin()

    def infer(self,past):
        t=clock()
        delta=encode(ROOT_TEXT) if not self.seen else []
        for m in past[self.seen:]:
            delta+=message(m)
        delta+=encode(NEXT)
        self.seen=len(past)
        if self.verify:
            self.tokens+=delta
            if self.tokens!=history_ids(past):raise AssertionError("Causal probe mismatch")
        if self.base.used+len(delta)>self.base.capacity:raise Capacity("Probe over budget")
        if len(delta)>self.base.limit:raise ValueError("Unexpected delta")
        before=ms(t)
        h=self.base.push(delta,[len(delta)-1])[0]
        after=ms(t)
        d=self.router.step(h,past)
        return d,dict(probe_n=len(delta),probe_input_ms=before,probe_gpu_ms=after-before,
                      head_ms=ms(t)-after,call_score=d.call,top=d.top,confident=d.focus,proto=d.proto)


class Agent:
    def __init__(self,base,worker,router,spec,verify=False):
        self.s=spec
        self.worker=worker
        self.worker.reset(spec.kv)
        self.r=router
        self.probe=ProbeState(base,router,verify) if spec.gate!="none" else None
        self.tr=Transcript()
        self.prev=Menu()
        self.incoming=[]

    def observe(self,m):
        # Delay ingestion to include all updates since the last proposal in the next TTFT.
        self.incoming.append(m)

    def act(self,known=False,limit=GEN,route_only=False):
        t=clock()
        for m in self.incoming:self.tr.add(m)
        self.incoming.clear()
        ingest=ms(t)
        d=None
        stats={}
        if self.probe is not None:d,stats=self.probe.infer(self.tr.visible)
        if route_only:
            return None,None,dict(stats,ingest_ms=ingest,agent_ms=ms(t))
        menu=self.r.choose(self.s.menu,d,self.prev)
        focus=None
        kind="call" if known else "both"
        if d is not None:
            if self.s.gate=="hard" and not known:
                kind="call" if d.call>=.5 else "chat"
                if kind=="chat" and self.prev.order:
                    menu=self.prev
            if self.s.focus and (known or d.call>=.5) and d.focus and d.top in menu.order:
                focus=self.r.names[d.top]
        self.prev=menu
        routing_time=ms(t)-ingest
        prompt=assemble(self.r.domain,self.tr,self.s,menu,focus,known)
        names=tuple(self.r.names[x] for x in menu.order)
        grammar=grammar_for(names,kind)
        before=ms(t)
        text,times=self.worker.generate(*prompt.args(),grammar,limit)
        name,args=parse(text)
        if name not in names and name!="respond":name,args=None,None
        if name=="respond" and kind=="call":name,args=None,None
        if times["exhausted"] and name!="respond":name,args=None,None
        elapsed=ms(t)
        stats.update(times,**prompt.history,ingest_ms=ingest,route_ms=routing_time,
                     render_ms=before-ingest-routing_time,ttft_ms=before+times["first_ms"],agent_ms=elapsed,
                     dynamic_tools=prompt.dynamic_tools,order=list(menu.order),leaf=menu.leaf,focus=focus,kind=kind,
                     output_hash=sha_request(text),action=name)
        return name,args,stats
