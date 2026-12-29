"""Additional matched selectors and first-use tool registration. No reference data access."""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter as clock
from functools import lru_cache
import numpy as np
import torch
from scipy.special import softmax

from integrated_plan import Menu,Decision,ROOT,OUT
from integrated_ledger import Ledger,LEDGERS,LedgerSpec
from integrated_agent import (Spec,ARMS,Agent,ProbeState,Context,assemble,ms,sha_request,parse,grammar_for,
                              as_message,GEN,Native,Worker)
from integrated_history import (documents,Transcript,PREAMBLE,TOOLS,CLOSE,msg,encode,ASSIST,suffix,MAX_STATIC)
from latent_infer import lexical,matrix,prefix
from data import dump

EXTRAS={
    "generated":Spec(menu="owner",gate="name",focus=False),
    "generated3":Spec(menu="top3",gate="names",focus=False),
    "lexical":Spec(menu="owner",gate="text",focus=False),
    "lexical3":Spec(menu="top3",gate="text",focus=False),
    "hidden":Spec(menu="owner",gate="hidden",focus=False),
    "fusion":Spec(menu="owner",focus=False),
    "fusion3":Spec(menu="top3",focus=False),
    "direct":Spec(menu="prototype",gate="hidden",focus=False),
    "policy":Spec(layout="sections"),
    "fullfocus":Spec(menu="full",kv="append"),
    "widehard":Spec(menu="expanded",gate="hard"),
    "hardonce":LedgerSpec(gate="hard",hist="once"),
    "unionhard":LedgerSpec(gate="hard",union=True),
    "ledger3hard":LedgerSpec(menu="top3",gate="hard"),
    "ledgerwidehard":LedgerSpec(menu="expanded",gate="hard"),
}
SPECS={**ARMS,**LEDGERS,**EXTRAS}
OFFLINE_ONLY={k for k,s in SPECS.items() if s.gate in ("name","names") or s.layout=="sections"}

@lru_cache(maxsize=4)
def planning_template(domain,k):
    policy,names,schemas=documents(domain)
    from json import loads
    lines=[n+" | "+loads(s)["function"].get("description","") for n,s in zip(names,schemas)]
    task=("Pick the one function most appropriate for the next call. Output only the function name." if k==1 else
          "Pick three distinct candidate functions for the next call. Output only three comma-separated names.")
    root=tuple(encode(msg("system","You coordinate customer support specialists. "+task+"\n\n"
                       +policy+"\n\nFunctions:\n"+"\n".join(lines))))
    tail=tuple(encode(msg("system","A tool call is required now. "+task)+ASSIST))
    grammar=('root ::= ' + ('name' if k==1 else 'name "," name "," name')+
             '\nname ::= ' + " | ".join(dump(n) for n in names))
    assert len(root)+len(tail)<=MAX_STATIC
    return root,tail,grammar

def generated_menu(planner,r,tr,k):
    root,tail,grammar=planning_template(r.domain,k)
    hist,_=tr.view()
    text,row=planner.generate(("planning",k),root+hist+tail,len(root),len(root)+len(hist),grammar,limit=96)
    raw=text.strip().split(",")
    ids=list(dict.fromkeys(r.names.index(n) for n in raw if n in r.names))
    if len(raw)!=k or not ids or any(n not in r.names for n in raw):
        raise RuntimeError(f"Malformed generated selection: {raw}")
    audit=dict(plan_generated=row["generated"],plan_fresh=row["fresh"],plan_total=row["total"],
               plan_ms=row['infer_ms'],plan_first=row["first_ms"],plan_hash=row["input_hash"],
               plan_duplicates=len(raw)-len(ids),top=ids[0])
    if k==1:return owner(r,ids[0]),audit
    return Menu(tuple(sorted(ids))),audit

def owner(r,top):
    a=r.owned["balanced"][top]
    return Menu(tuple(r.banks["balanced"]["orders"][a]),a)

class Hidden:
    """Isolate the query and clause path. Skip lexical features and set calibration."""
    def __init__(self,r):
        self.r=r

    @torch.inference_mode()
    def step(self,h,past):
        route=self.r.router
        net=route.net
        x=torch.as_tensor(h,dtype=torch.float32).reshape(1,-1)
        tool,mode,clause=net(x,route.keys)
        q=torch.nn.functional.normalize(net.query(((x-net.mean)/net.scale).clamp(-6,6)))
        qp=torch.nn.functional.normalize(q+.25*(clause.softmax(-1)@route.keys[1]))
        proto=int(np.argmax(self.r.proto@qp.numpy()[0]))
        top=int(tool[0].argmax())
        return Decision(tuple(tool[0].tolist()),top,float(mode[0].softmax(-1)[1]),False,(top,),proto)


@lru_cache(maxsize=256)
def scoped_policy(r,order):
    """Retain whole source sections for proposal diagnostics. Not authorized for writes."""
    comp=r.router.compiler
    pack=comp.pack
    weight=r.router.link[list(order)].mean(0)@comp.membership
    if weight.sum()>0:
        rank=np.argsort(-weight,kind="stable")
        pos=np.searchsorted(np.cumsum(weight[rank]),.85*weight.sum())+1
        keep=sorted(rank[:pos].tolist())
    else:keep=list(comp.all)
    selected=sorted(list(pack["core"])+sum((comp.units[i] for i in keep),[]))
    policy="".join(pack["texts"][j] for j in selected).strip()
    original,names,schemas=documents(r.domain)
    assert "".join(pack["texts"]).strip()==original
    header=tuple(encode("<|im_start|>system\n"+PREAMBLE+policy+TOOLS+"\n".join(schemas[i] for i in order)+CLOSE))
    return header,dict(sections=keep,section_count=len(comp.units),policy_tokens=len(encode(policy)),
                       whole_policy_tokens=len(encode(original)))

class Additional(Agent):
    def __init__(self,base,worker,r,spec,planner=None,verify=False):
        self.s=spec
        self.worker=worker
        self.worker.reset(spec.kv)
        self.r=r
        self.planner=planner
        self.ledger=Ledger(r.domain,verify) if self.s.layout=="ledger" else None
        self.probe=None
        if spec.gate in ("soft","hard","hidden"):
            self.probe=ProbeState(base,Hidden(r) if spec.gate=="hidden" else r,verify)
        if spec.gate in ("name","names"):
            if planner is None:raise ValueError("Missing planner worker")
            planner.reset("append")
        self.tr=Transcript()
        self.prev=Menu()
        self.incoming=[]

    def act(self,known=False,limit=GEN,route_only=False):
        start=clock()
        for m in self.incoming:self.tr.add(m)
        self.incoming.clear()
        elapsed=ms(start)
        spec=self.s
        if self.probe is None:d,stats=None,{}
        else:d,stats=self.probe.infer(self.tr.visible)
        if route_only:
            return None,None,dict(stats,ingest_ms=elapsed,agent_ms=ms(start))
        if not known and (spec.gate in ("name","names") or spec.layout=="sections"):
            raise ValueError("A proposal-only condition cannot run live")
        if spec.gate in ("name","names"):
            menu,audit=generated_menu(self.planner,self.r,self.tr,1 if spec.gate=="name" else 3)
            stats.update(audit)
        else:
            if spec.gate=="text":
                p=lexical(matrix([prefix(self.tr.visible).features()]),self.r.router.lexical)[0]
                top=int(p.argmax())
                d=Decision(tuple(np.log(p.clip(min=1.e-30)).tolist()),top,0.,False,(top,),-1)
                stats.update(top=top)
            menu=owner(self.r,d.top) if spec.menu=="owner" else self.r.choose(spec.menu,d,self.prev)
        kind="call" if known else "both"
        focus=None
        if spec.gate=="hard" and not known:
            kind="call" if d.call>=.5 else "chat"
            if kind=="chat" and self.prev.order:menu=self.prev
        if spec.focus and d and (known or d.call>=.5) and d.focus and d.top in menu.order:
            focus=self.r.names[d.top]
        self.prev=menu
        route=ms(start)-elapsed
        active=menu.order
        request=None
        if self.ledger:
            request=self.ledger.next(self.tr,spec,menu,focus,known)
            prompt=request.context
            active=request.active
            stats.update(active=list(active),shown=list(request.shown),activated=list(request.new))
        elif spec.layout=="sections":
            header,details=scoped_policy(self.r,menu.order)
            stats.update(details)
            history,meta=self.tr.view(spec.hist)
            prompt=Context(menu.order,header+history+suffix(focus,known),len(header),len(header)+len(history),0,meta)
        else:
            prompt=assemble(self.r.domain,self.tr,spec,menu,focus,known)
        names=tuple(self.r.names[x] for x in active)
        grammar=grammar_for(names,kind)
        before=ms(start)
        text,s=self.worker.generate(*prompt.args(),grammar,limit)
        if request:request.annotate(s)
        name,args=parse(text)
        if name not in names and name!="respond":name,args=None,None
        if name=="respond" and kind=="call":name,args=None,None
        if s["exhausted"] and name!="respond":name,args=None,None
        total=ms(start)
        stats.update(s,**prompt.history,ingest_ms=elapsed,route_ms=route,render_ms=before-elapsed-route,
                     ttft_ms=before+s["first_ms"],agent_ms=total,dynamic_tools=prompt.dynamic_tools,
                     order=list(menu.order),leaf=menu.leaf,focus=focus,kind=kind,
                     output_hash=sha_request(text),action=name)
        return name,args,stats

def strategy(base,w,r,tag,planner=None,verify=False):
    if tag in ARMS:return Agent(base,w,r,ARMS[tag],verify)
    return Additional(base,w,r,SPECS[tag],planner,verify)
