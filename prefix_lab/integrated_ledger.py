"""Append tool definitions on first activation. Capabilities and cached text have different lifetimes.

Nothing in this module accesses an episode, task ID, reference answer or a benchmark environment.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from functools import lru_cache
from integrated_history import (CAP,RESERVE,HISTORY_CAP,layout,documents,encode,msg,
                                catalog,suffix,Transcript)
from integrated_plan import Menu
from integrated_agent import Context

@dataclass(frozen=True)
class LedgerSpec:
    menu:str="balanced"
    gate:str="soft"
    focus:bool=True
    hist:str="exact"
    union:bool=False
    announce:bool=True
    kv:str="append"
    layout:str="ledger"

LEDGERS={
    "ledger":LedgerSpec(),
    "ledgerhard":LedgerSpec(gate="hard"),
    "union":LedgerSpec(union=True),
    "ledger3":LedgerSpec(menu="top3"),
    "ledgerwide":LedgerSpec(menu="expanded"),
    "ledgerquiet":LedgerSpec(announce=False),
    "ledgeronce":LedgerSpec(hist="once"),
    "ledgerturn":LedgerSpec(hist="turn"),
    "ledgercheck":LedgerSpec(hist="checkpoint"),
    "fullonce":LedgerSpec(menu="full",hist="once",gate="none",focus=False),
    "fullturn":LedgerSpec(menu="full",hist="turn",gate="none",focus=False)
}

@lru_cache(maxsize=4096)
def append_definitions(domain,order):
    if not order:return ()
    _,_,schemas=documents(domain)
    text=("Additional tool definitions:\n<tools>\n"+"\n".join(schemas[t] for t in order)+"\n</tools>")
    return tuple(encode(msg("system",text)))

@lru_cache(maxsize=8192)
def current_scope(domain,order):
    names=documents(domain)[1]
    text="Currently available tools: "+", ".join(names[i] for i in order)+"."
    return tuple(encode(msg("system",text)))


def split_history(tr,mode,budget=HISTORY_CAP):
    """Only the most recent pair (once) or a round suffix (turn) stays transient.

    When there is no compression, commit everything. All shortened results come
    directly from corresponding tool receipts, never from a predicted action.
    """
    if tr.pending is not None:raise ValueError("Uncommitted event")
    if mode not in ("once","turn"):
        history,meta=tr.view(mode,budget)
        return history,(),meta
    es=tr.events
    cut=len(es)
    for i in range(len(es)-1,-1,-1):
        if mode=="once" and i!=len(es)-1:break
        if es[i].round!=es[-1].round:break
        if len(es[i].small)<len(es[i].ids):
            assert i>0 and es[i-1].action and es[i].role=="tool"
            cut=i-1
    changed=sum(e.small!=e.ids for e in es[:cut])
    compact=[replace(e,ids=e.small) if j<cut and e.ids!=e.small else e for j,e in enumerate(es)]
    history,meta=layout(compact,"exact",budget)
    current=sum(len(e.ids) for e in es[cut:])
    meta.update(history_raw=sum(len(e.ids) for e in es),compressed=changed)
    # Window fallback does not assume that the untruncated tail survived.
    if meta["omitted"] or current==0:return history,(),meta
    assert 0<current<len(history)
    return history[:-current],history[-current:],meta


@dataclass(frozen=True)
class Request:
    context:Context
    active:tuple
    shown:tuple
    spans:tuple
    new:tuple
    transient_history:int
    rebased:bool

    def annotate(self,s):
        """Attribute hits by position. Dynamic definition blocks are NOT history tokens."""
        seen=min(s["match"],self.context.commit)
        n=sum(end-start for start,end in self.spans)
        hit=sum(max(0,min(seen,end)-start) for start,end in self.spans)
        actual=self.context.commit-n+self.transient_history
        extra=max(0,s["match"]-self.context.commit)
        s.update(static=n,static_hit=hit,fresh_static=n-hit,
                 history=actual,history_hit=seen-hit+min(extra,self.transient_history),
                 temporary=s["temporary"]-self.transient_history,
                 temporary_hit=max(0,extra-self.transient_history),
                 declared=len(self.shown),added=len(self.new),rebased=self.rebased,
                 transient_history=self.transient_history,
                 incremental_defs=n-self.context.static)
        assert 0<=s["history_hit"]<=actual
        assert s["total"]==n+actual+s["temporary"]
        assert s["fresh"]==s["fresh_static"]+actual-s["history_hit"]+s["temporary"]-s["temporary_hit"]
        return s


class Ledger:
    def __init__(self,domain,verify=False):
        self.domain=domain
        self.shown=()
        self.committed=()
        self.history=()
        self.spans=()
        self.verify=verify

    def next(self,tr,spec,menu,focus,known,view=None):
        history,transient,meta=split_history(tr,spec.hist) if view is None else view
        new=tuple(j for j in menu.order if j not in self.shown)
        shown=self.shown+new
        assert len(shown)==len(set(shown)) and set(menu.order)<=set(shown)
        active=shown if spec.union else menu.order
        note=current_scope(self.domain,active) if spec.announce and len(active)<len(shown) else ()
        tail=transient+note+suffix(focus,known)
        extends=len(history)>=len(self.history) and history[:len(self.history)]==self.history
        rebased=False
        if self.committed and extends:
            payload=self.committed+history[len(self.history):]
            more=append_definitions(self.domain,new)
            spans=self.spans+(((len(payload),len(payload)+len(more)),) if more else ())
            payload+=more
        else:
            payload=()
        if not payload or len(payload)+len(tail)+RESERVE>CAP:
            rebased=bool(self.committed)
            header=catalog(self.domain,shown)
            payload=header+history
            spans=((0,len(header)),)
        if self.verify:
            pos=0
            history_only=[]
            for a,b in spans:
                assert pos<=a<b<=len(payload)
                history_only.extend(payload[pos:a])
                pos=b
            history_only.extend(payload[pos:])
            assert tuple(history_only)==history
            if self.committed and not rebased:
                assert self.committed==payload[:len(self.committed)]
                assert set(self.shown).isdisjoint(new)
        prompts=Context(("ledger",),payload+tail,spans[0][1],len(payload),0,meta)
        request=Request(prompts,active,shown,spans,new,len(transient),rebased)
        self.committed,self.history,self.spans,self.shown=payload,history,spans,shown
        return request
