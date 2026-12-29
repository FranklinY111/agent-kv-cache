"""Exact history caching on one llama.cpp model. No relabeling of nonmatching KV."""
from __future__ import annotations
from time import perf_counter as clock
from dataclasses import dataclass
from itertools import count
import copy
import ctypes as ct
import hashlib
import os

import numpy as np

from orchestrate_layout import inventory  # also resolves the project's local tokenizer
from latent_native import Native,bind,P,B,I,F,U,ContextParams
from latent_shared import Executor, SamplerParams
from latent_embed import encode,tokenizer


def lcp(x,y):
    return next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))


def trim_runs(runs,n):
    """Disjoint monotonically allocated KV-cell ID intervals for one sequence."""
    out=[]
    for start,end in runs:
        if n<=0:break
        out.append((start,min(start+n,end)))
        n-=end-start
    if n>0: raise ValueError("Missing source cells")
    return out


def occupied(runs):
    total=end=0
    for a,b in sorted(runs):
        total+=max(0,b-max(a,end))
        end=max(end,b)
    return total


class Capacity(ValueError):
    pass


@dataclass
class Entry:
    key:tuple
    tokens:tuple
    static:int
    cells:list
    time:int


class Book:
    """Absolute-position, exact prefix reuse. Use on its own for schedule simulation."""
    def __init__(self,capacity,slots=4,mode="branch"):
        assert mode in ("branch","append","static","cold")
        self.mode=mode
        self.cap=capacity
        self.slots=slots if mode=="branch" else 1
        self.reset()

    def reset(self):
        self.entries={}
        self.cursor=0
        self.step=0
        self.prev=None

    def place(self,key,ids,static,commit,reserve):
        assert 0<static<=commit<len(ids)
        if len(ids)+reserve>self.cap:
            raise Capacity("Single request exceeds KV capacity")
        self.step+=1
        entries=self.entries
        empty=Entry((),(),0,[],0)
        match={j:lcp(r.tokens,ids) for j,r in entries.items()}
        src=max(match,key=lambda j:(match[j],entries[j].time),default=None)
        n=match.get(src,0)
        # A new private suffix must be evaluated to obtain the current logits.
        if n>=len(ids):n=len(ids)-1
        if self.mode=="cold":n=0
        old=entries.get(src,empty)
        base=trim_runs(old.cells,n)
        drop=[]
        dst=next((i for i,v in entries.items() if v.key==key),None)
        if dst is None:
            dst=next((i for i in range(self.slots) if i not in entries),None)
        if dst is None:
            dst=min(entries,key=lambda i:(i==src,entries[i].time))
        others={j:r for j,r in entries.items() if j!=dst}
        while True:
            need=occupied([cell for r in others.values() for cell in r.cells]+base)+len(ids)-n+reserve
            if need<=self.cap:break
            # Fork first, then it is safe to evict even the original source.
            victim=min(others,key=lambda j:others[j].time)
            others.pop(victim)
            drop.append(victim)
        keep=0 if self.mode=="cold" else static if self.mode=="static" else commit
        if keep>n:
            base.append((self.cursor,self.cursor+keep-n))
            self.cursor+=keep-n
        else:
            base=trim_runs(base,keep)
        remaining=occupied([cell for r in others.values() for cell in r.cells]+base)
        sources=tuple(ids[:keep])
        others[dst]=Entry(key,sources,static,base,self.step)
        reentry=bool(n>static and self.prev is not None and self.prev!=key)
        self.prev=key
        self.entries=others
        return dict(src=src,dst=dst,drop=drop,peak=need,stored=remaining,
                    total=len(ids),static=static,history=commit-static,temporary=len(ids)-commit,
                    match=n,static_hit=min(n,static),history_hit=max(0,min(n,commit)-static),
                    fresh=len(ids)-n,fresh_static=max(0,static-n),after=keep,
                    fork=src!=dst and n>0,reentry=reentry)


def context_like(owner,capacity,slots):
    c=copy.copy(owner)
    cp=ContextParams.from_buffer_copy(owner.params)
    cp.ctx=capacity
    cp.unified=True
    cp.seqs=slots
    cp.perseq=capacity
    c.capacity=capacity
    c.seqs=slots
    c.params=cp
    return c


class Candidate(ct.Structure):
    _fields_=[("id",I),("logit",F),("prob",F)]

class Choices(ct.Structure):
    _fields_=[("data",ct.POINTER(Candidate)),("size",ct.c_size_t),
              ("selected",ct.c_int64),("sorted",B)]

class Worker(Executor):
    def __init__(self,owner,capacity=16384,slots=4):
        super().__init__(context_like(owner,capacity,slots))
        self.cp=bind(self.lib,"llama_memory_seq_cp",None,P,I,I,I,I)
        self.get_min=bind(self.lib,"llama_memory_seq_pos_min",I,P,I)
        self.sizes=[bind(self.lib,"llama_"+field,U,P)(self.ctx)
                    for field in ("n_ctx","n_ctx_seq","n_seq_max")]
        if self.sizes!=[capacity,capacity,slots]:
            raise ValueError(f"Unexpected native sizes {self.sizes}")
        self.temp=bind(self.lib,"llama_sampler_init_temp",P,F)
        self.top_p=bind(self.lib,"llama_sampler_init_top_p",P,F,ct.c_size_t)
        self.dist_sampler=bind(self.lib,"llama_sampler_init_dist",P,U)
        self.n_vocab=bind(self.lib,"llama_vocab_n_tokens",I,P)(self.vocab)
        self.logits=bind(self.lib,"llama_get_logits_ith",ct.POINTER(F),P,I)
        self.apply=bind(self.lib,"llama_sampler_apply",None,P,ct.POINTER(Choices))
        self.accept=bind(self.lib,"llama_sampler_accept",None,P,I)
        self.quick=True
        self.verify=False
        self.reset()

    def reset(self,mode="append"):
        self.begin()
        self.book=Book(self.capacity,self.seqs,mode)

    def cut(self,j,n):
        if not self.rm(self.memory,j,n,-1):
            raise RuntimeError("llama.cpp refused trim")
        self.check_pos(j,n)

    def check_pos(self,j,n):
        if self.last(self.memory,j)!=n-1 or (n and self.get_min(self.memory,j)!=0):
            raise RuntimeError(f"Unverified sequence extent {j} at {n}, got {self.last(self.memory,j)}")

    def issue(self,j,tokens):
        if not tokens:return
        for i in range(0,len(tokens),self.limit):
            part=tokens[i:i+self.limit]
            self.push(part,[len(part)-1],seq=np.full(len(part),j,dtype=np.int32),read_vectors=False)
        self.sync(self.ctx)

    def _sampler(self,grammar,temp,seed):
        chain=self.chain(SamplerParams(True))
        if grammar:
            parser=self.parse(self.vocab,grammar.encode(),b"root")
            if not parser:
                self.release(chain)
                raise ValueError("Grammar not accepted")
            self.add(chain,parser)
        if temp>0:
            self.add(chain,self.top_p(.9,1))
            self.add(chain,self.temp(temp))
            self.add(chain,self.dist_sampler(seed))
        else:
            self.add(chain,self.greedy())
        return chain

    def constrained(self,sampler):
        # The chain contains only a grammar mask and greedy. If the raw argmax
        # is legal, it is the masked argmax too. A rejected token NEVER reaches
        # accept(). If illegal, keep ALL logits incl. ties for the native fallback.
        ptr=self.logits(self.ctx,-1)
        if not ptr:raise ValueError("No logits")
        arr=np.ctypeslib.as_array(ptr,shape=(self.n_vocab,))
        best=int(arr.argmax())
        proposal=Candidate(best,float(arr[best]),0.)
        choice=Choices(ct.pointer(proposal),1,-1,False)
        self.apply(sampler,ct.byref(choice))
        if proposal.logit==float("-inf"):
            return int(self.sample(sampler,self.ctx,-1)),False
        if not np.isfinite(proposal.logit) or choice.selected!=0:raise ValueError("Invalid choice")
        if self.verify:
            actual=int(self.sample(sampler,self.ctx,-1))
            if actual!=best:raise AssertionError((actual,best))
        else:
            self.accept(sampler,best)
        return best,True

    def generate(self,key,ids,static,commit,grammar=None,limit=256,temp=0.,seed=42):
        """Prompt = [stable catalog, committed dialogue, transient instruction].
        Discard pending generations. The caller appends only the accepted action/receipt.
        """
        t0=clock()
        s=self.book.place(key,ids,static,commit,limit+32)
        a,j,n=s["src"],s["dst"],s["match"]
        if a==j:
            self.cut(j,n)
        else:
            self.cut(j,0)
            if n:
                self.cp(self.memory,a,j,0,n)
                self.check_pos(j,n)
        for k in s["drop"]:self.cut(k,0)
        self.used=n
        t1=clock()
        self.issue(j,ids[n:])
        self.check_pos(j,len(ids))
        t2=clock()
        sampler=self._sampler(grammar,temp,seed)
        out=[]
        quick=0
        first=None
        try:
            for i in range(limit):
                if self.quick and grammar and temp==0.:
                    t,ok=self.constrained(sampler)
                    quick+=ok
                else:
                    t=int(self.sample(sampler,self.ctx,-1))
                if t<0:raise RuntimeError("Invalid sample")
                if self.eog(self.vocab,t):break
                out.append(t)
                if first is None:first=clock()
                self.issue(j,[t])
        finally:
            self.release(sampler)
        generated=clock()
        self.cut(j,s["after"])
        self.used=s["after"]
        for k in range(self.seqs):
            self.check_pos(k,len(self.book.entries[k].tokens) if k in self.book.entries else 0)
        text=tokenizer().decode(out,skip_special_tokens=False)
        end=clock()
        s.update(cache_ms=1000*(t1-t0),prefill_ms=1000*(t2-t1),
                 first_ms=1000*((first or generated)-t0),empty=first is None,
                 decode_ms=1000*(generated-t2),post_ms=1000*(end-generated),
                 infer_ms=1000*(end-t0),generated=len(out),quick=quick,exhausted=len(out)==limit,
                 input_hash=hashlib.sha256(np.asarray(ids,dtype="<i4").tobytes()).hexdigest())
        return text,s


def smoke():
    with Native(ctx=8192) as owner,Worker(owner,16384,4) as w,Worker(owner,8192,1) as customer:
        print("native",owner.dim,w.sizes,customer.sizes,flush=True)
        w.reset("branch")
        for i,k in enumerate("ABACDEBA"):
            p=encode("<|im_start|>system\n"+"Shared policy text.\n"*48+"Tool "+k+"<|im_end|>\n")
            h=encode("<|im_start|>user\nWhich letter is available?\n"*(i+1))
            q=encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            text,s=w.generate((k,),p+h+q,len(p),len(p+h),'root ::= "A" | "B" | "C" | "D" | "E"',4)
            print(i,k,text,s["fresh"],s["match"],s["history_hit"],s["fork"],s["reentry"],s["stored"],flush=True)
            if i==2:assert s["history_hit"]>0 and s["reentry"]
        c=encode("<|im_start|>system\nYou are a customer.<|im_end|>\n")
        h=encode("<|im_start|>user\nHello, how may I help you?<|im_end|>\n")
        q=encode("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        print(customer.generate(("user",),c+h+q,len(c),len(c+h),limit=24,temp=.5)[0],flush=True)


if __name__=="__main__":smoke()
