"""One read-only Qwen model with a dialogue KV and a physically trimmed executor KV."""
import ctypes as ct
import json
from time import perf_counter
import torch
import numpy as np
from latent_native import Native,bind,ContextParams,P,I,B,ROOT
from latent_infer import Router
from latent_embed import trace,encode,tokenizer
from latent_exec import request,decode,BUDGET,REVIEW,canonical
from scoped_probe import history
from latent_policy import lcp
from orchestrate_data import HISTORY,DOMAINS,read,write
from orchestrate_layout import inventory,INPUT


class SamplerParams(ct.Structure):
    _fields_=[("no_perf",B)]


class Executor(Native):
    """Borrows the owner's model. Only this second context is released here."""
    def __init__(self,owner):
        self.lib=lib=owner.lib
        self.model=owner.model
        cp=ContextParams.from_buffer_copy(owner.params)
        cp.embeddings=False
        self.ctx=bind(lib,"llama_init_from_model",P,P,ContextParams)(self.model,cp)
        if not self.ctx:
            raise RuntimeError("Executor context creation failed")
        self.memory=bind(lib,"llama_get_memory",P,P)(self.ctx)
        if self.memory==owner.memory or self.ctx==owner.ctx:
            raise RuntimeError("Need independent KV sequences")
        self.clear,self.decode,self.sync=owner.clear,owner.decode,owner.sync
        self.seqs,self.limit,self.capacity=owner.seqs,owner.limit,owner.capacity
        self.rm=bind(lib,"llama_memory_seq_rm",B,P,I,I,I)
        self.last=bind(lib,"llama_memory_seq_pos_max",I,P,I)
        self.vocab=bind(lib,"llama_model_get_vocab",P,P)(self.model)
        self.eog=bind(lib,"llama_vocab_is_eog",B,P,I)
        self.chain=bind(lib,"llama_sampler_chain_init",P,SamplerParams)
        self.parse=bind(lib,"llama_sampler_init_grammar",P,P,ct.c_char_p,ct.c_char_p)
        self.greedy=bind(lib,"llama_sampler_init_greedy",P)
        self.add=bind(lib,"llama_sampler_chain_add",None,P,P)
        self.sample=bind(lib,"llama_sampler_sample",I,P,P,I)
        self.release=bind(lib,"llama_sampler_free",None,P)
        self.begin()

    def begin(self):
        super().begin()
        self.static=[]

    def trim(self,n):
        self.sync(self.ctx)
        if not 0<=n<=self.used:
            raise ValueError("Bad KV position")
        if n!=self.used and not self.rm(self.memory,0,n,-1):
            raise RuntimeError("Sequence cannot be shortened")
        if self.last(self.memory,0)!=n-1:
            raise RuntimeError("Physical KV boundary failed")
        self.used=n

    def forward(self,tokens):
        for i in range(0,len(tokens),self.limit):
            b=tokens[i:i+self.limit]
            self.push(b,[len(b)-1],read_vectors=False)
        self.sync(self.ctx)

    def propose(self,system,user,grammar):
        static=encode("<|im_start|>system\n"+system+"<|im_end|>\n")
        tail=encode("<|im_start|>user\n"+user+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        if len(static)+len(tail)+BUDGET>self.capacity:
            raise ValueError("Abstain, executor would overflow")
        keep=lcp(static,self.static)
        t0=perf_counter()
        self.trim(keep)
        self.forward(static[keep:]+tail)
        t1=perf_counter()
        g=self.parse(self.vocab,grammar.encode(),b"root")
        if not g:
            raise RuntimeError("Invalid grammar")
        sampler=self.chain(SamplerParams(True))
        self.add(sampler,g)
        self.add(sampler,self.greedy())
        tokens=[]
        try:
            for j in range(BUDGET):
                token=self.sample(sampler,self.ctx,-1)
                if self.eog(self.vocab,token):
                    break
                if token<0:
                    raise RuntimeError("Invalid sampling result")
                tokens.append(token)
                self.forward([token])
        finally:
            self.release(sampler)
            self.trim(len(static))
        self.static=static
        t2=perf_counter()
        return tokenizer().decode(tokens,skip_special_tokens=False),dict(
            static=len(static),retained=keep,added=len(static)-keep,tail=len(tail),generated=len(tokens),
            prefill_ms=(t1-t0)*1e3,executor_ms=(t2-t0)*1e3,after_trim=self.last(self.memory,0)+1)

    def close(self):
        bind(self.lib,"llama_free",None,P)(self.ctx)


def replay(d,owner,worker):
    schemas,policy=inventory(INPUT/d)
    hist=[r["traj"] for p in sorted(HISTORY.glob("*-"+d+".json")) for r in read(p)]
    with np.load(ROOT.parent/"scoped"/d/"steps.npz") as f:
        episodes,folds,y,names=f["episode"],f["fold"],f["y"],f["names"]
    saved=np.load(ROOT/d/"incremental.npy",mmap_mode="r")
    out=[]
    for ep in [0,len(hist)//2]:
        indices=np.flatnonzero(episodes==ep)
        router=Router(d,int(folds[indices[0]]),variant="stream_fusion")
        msgs=hist[ep]
        ids,spots,_=trace(msgs)
        decisions=[j for j,m in enumerate(msgs) if m["role"]=="assistant"]
        owner.begin()
        worker.begin()
        cursor=kept=0
        resident=()
        for idx,j,end in zip(indices,decisions,spots,strict=True):
            past=msgs[:j]
            new=ids[cursor:end+1]
            h=owner.push(new,[len(new)-1])[0]
            cursor=end+1
            if y[idx]<0:
                continue
            plan=router.plan(router.head(h,past),resident,known_call=True)
            resident=tuple(plan["order"])
            context=history(past).rsplit("\n\nWhich available function",1)[0]
            case=dict(common=dict(focus=plan["focus"]),schemas=schemas,policy=policy,context=context,
                      chosen=plan["tools"],best=plan["top_tool"])
            shown,parts=request(case,"gated")
            answer,metrics=worker.propose(*parts)
            assert worker.last(owner.memory,0)==end
            assert metrics["after_trim"]==metrics["static"]
            name,args=decode(answer)
            assert name in [*shown,REVIEW] or len(encode(answer))>=BUDGET
            ref=msgs[j]["tool_calls"][0]["function"]
            target=ref["arguments"]
            if isinstance(target,str):
                target=json.loads(target)
            assert ref["name"]==names[y[idx]]
            ok=name==ref["name"]
            out.append(dict(domain=d,episode=ep,index=int(idx),menu=len(shown),focus=plan["focus"],
                name_match=ok,exact=ok and canonical(args)==canonical(target),review=name==REVIEW,
                router_kv=end+1,hidden_cosine=float(h@saved[idx]/(np.linalg.norm(h)*np.linalg.norm(saved[idx]))),
                execution_authorized=False,**metrics))
            print(d,ep,int(idx),len(shown),metrics["retained"],metrics["static"],metrics["generated"],flush=True)
            kept+=1
            if kept==4:
                break
    return out


if __name__=="__main__":
    torch.set_num_threads(1)
    records=[]
    with Native(ctx=8192,batch=1024,seqs=1) as owner, Executor(owner) as worker:
        assert owner.model==worker.model and owner.memory!=worker.memory
        for domain in DOMAINS:
            records.extend(replay(domain,owner,worker))
    summary=dict(requests=len(records),single_model=True,independent_memory=True,
                 static=sum(r["static"] for r in records),retained=sum(r["retained"] for r in records),
                 added=sum(r["added"] for r in records),exact=sum(r["exact"] for r in records),
                 min_cosine=min(r["hidden_cosine"] for r in records))
    print(summary)
    write(ROOT/"shared.json",dict(summary=summary,rows=records))
