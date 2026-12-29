"""Frozen Qwen features -> user-disjoint query/document probes; no generative routing."""
import argparse
from itertools import combinations
from time import perf_counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from orchestrate_data import read, write, DOMAINS
from latent_native import ROOT
from data import sha

WIDTH=96
EPOCHS=10
SEED=42


def load_docs(domain,device="cpu"):
    path=ROOT/domain
    catalog=ROOT/"policy"/(domain+".json")
    if sha(catalog)!=read(path/"doc_source.json")["source"]:
        raise ValueError(f"Stale documents for {domain}")
    raw=read(catalog)
    def get(kind):
        z=torch.as_tensor(np.load(path/(kind+".npy")),device=device,dtype=torch.float32)
        return F.normalize(z-z.mean(0),dim=1)*z.shape[1]**.5
    return get("tools"),get("policy"),raw


def dataset(domain,device):
    with np.load(ROOT.parent/"scoped"/domain/"steps.npz") as f:
        data=dict(f)
    t,p,raw=load_docs(domain,device)
    assert raw["names"]==data["names"].tolist()
    w=torch.tensor(raw["weak"],device=device,dtype=torch.float32)
    w=torch.where(w.std(dim=1,keepdim=True)>0,F.normalize(w,p=1,dim=1),0.)
    x=torch.as_tensor(np.load(ROOT/domain/"hidden.npy"),device=device,dtype=torch.float32)
    y=torch.as_tensor(data["y"],device=device,dtype=torch.long)
    assert x.shape==(len(y),t.shape[1]) and w.shape==(len(t),len(p))
    return data,(x,y,t,p,w)


class Probe(nn.Module):
    def __init__(self,dim=2048):
        super().__init__()
        self.register_buffer("mean",torch.zeros(dim))
        self.register_buffer("scale",torch.ones(dim))
        self.query=nn.Linear(dim,WIDTH)
        self.key=nn.Linear(dim,WIDTH,bias=False)
        self.mode=nn.Linear(WIDTH,2)
        self.noise=nn.Dropout(.20)

    def keys(self,t,p):
        return F.normalize(self.key(t)),F.normalize(self.key(p))

    def forward(self,x,keys):
        tools,policy=keys
        hidden=self.query(self.noise(((x-self.mean)/self.scale).clamp(-6,6)))
        mode=self.mode(F.gelu(hidden))
        query=F.normalize(hidden)
        clauses=10.*(query@policy.T)
        state=F.normalize(query+.25*(clauses.softmax(-1)@policy))
        logits=12.*(state@tools.T)
        return logits,mode,clauses

    @staticmethod
    def edges(keys):
        return 10.*(keys[0]@keys[1].T)


def weak_loss(scores,targets):
    return -(F.log_softmax(scores,-1)*targets).sum(-1).mean()


def fit(batch,idx,seed):
    x,y,t,p,w=batch
    torch.manual_seed(seed)
    rows=torch.as_tensor(idx,device=x.device)
    net=Probe(x.shape[1]).to(x.device)
    sd,mean=torch.std_mean(x[rows],dim=0)
    net.mean.copy_(mean)
    net.scale.copy_(sd.clamp_min(1e-4))
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    # Ignore noncalls in the two conditional losses; no gold labels as inputs.
    for epoch in range(EPOCHS):
        for ids in rows[torch.randperm(len(rows),device=x.device)].split(512):
            keys=net.keys(t,p)
            logits,mode,cp=net(x[ids],keys)
            yi=y[ids]
            call=yi.ge(0)
            ce=F.cross_entropy(logits,yi,ignore_index=-1,reduction="sum")/call.sum().clamp_min(1)
            aux=weak_loss(cp,w[yi.clamp_min(0)]*call[:,None])
            loss=ce+F.cross_entropy(mode,call.long())+.25*aux+.15*weak_loss(net.edges(keys),w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


def load_probe(domain,f,device="cpu"):
    net=Probe()
    net.load_state_dict(torch.load(ROOT/domain/f"model{f}.pt",map_location="cpu",weights_only=True))
    return net.eval().to(device)


@torch.inference_mode()
def predict(net,batch,train=None):
    x,y,t,p,_=batch
    keys=net.keys(t,p)
    tool,mode,hp=net(x,keys)
    out=dict(tool=tool.cpu().numpy(),mode=mode.cpu().numpy(),hpolicy=hp.cpu().numpy())
    if train is not None:
        # Document-only prior on never observed tools. Otherwise estimate
        # E[p(clause | state) | demonstrated call=k] using training rows only.
        ids=torch.as_tensor(train,device=x.device)
        label=y[ids]
        m=F.one_hot(label+1,len(t)+1)[:,1:].float()
        totals=m.sum(0)[:,None]
        link=(m.T@hp[ids].softmax(-1))/totals.clamp_min(1.)
        out["link"]=torch.where(totals>0,link,net.edges(keys).softmax(-1)).cpu().numpy()
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def split(data,f):
    k=data["fold"]
    idx=[np.flatnonzero(m) for m in (~np.isin(k,[f,(f+1)%5]),k==(f+1)%5,k==f)]
    users=[set(data["user"][i]) for i in idx]
    assert sum(map(len,idx))==len(k) and all(a.isdisjoint(b) for a,b in combinations(users,2))
    return idx


def scores(y,logits,mode=None):
    known=y>=0
    correct=logits.argmax(1)==y
    hit3=(np.argsort(-logits,axis=1,kind="stable")[:,:3]==y[:,None]).any(1)
    out=dict(n=len(y),calls=int(known.sum()),top1=float(correct[known].mean()),top3=float(hit3[known].mean()),
             hits1=int(correct.sum()),hits3=int(hit3.sum()))
    if mode is not None:
        call=mode.argmax(1)==1
        out.update(mode=float((call==known).mean()),false_call=float(call[~known].mean()),
                   recall_call=float(call[known].mean()),correct_call_recall=float((call & correct)[known].mean()),
                   joint=float(np.mean((call & correct) | (~known & ~call))))
    return out


def train(domain,device):
    start=perf_counter()
    data,batch=dataset(domain,device)
    path=ROOT/domain
    cache={}
    for f in range(5):
        train,cal,test=split(data,f)
        folds=set(data["fold"][train].tolist())
        net=fit(batch,train,SEED+f)
        out=predict(net,batch,train)
        torch.save({k:v.cpu() for k,v in net.state_dict().items()},path/f"model{f}.pt")
        oof=np.zeros_like(out["tool"])
        for g in sorted(folds):
            pair=tuple(sorted(folds-{g}))
            if pair not in cache:
                rows=np.flatnonzero(np.isin(data["fold"],pair))
                other=fit(batch,rows,SEED+10+pair[0]*5+pair[1])
                cache[pair]=predict(other,batch)["tool"]
            val=data["fold"]==g
            oof[val]=cache[pair][val]
        np.savez(path/f"fold{f}.npz",train=train,cal=cal,test=test,oof_tool=oof,**out)
        print(domain,f,len(train),len(cal),len(test),round(perf_counter()-start,2),flush=True)
    write(path/"fit.json",dict(device=device,torch=str(torch.__version__),epochs=EPOCHS,seed=SEED,
          parameters=sum(v.numel() for v in net.parameters()),seconds=perf_counter()-start,inner_fits=len(cache)))


@torch.inference_mode()
def summarize(device):
    report={}
    car=[]
    ct,cp,_=load_docs("car",device)
    for d in DOMAINS:
        data,batch=dataset(d,device)
        y=data["y"]
        logits=np.zeros((len(y),len(data["names"])),np.float32)
        mode=np.zeros((len(y),2),np.float32)
        lexical=np.zeros_like(logits)
        transfer=[]
        source=next(x for x in DOMAINS if x!=d)
        for f in range(5):
            a,b,i=split(data,f)
            with np.load(ROOT/d/f"fold{f}.npz") as z:
                assert all(np.array_equal(z[k],v) for k,v in zip(("train","cal","test"),(a,b,i)))
                logits[i]=z["tool"][i]
                mode[i]=z["mode"][i]
            with np.load(ROOT.parent/"scoped"/d/f"fold{f}.npz") as z:
                assert np.array_equal(np.sort(z["test"]),i[y[i]>=0])
                lexical[z["test"]]=z["q"]
            net=load_probe(source,f,device)
            transfer.append(predict(net,batch))
            car.append(net.edges(net.keys(ct,cp)).softmax(-1).cpu().numpy())
        unseen=[np.mean([z[k] for z in transfer],axis=0) for k in ("tool","mode")]
        ix=np.array([r["index"] for r in read(ROOT.parent/"scoped"/"probe"/"sample.json") if r["domain"]==d])
        report[d]=dict(fit=read(ROOT/d/"fit.json"),held=scores(y,logits,mode),hash_known=scores(y,lexical),
            transfer_from=source,transfer=scores(y,*unseen),probe=scores(y[ix],logits[ix]),
            probe_hash=scores(y[ix],lexical[ix]))
        print(d,report[d],flush=True)
    np.save(ROOT/"car"/"link.npy",np.mean(car,axis=0))
    write(ROOT/"train.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--domains",nargs="+",choices=DOMAINS,default=["airline","retail"])
    parser.add_argument("--summarize",action="store_true",help="Reuse both completed cross-fits")
    args=parser.parse_args()
    torch.set_num_threads(3)
    if not args.summarize:
        for d in args.domains:
            train(d,args.device)
    if args.summarize or len(set(args.domains))==len(DOMAINS):
        summarize(args.device)
