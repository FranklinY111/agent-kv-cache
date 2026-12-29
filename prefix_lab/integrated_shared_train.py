"""Re-fit the project's original two-tower loss on executor boundary positions only."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
from time import perf_counter as clock
import argparse
import torch
import numpy as np
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
from integrated_shared import SHARED,FAMILIES
from integrated_shared_embed import load_x,address,chunks,source
from integrated_plan import DOMAINS,Decision,ROOT,routing
from latent_train import Probe,fit,predict,split,dataset,load_docs,SEED,EPOCHS
from latent_infer import lexical,prefix,matrix
from latent_subagent import build_subagent_prototypes
from orchestrate_data import Dataset
from data import sha,write

def directory(d,family):return SHARED/"heads"/family/d

def combine(h,x,y):
    """Convex calibration with nonnegative weights. Calibration users only."""
    X=np.stack([h,x],axis=-1).astype(float)
    def both(beta):
        z=X@beta
        loss=logsumexp(z,axis=-1)-z[np.arange(len(y)),y]
        p=softmax(z,axis=-1)
        p[np.arange(len(y)),y]-=1
        grad=np.einsum("ij,ijk->k",p,X)/len(y)
        return loss.mean()+.0005*(beta@beta),grad+.001*beta
    opt=minimize(both,np.array([.5,.5]),jac=True,method="L-BFGS-B",bounds=[(0.,3.),(0.,3.)])
    if not opt.success:raise RuntimeError(opt.message)
    return opt.x

def train(d,family):
    start=clock()
    records=Dataset(d)
    data,batch=dataset(d,"cpu")
    x=load_x(d,family)
    batch=(torch.from_numpy(x),*batch[1:])
    assert np.array_equal(records.y,data["y"]) and np.array_equal(records.fold,data["fold"])
    path=directory(d,family)
    path.mkdir(parents=True,exist_ok=True)
    labels=data["y"]
    n=len(labels)
    hidden=np.empty((n,len(records.names)),dtype=np.float32)
    blended=np.empty(hidden.shape,dtype=np.float64)
    modes=np.empty((n,2),dtype=np.float32)
    cal=[]
    coverage=np.zeros(n,dtype=np.int8)
    for f in range(5):
        tr,ca,te=split(data,f)
        assert not set(data["user"][te])&set(data["user"][np.r_[tr,ca]])
        r=routing(d,f)
        net=fit(batch,tr,SEED+f)
        values=predict(net,batch)
        z=values['tool']
        lex=np.log(lexical(records.x,r.router.lexical).clip(min=1.e-30))
        mask=ca[labels[ca]>=0]
        weights=combine(z[mask],lex[mask],labels[mask])
        hidden[te]=z[te]
        blended[te]=weights[0]*z[te].astype(float)+weights[1]*lex[te]
        modes[te]=values["mode"][te]
        coverage[te]+=1
        out=path/f"model{f}.pt"
        state={k:v.detach().cpu() for k,v in net.state_dict().items()}
        if out.exists():
            existing=torch.load(out,weights_only=True,map_location="cpu")
            for k in state:torch.testing.assert_close(state[k],existing[k],atol=1e-6,rtol=1e-5)
        else:
            tmp=out.with_suffix(".partial")
            torch.save(state,tmp)
            tmp.replace(out)
        cal.append(dict(fold=f,n_train=len(tr),n_cal=len(ca),n_test=len(te),weights=weights.tolist(),
                        train_users=len(np.unique(data["user"][tr])),cal_users=len(np.unique(data["user"][ca])),
                        test_users=len(np.unique(data["user"][te])),model=sha(out)))
        print(family,d,f,weights,len(te),round(clock()-start),flush=True)
    assert coverage.min()==coverage.max()==1
    calls=labels>=0
    def score(logits):
        pred=np.argsort(-logits[calls],axis=1,kind="stable")
        hits=pred==labels[calls,None]
        return dict(top1=int(hits[:,0].sum()),top3=int(hits[:,:3].sum()))
    archive=path/"oof.npz"
    if archive.exists():
        with np.load(archive) as old:
            for k,v in (("hidden",hidden),("fused",blended),("modes",modes)):
                np.testing.assert_allclose(old[k],v,atol=1e-5,rtol=1e-5)
    else:np.savez_compressed(archive,hidden=hidden,fused=blended,modes=modes)
    mode=modes.argmax(1)==1
    totals=dict(n=n,calls=int(calls.sum()),hidden=score(hidden),fusion=score(blended),
          mode_hits=int((mode==calls).sum()),recall_hits=int((mode&calls).sum()),false_calls=int((mode&~calls).sum()))
    info=dict(domain=d,family=family,seed=SEED,epochs=EPOCHS,training="prior observed tool schemas only",
              caution="register uses predictive first activation at serving time. These OOF logits are diagnostic.",
              feature_contract=sha(source(d,family)/"plan.json"),inputs={str(j):sha(address(d,family,j)) for j,_ in chunks(d)},
              output=sha(archive),folds=cal,totals=totals,
              code={k:sha(Path(__file__).with_name(k+".py")) for k in ("latent_train","integrated_shared_train")})
    write(path/"summary.json",info)
    print(d,family,totals,round(clock()-start,2),flush=True)

class Trained:
    def __init__(self,d,f,family):
        import json
        path=directory(d,family)
        info=json.loads((path/"summary.json").read_bytes())
        assert info["domain"]==d and info["family"]==family
        record=info["folds"][f]
        file=path/f"model{f}.pt"
        assert record["fold"]==f and sha(file)==record["model"]
        self.r=routing(d,f)
        self.beta=record["weights"]
        self.net=Probe()
        self.net.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
        self.net.eval()
        with torch.no_grad():
            t,p,raw=load_docs(d)
            self.keys=self.net.keys(t,p)
        a=self.r.banks["balanced"]
        self.prototypes=build_subagent_prototypes(self.keys[0].numpy(),a["cores"],a["orders"])[0]

    @torch.inference_mode()
    def decision(self,state,past,model="fusion"):
        x=torch.as_tensor(state,dtype=torch.float32).reshape(1,-1)
        z,mode,clause=self.net(x,self.keys)
        raw=z.numpy()[0].astype(float)
        if model=="fusion":
            y=lexical(matrix([prefix(past).features()]),self.r.router.lexical)[0]
            raw=self.beta[0]*raw+self.beta[1]*np.log(y.clip(min=1e-30))
        elif model!="hidden":raise ValueError(model)
        q=torch.nn.functional.normalize(self.net.query(((x-self.net.mean)/self.net.scale).clamp(-6,6)))
        qp=torch.nn.functional.normalize(q+.25*(clause.softmax(-1)@self.keys[1]))
        proto=int(np.argmax(self.prototypes@qp.numpy()[0]))
        top=int(np.argmax(raw))
        conf=bool(softmax(raw)[top]>=.8)
        return Decision(tuple(raw.tolist()),top,float(mode.softmax(1)[0,1]),conf,(top,),proto)

@lru_cache(maxsize=30)
def learned(d,f,family):
    return Trained(d,f,family)

if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--families",nargs="+",choices=FAMILIES,default=list(FAMILIES))
    p.add_argument("--domains",nargs="+",default=list(DOMAINS))
    args=p.parse_args()
    for fam in args.families:
        for domain in args.domains:train(domain,fam)
