"""Inspect frozen router outputs on held-out histories. No model fitting, LLM decoding or tools."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from latent_train import load_docs, load_probe, ROOT, DOMAINS, read

@torch.inference_mode()
def trace(domain):
    t,p,docs=load_docs(domain)
    base=ROOT/domain
    X=torch.from_numpy(np.load(base/"incremental.npy"))
    with np.load(ROOT.parent/"scoped"/domain/"steps.npz") as z:
        y,fold,names=z["y"],z["fold"],z["names"].tolist()
    assert docs["names"]==names
    g=read(ROOT.parent/"joint"/"delegate"/(domain+".json"))
    agent={tool:a for a,team in g["groups"].items() for tool in team}
    assert set(agent)==set(names)
    ncall=int((y>=0).sum())
    per=np.zeros(len(y),int)
    raw=np.zeros(len(y),int)
    a_mode=np.zeros(len(y),int)
    details={}
    for f in range(5):
        idx=np.flatnonzero(fold==f)
        net=load_probe(domain,f)
        with np.load(base/f"fold{f}.npz") as z:
            assert np.array_equal(idx,z["test"]) and not np.intersect1d(idx,z["train"]).size
        x=X[idx]
        keys=net.keys(t,p)
        K,P=keys
        scores,mode,clauses=net(x,keys)
        q=F.normalize(net.query(((x-net.mean)/net.scale).clamp(-6,6)))
        context=clauses.softmax(-1)@P
        old=12*(q@K.T)
        torch.testing.assert_close(scores,12*(F.normalize(q+.25*context)@K.T))
        per[idx]=scores.argmax(1).numpy()
        raw[idx]=old.argmax(1).numpy()
        a_mode[idx]=mode.argmax(1).numpy()
        for r in g["rows"]:
            i=r["index"]
            if fold[i]!=f: continue
            j=int(np.searchsorted(idx,i))
            assert r["expected"]==names[y[i]]
            policy=clauses[j].softmax(0)
            ids=policy.argsort(descending=True)[:4].tolist()
            # For a beta slider, use ||q + beta*r||^2 = ||q||^2 + 2*beta*(q.r) + beta^2*||r||^2.
            dots=[float(q[j]@q[j]),float(q[j]@context[j]),float(context[j]@context[j])]
            details[i]=dict(id=i,fold=f,truth=int(y[i]),mode=float(mode[j].softmax(0)[1]),
                policy=[[k,docs["meta"][k]["title"],float(policy[k])] for k in ids],
                raw=old[j].tolist(),delta=(12*(K@context[j])).tolist(),dots=dots,
                chosen=int(per[i]),separate=r["choices"]["hidden"]["agent"])
    mask=y>=0
    reference=read(ROOT/"stream"/(domain+"_decisions.json"))
    assert (per==y).sum()==reference["hits1"]
    assert np.isclose((a_mode==mask).mean(),reference["mode"])
    info=dict(n=len(y),calls=ncall,correct=int((per==y).sum()),plain=int((raw==y).sum()),
        changed=int((mask&(raw!=per)).sum()),gained=int(((raw!=y)&(per==y)).sum()),
        lost=int(((raw==y)&(per!=y)).sum()),mode=reference["mode"],top3=reference["top3"],
        shapes=[list(t.shape),list(p.shape)],params=sum(v.numel() for v in net.parameters()))
    return dict(summary=info,names=names,agents=[agent[t] for t in names],
                rows=[details[r["index"]] for r in g["rows"]])

def collect():
    torch.set_num_threads(1)
    return {d:trace(d) for d in DOMAINS}

def render():
    result=collect()
    for domain,bundle in result.items():
        print(domain,bundle["summary"])
        for r in bundle["rows"]:
            aa,ab,bb=r["dots"]
            beta=.25
            z=(np.array(r["raw"])+beta*np.array(r["delta"]))/np.sqrt(aa+2*beta*ab+beta*beta*bb)
            assert int(z.argmax())==r["chosen"]
            if (domain,r["id"]) in [("airline",6229),("airline",153)]:
                for scores in [np.array(r["raw"]),z]:
                    print(r["id"],[(bundle["names"][i],round(float(scores[i]),4)) for i in scores.argsort()[-3:][::-1]])
    script=json.dumps(result,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    template=ROOT.parent.parent/"tower_template.html"
    template.with_name("tower.html").write_text(template.read_text(encoding="utf8").replace("/*DATA*/null",script),encoding="utf8")


if __name__=="__main__":
    render()
