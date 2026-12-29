"""Post-hoc analyses. These never overwrite main model predictions or calibrators."""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
import torch
from orchestrate_data import read,write,DOMAINS
from orchestrate_transfer import bootstrap
from latent_train import ROOT, load_probe, dataset, predict, scores, split


def stack(z,y):
    def loss(w):
        lp=log_softmax(z@w,axis=-1)
        rows=np.arange(len(y))
        grad=np.exp(lp)
        grad[rows,y]-=1
        return -lp[rows,y].mean(),np.einsum("ij,ijk->k",grad,z)/len(y)
    r=minimize(loss,[.5,.5],method="L-BFGS-B",jac=True,bounds=[(0,None)]*2)
    if not r.success:
        raise ValueError(r.message)
    return r.x


def pair(raw,prior):
    if not np.allclose(prior.sum(-1),1,atol=1e-5):
        raise ValueError("Expected class probabilities")
    return np.stack((raw.astype(float),np.log(prior.astype(float).clip(min=1.e-30))),axis=2)


def compare(domain):
    data,batch=dataset(domain,"cpu")
    names,y=data["names"],data["y"]
    shape=(len(y),len(names))
    mode=np.zeros((len(y),2))
    tool,lex,fusion,transfer=np.zeros((4,*shape))
    source=next(d for d in DOMAINS if d!=domain)
    weights=[]
    for f in range(5):
        with np.load(ROOT.parent/"scoped"/domain/f"fold{f}.npz") as base, np.load(ROOT/domain/f"fold{f}.npz") as z:
            train,cal,test=split(data,f)
            idx=base["idx"]
            i=base["test"]
            assert np.array_equal(idx,train[y[train]>=0]) and np.array_equal(i,test[y[test]>=0])
            w=stack(pair(z["oof_tool"][idx],base["p"]),y[idx])
            weights.append(w.tolist())
            lex[i]=base["q"]
            tool[i]=z["tool"][i]
            mode[test]=z["mode"][test]
            fusion[i]=pair(tool[i],lex[i])@w
        transfer+=predict(load_probe(source,f),batch)["tool"]/5
    calls=y>=0
    known=y[calls]
    hit=lambda x:(x[calls].argmax(1)==known).astype(float)
    ci=lambda x:bootstrap(data["user"][calls],hit(x)-hit(lex))
    probe=np.array([r["index"] for r in read(ROOT.parent/"scoped"/"probe"/"sample.json") if r["domain"]==domain])
    ref=read(ROOT.parent/"orchestration"/"transfer.json")["directions"][source+"_to_"+domain]
    shared=calls & np.isin(names[y.clip(min=0)],ref["shared_names"])
    new=calls & ~shared
    stats={}
    for part,m in (("all",calls),("shared_name",shared),("target_only",new)):
        r=ref["results"][part]
        assert r["steps"]==int(m.sum())
        stats[part]=dict(latent=scores(y[m],transfer[m]),schema_features=r["learned"],lexical=r["lexical"])
    return dict(weights_hidden_hash=weights,output=scores(y,fusion,mode),probe=scores(y[probe],fusion[probe]),
                hidden_minus_hash_ci95=ci(tool),fusion_minus_hash_ci95=ci(fusion),
                hash_with_hidden_mode=scores(y,lex,mode),transfer=stats)


def delegates():
    path=ROOT.parent/"ao_compare"/"delegate"/"names"
    rows=[json.loads(r) for r in (path/"outputs.jsonl").read_text("utf8").splitlines()]
    sample=read(ROOT.parent/"scoped"/"probe"/"sample.json")
    expected={(r["domain"],r["index"]):r for r in sample}
    plans=[r for r in rows if r["step"]=="delegate"]
    assert len(plans)==len(expected)==len(sample)
    assert {(r["domain"],r["index"]) for r in plans}==set(expected)
    hits=0
    for r in plans:
        m=expected[r["domain"],r["index"]]
        assert r["context_sha256"]==m["context_sha256"]
        hits+=int(m["expected"] in r["tools"])
    metrics={k:np.percentile([r[k] for r in plans],[50,95]).tolist()
            for k in ("wall_ms","prompt_ms","predicted_ms","prompt_n","predicted_n","cache_n")}
    return dict(n=len(plans),covered=hits,p50_p95=metrics)


if __name__=="__main__":
    torch.set_num_threads(2)
    out={d:compare(d) for d in DOMAINS}
    out["local_name_generation"]=delegates()
    write(ROOT/"diagnostics.json",out)
    for d in DOMAINS:
        print(d,out[d]["output"],out[d]["fusion_minus_hash_ci95"],out[d]["probe"],out[d]["transfer"]["target_only"])
    print(out["local_name_generation"])
