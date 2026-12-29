"""Fixed training users. Recalibrate each backend or score combination separately."""
import argparse
import numpy as np
import torch
from latent_train import ROOT,DOMAINS,read,write,load_probe,dataset,predict,split,scores
from latent_diagnostics import pair,stack
import latent_sets as menus
from orchestrate_data import Dataset
from orchestrate_model import probabilities
from orchestrate_transfer import bootstrap


def step_report(domain,variant,steps,mode,tool,ref,prior):
    """Drive the physical slot from predicted calls. Do not use true calls to update it."""
    path=ROOT/variant
    settings=read(path/f"{domain}.json")
    price=settings["cost"]
    prefix=menus.Prefix(menus.catalog(*menus.inventory(menus.INPUT/domain)),price,settings["budget"])
    y=steps["y"]
    rows=mode.argmax(1)==1
    chosen=tool.argmax(1)
    calls=y>=0
    idx=np.flatnonzero(calls)
    s=scores(y,tool,mode)
    hit=lambda z:(z[idx].argmax(1)==y[idx]).astype(float)
    s["gain_vs_hash_ci95"]=bootstrap(steps["user"][idx],hit(tool)-hit(prior))
    s["tool_agree_batch_hidden"]=float((chosen[idx]==ref[idx].argmax(1)).mean())
    s["mode_agree_batch_hidden"]=float((rows==steps["original_mode"]).mean())
    sample=np.array([r["index"] for r in read(ROOT.parent/"scoped"/"probe"/"sample.json") if r["domain"]==domain])
    s["sample"]=scores(y[sample],tool[sample])
    s["by_level"]={}
    for level in ("90","80"):
        costs=[]
        in_set=np.zeros(len(y),bool)
        for f in range(5):
            params=settings["folds"][str(f)]
            ix=np.flatnonzero(rows & (steps["fold"]==f))
            z,h=menus.probabilities(tool[ix],params["temperature"])
            sel=params[level]
            decision=menus.predict(prefix,z,h,steps["episode"][ix],sel["calibration"],sel["gate"]["threshold"])
            costs.append(decision["fresh"])
            in_set[ix]=decision["mask"][np.arange(len(ix)),y[ix].clip(min=0)] & calls[ix]
        s["by_level"][level]=dict(dispatched=int(rows.sum()),false_dispatch=int((rows&~calls).sum()),
            missed_calls=int((~rows&calls).sum()),found=int(in_set.sum()),call_and_covered=float(in_set[calls].mean()),
            fresh_per_decision=float(np.concatenate(costs).sum()/len(y)),
            fresh_per_predicted_call=float(np.concatenate(costs).mean()))
    write(path/f"{domain}_decisions.json",s)
    print(domain,variant,"Top1",s["top1"],"Top3",s["top3"],"mode",s["mode"],"joint",s["joint"],
          "dispatched coverage",s["by_level"]["90"]["call_and_covered"],flush=True)


def validate(domain,variants):
    data,batch=dataset(domain,"cpu")
    y=data["y"]
    ds=Dataset(domain)
    for key in ("y","user","fold","step"):
        np.testing.assert_array_equal(data[key],getattr(ds,key))
    np.testing.assert_array_equal(data["episode"],ds.ep)
    assert ds.names==data["names"].tolist()
    if any(v.startswith("stream") for v in variants):
        assert read(ROOT/domain/"incremental.json")["inputs"]==read(ROOT/domain/"embedding.json")["inputs"]
        inc=torch.from_numpy(np.load(ROOT/domain/"incremental.npy"))
        assert inc.shape==batch[0].shape
    ref=np.zeros((len(y),len(ds.names)))
    data["original_mode"]=np.zeros(len(y),int)
    prior=ref.copy()
    output={v:(ref.copy(),np.zeros((len(y),2))) for v in variants}
    for f in range(5):
        train,cal,test=split(data,f)
        with np.load(ROOT.parent/"scoped"/domain/f"fold{f}.npz") as archive:
            lex=dict(archive)
        with np.load(ROOT/domain/f"fold{f}.npz") as archive:
            main=dict(archive)
        ht=main["tool"]
        data["original_mode"][test]=main["mode"][test].argmax(1)
        ref[test]=ht[test]
        prob=probabilities(ds.x,(lex["w"],lex["b"]))
        np.testing.assert_allclose(prob[lex["test"]],lex["q"],atol=1e-6)
        prior[test]=prob[test]
        idx=lex["idx"]
        assert np.array_equal(idx,train[y[train]>=0])
        # OOF base learners. The two stacking coefficients and gate are both
        # trained on these rows. The calibrated quantile sees disjoint users.
        train_pair=pair(main["oof_tool"][idx],lex["p"])
        w=stack(train_pair,y[idx])
        np.testing.assert_allclose(w,read(ROOT/"diagnostics.json")[domain]["weights_hidden_hash"][f],atol=1.e-5)
        if any(v.startswith("stream") for v in variants):
            live=predict(load_probe(domain,f),(inc,*batch[1:]))
        for v in variants:
            path=ROOT/v/domain
            path.mkdir(exist_ok=True,parents=True)
            values=live if v.startswith("stream") else main
            raw=values["tool"]
            oof=main["oof_tool"]
            if v.endswith("fusion"):
                raw=pair(raw,prob)@w
                oof=np.zeros_like(raw)
                oof[idx]=train_pair@w
            output[v][0][test]=raw[test]
            output[v][1][test]=values["mode"][test]
            np.savez(path/f"fold{f}.npz",train=train,cal=cal,test=test,tool=raw,oof_tool=oof)
    for v in variants:
        menus.run(domain,source=ROOT/v/domain,output=ROOT/v)
        step_report(domain,v,data,output[v][1],output[v][0],ref,prior)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--domains",choices=DOMAINS,nargs="+",default=DOMAINS)
    options=["fusion","stream","stream_fusion"]
    parser.add_argument("--variants",choices=options,nargs="+",default=options)
    args=parser.parse_args()
    torch.set_num_threads(2)
    for d in args.domains:
        validate(d,args.variants)
