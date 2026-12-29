"""Recompute every objective term on ordered calls using compiled token IDs."""
from dataclasses import replace
from collections import Counter
import numpy as np
from scoped_plan import Compiler, Prices, statistics, distances
from orchestrate_data import ROOT, DOMAINS, read, write
from partition_tau import inventory, INPUT

OUT = ROOT/"scoped"
METHODS = dict(full=(Prices(),True), disjoint=(Prices(),False),
               no_flow=(replace(Prices(),dependency=0,parallel=0),True),
               no_exposure=(replace(Prices(),extra=0,similarity=0),True),
               no_miss=(replace(Prices(),miss=0),True),
               no_switch_fee=(replace(Prices(),switch=0),True))


def edges(rows,episodes,idx,steps,y):
    dep, parallel = [],[]
    for ep in np.unique(episodes):
        row = rows[ep]
        tools = [idx[t] for t in row["tools"]]
        pos = np.flatnonzero(episodes==ep)
        if not (row["episode"]==ep and np.array_equal(steps[pos],row["steps"])
                and np.array_equal(y[pos],tools)):
            raise ValueError("Trace mismatch")
        for key,target in (("dependency",dep),("parallel",parallel)):
            target.extend((tools[i],tools[j]) for i,j in row[key])
    return dep,parallel


def replay(comp,plan,y,pred,ep,dep,par,prices=Prices()):
    groups=plan["groups"]
    own=np.array([plan["owner"][t] for t in comp.names])
    visible=np.array([[t in g["tools"] for t in comp.names] for g in groups])
    leaf=own[pred]
    last=np.r_[-1,leaf[:-1]]
    starts=np.r_[True,ep[:-1]!=ep[1:]]
    last[starts]=-1
    dist=distances([g["prefix"] for g in groups])
    early=distances([g["flat"] for g in groups])
    cost, flat=dist[last,leaf],early[last,leaf]
    same_parent=np.asarray([g["parent"] for g in groups])
    siblings=(~starts)&(last!=leaf)&(same_parent[last]==same_parent[leaf])
    shown=visible[leaf].sum(axis=1)
    missed=~visible[leaf,y]
    sim=(comp.sim[pred]*visible[leaf]).sum(axis=1)
    switch=(last!=leaf)&(~starts)
    cut=sum(not visible[own[b],a] for a,b in dep)
    together=sum(own[a]==own[b] for a,b in par)
    raw=dict(calls=len(y),episodes=int(starts.sum()),top=int((pred==y).sum()),
        hit=int((~missed).sum()),tokens=int(cost.sum()),early=int(flat.sum()),
        sibling_steps=int(siblings.sum()),switches=int(switch.sum()),shown=int(shown.sum()),
        sim=float(sim.sum()),dep=len(dep),cut=int(cut),parallel=len(par),together=int(together),
        leaves=len(groups),families=len(set(same_parent.tolist())),
        copies=sum(len(g["tools"]) for g in groups)-comp.n,
        peak=max(g["tokens"] for g in groups))
    raw["objective"]=float((cost.sum()+prices.switch*switch.sum()+prices.miss*missed.sum()+
        prices.extra*(shown-1).sum()+prices.similarity*sim.sum()+prices.dependency*cut+
        prices.parallel*together)/len(y)+prices.leaf*len(groups))
    details=np.column_stack((~missed, cost, flat, shown, starts, switch, siblings))
    return raw,details


def summarize(rows):
    s=sum((Counter(r) for r in rows),Counter())
    c,e=s["calls"],s["episodes"]
    return dict(calls=c,episodes=e,leaves=[r["leaves"] for r in rows],
                copies=[r["copies"] for r in rows],peak=max(r["peak"] for r in rows),
                top1=s["top"]/c,coverage=s["hit"]/c,shown=s["shown"]/c,similarity=s["sim"]/c,
                per_episode=s["tokens"]/e,early_per_episode=s["early"]/e,
                extra_reuse=s["early"]-s["tokens"],sibling_steps=s["sibling_steps"],
                switches=s["switches"],dep_cuts=[s["cut"],s["dep"]],
                parallel_separate=[s["parallel"]-s["together"],s["parallel"]])


def paired(user,x,y):
    _,ids=np.unique(user,return_inverse=True)
    n=ids.max()+1
    draws=np.random.default_rng(42).integers(n,size=(5000,n))
    def one(delta,base):
        num=np.bincount(ids,weights=delta)
        den=np.bincount(ids,weights=base)
        arr=num[draws].sum(1)/den[draws].sum(1)
        return [float(num.sum()/den.sum()),*map(float,np.quantile(arr,[.025,.975]))]
    return dict(coverage=one(x[:,0]-y[:,0],np.ones(len(x))),
                static=one(x[:,1]-y[:,1],x[:,4]),
                shown=one(x[:,3]-y[:,3],np.ones(len(x))),
                prefix_saving=one(x[:,2]-x[:,1],x[:,4]))


def run(name):
    home=OUT/name
    with np.load(home/"steps.npz") as data:
        names=data["names"].tolist()
        size=len(data["y"])
        trace={k:data[k] for k in ("episode","step","y","fold","user")}
    flow=read(OUT/"flow"/(name+".json"))
    comp=Compiler(*inventory(INPUT/name),flow["read_tools"])
    assert names==comp.names
    index={t:k for k,t in enumerate(names)}
    fixed=comp.fixed(read(ROOT/"partition"/name/"serial"/"2560"/"plans.json")["serial"])
    routes={k:np.full(size,-1,dtype=int) for k in ("oracle","routed","pred")}
    folds,metrics,values=[],{},{}
    for f in range(5):
        with np.load(home/f"fold{f}.npz") as d:
            idx,test=d["idx"],d["test"]
            top,pred=d["p"].argmax(1),d["q"].argmax(1)
        def get(i):
            y,ep=trace["y"][i],trace["episode"][i]
            return y,ep,*edges(flow["episodes"],ep,index,trace["step"][i],y)
        y,ep,dep,par=get(idx)
        ys,eps,ds,ps=get(test)
        assert set(trace["fold"][idx]).isdisjoint([f,(f+1)%5]) and np.all(trace["fold"][test]==f)
        stats=statistics(comp.n,y,top,ep,dep,par)
        for k in ("prior",*METHODS):
            if k=="prior":
                plan=fixed
            else:
                prices,share=METHODS[k]
                plan=comp.optimize(stats,prices,share)
                train=replay(comp,plan,y,top,ep,dep,par,prices)[0]
                np.testing.assert_allclose(train["objective"],plan["proof"]["full_cost"],atol=1e-5,rtol=0)
                if k=="full":
                    plan["train"]=train
                    write(home/f"plan{f}.json",plan)
                if k in ("full","disjoint"):
                    own=np.array([plan["owner"][t] for t in names])
                    if k=="full":
                        routes["oracle"][test]=own[ys]
                        routes["routed"][test]=own[pred]
                        routes["pred"][test]=pred
                        folds.append(dict(groups=[g["tools"] for g in plan["groups"]]))
            raw,detail=replay(comp,plan,ys,pred,eps,ds,ps)
            metrics.setdefault(k,[]).append(raw)
            if k not in values:
                values[k]=np.zeros((size,detail.shape[1]),dtype=int)
            values[k][test]=detail
        print(name,f,metrics["full"][-1]["leaves"],metrics["full"][-1]["copies"],flush=True)
    call=trace["y"]>=0
    assert np.array_equal(routes["pred"]>=0,call)
    write(home/"routes.json",dict(names=names,folds=folds,
        **{k:v.tolist() for k,v in {**routes,**trace}.items() if k!="user"}))
    np.savez_compressed(home/"replay.npz",**values)
    report=dict(domain=name,read_tools=flow["read_tools"],folds=metrics,
         methods={k:summarize(v) for k,v in metrics.items()},
         paired_full_minus={k:paired(trace["user"][call],values["full"][call],v[call])
                            for k,v in values.items() if k!="full"})
    write(home/"report.json",report)
    for k,r in report["methods"].items():
        print(k,*(round(r[key],4) for key in ("coverage","per_episode","shown","extra_reuse")),
              r["dep_cuts"],r["parallel_separate"])
    return report


def main():
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        result={d:run(d) for d in DOMAINS}
    write(OUT/"summary.json", result)
