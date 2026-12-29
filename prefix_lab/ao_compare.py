"""Cache replay for alternative tool subsets. Not an AOrchestra implementation."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from scoped_plan import catalog, lcp, tokenizer
from scoped_eval import OUT, INPUT, inventory, DOMAINS, read, write

DEST=OUT.parent/"ao_compare"
METHODS=("compiled","dynamic_rank","dynamic_alpha","dynamic_keep","hybrid","stay","project")


def preserve(previous, chosen):
    # Retain the longest possible whole-block prefix given this fixed set.
    front=[]
    for i in previous:
        if i not in chosen:
            break
        front.append(i)
    return tuple(front+sorted(set(chosen)-set(front)))


def compare(domain):
    folder=OUT/domain
    c=catalog(*inventory(INPUT/domain))
    names=c.names
    tools={k:i for i,k in enumerate(names)}
    routes=read(folder/"routes.json")
    with np.load(folder/"steps.npz") as steps:
        y,ep,user,fold=[steps[k] for k in ("y","episode","user","fold")]
        assert names==routes["names"]==steps["names"].tolist()
    q=np.full((len(y),len(names)),np.nan)
    layouts=[]
    for f in range(5):
        with np.load(folder/f"fold{f}.npz") as m:
            assert np.all(fold[m["test"]]==f)
            q[m["test"]]=m["q"]
        layouts.append(read(folder/f"plan{f}.json"))
    at=np.flatnonzero(y>=0)
    assert np.isfinite(q[at]).all()
    @lru_cache(None)
    def tokens(order):
        s=c.open+c.middle+"".join(c.tool[i] for i in order)+c.close
        ids=tokenizer().encode(s,add_special_tokens=False).ids
        assert len(ids)==c.base+sum(c.w[i] for i in order) and len(ids)<=2560
        return ids
    @lru_cache(None)
    def variants(first,k):
        rest=[i for i in range(len(names)) if i!=first]
        return np.asarray([(first,*v) for v in combinations(rest,k-1)
                    if c.base+c.w[first]+sum(c.w[i] for i in v)<=2560],int)
    @lru_cache(None)
    def table(first,k):
        v=variants(first,k)
        included=np.zeros((len(v),len(names)),bool)
        included[np.arange(len(v))[:,None],v]=True
        sizes=np.asarray(c.w)[v].sum(1)
        return v,included,sizes
    def project(old,p,pred,k,minimum):
        v,visible,sizes=table(pred,k)
        mass=p[v].sum(1)
        cost=sizes.copy()
        active=np.ones(len(v),bool)
        for token in old:
            active &= visible[:,token]
            cost-=active*c.w[token]
        ok=mass>=minimum-1.e-12
        finalists=np.flatnonzero(ok & (cost==cost[ok].min()))
        selected=v[finalists[mass[finalists].argmax()]]
        return preserve(old,selected)
    @lru_cache(None)
    def rewrite(a,b):
        x,z=tokens(a),tokens(b)
        return len(z)-lcp(x,z)
    values={k:np.zeros((len(at),5),int) for k in METHODS}
    orders={k:np.full((len(at),4),-1,dtype=np.int16) for k in METHODS}
    fallbacks=0
    changes=0
    starts=np.r_[True,np.diff(ep[at])!=0]
    for row,i in enumerate(at):
        if starts[row]:
            resident={k:() for k in METHODS}
        p=q[i]
        pred=int(p.argmax())
        assert pred==routes["pred"][i]
        leaf=layouts[fold[i]]["groups"][routes["routed"][i]]
        original=tuple(tools[t] for t in leaf["tools"])
        assert pred in original
        n=len(original)
        best=tuple(map(int,np.argsort(-p,kind="stable")[:n]))
        if c.base+sum(c.w[t] for t in best)>2560:
            fallbacks+=1
            candidates=variants(pred,n)
            best=tuple(sorted(map(int,candidates[p[candidates].sum(1).argmax()]),key=lambda a:-p[a]))
        gap=p[list(best)].sum()-p[list(original)].sum()
        assert gap>=-1.e-7
        changes+=int(gap>.05)
        minimum=p[list(best)].sum()-.05
        prev=resident["stay"]
        stay=len(prev)==n and pred in prev and p[list(prev)].sum()>=minimum
        sets=dict(compiled=original, dynamic_rank=best,dynamic_alpha=tuple(sorted(best)),
                  stay=prev if stay else preserve(prev,best),
                  project=project(resident["project"],p,pred,n,minimum),
                  dynamic_keep=preserve(resident["dynamic_keep"],best),
                  hybrid=preserve(resident["hybrid"],best if gap>.05 else original))
        for k,order in sets.items():
            old=resident[k]
            assert len(set(order))==n and pred in order
            if k!="compiled":
                assert p[list(order)].sum()>=minimum-1.e-9
            cost=len(tokens(order)) if not old else rewrite(old,order)
            values[k][row]=(y[i] in order,cost,n,starts[row],bool(old and order!=old))
            orders[k][row,:len(order)]=order
            resident[k]=order
    for k in ("dynamic_alpha","dynamic_keep"):
        assert np.array_equal(values[k][:,0],values["dynamic_rank"][:,0])
    with np.load(folder/"replay.npz") as archived:
        assert np.array_equal(values["compiled"][:,0],archived["full"][at,0])
        assert np.array_equal(values["compiled"][:,2],archived["full"][at,3])
    ids=np.unique(user[at],return_inverse=True)[1]
    draws=np.random.default_rng(42).integers(ids.max()+1,size=(5000,ids.max()+1))
    def summed(x):
        return np.bincount(ids,weights=x)[draws].sum(1)
    def compare_to(x,control):
        result={}
        for j,key in enumerate(("coverage","static")):
            delta=x[:,j]-control[:,j]
            base=starts if j else np.ones(len(at),int)
            samples=summed(delta)/summed(base)
            result[key]=[float(delta.sum()/base.sum()),*np.percentile(samples,[2.5,97.5]).tolist()]
        return result
    methods={}
    for key,x in values.items():
        methods[key]=dict(coverage=float(x[:,0].mean()),static=float(x[:,1].sum()/starts.sum()),
             width=float(x[:,2].mean()),switches=int(x[:,4].sum()),
             minus_compiled=compare_to(x,values["compiled"]),
             minus_dynamic_keep=compare_to(x,values["dynamic_keep"]))
        print(domain,key,*(round(methods[key][k],4) for k in ("coverage","static","width","switches")))
    DEST.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(DEST/(domain+".npz"),step_indices=at,**values,
                        **{"order_"+k:v for k,v in orders.items()})
    return dict(calls=len(at),episodes=int(starts.sum()),budget_backoffs=fallbacks,
                dynamic_chosen=changes,methods=methods)


if __name__=="__main__":
    write(DEST/"replay.json",{d:compare(d) for d in DOMAINS})
