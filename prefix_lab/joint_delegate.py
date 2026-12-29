"""One delegation decision. Identical router tokens for generative vs discriminative group selection."""
import argparse
from time import perf_counter as now
from pathlib import Path
import hashlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from orchestrate_data import ROOT,HISTORY,read,write,DOMAINS
from orchestrate_transfer import bootstrap
from scoped_probe import inputs,history,prompt,sha,MODEL,EXE
from scoped_constrained import grammar
from latent_embed import encode
from latent_native import Native
from latent_shared import Executor

HOME = ROOT/"joint"/"delegate"
KEYS = "ABCDEF"
RULE = ("You coordinate specialist agents. A customer support tool must be called now. "
        "Delegate the immediate next step to the one agent whose capabilities best fit the conversation. "
        "Return only that agent's letter.")
PROXY = ("A customer support tool must be called now. Select the best tool for this immediate step. "
         "Return only its exact function name.")
N_TRAIN_POOL_PER_FOLD = 120


def groups(domain,schemas):
    slots=read(ROOT/"partition"/domain/"serial"/"2560"/"plans.json")["serial"]["slots"]
    assert len(slots)==len(KEYS)
    members={k:sorted(s["tools"]) for k,s in zip(KEYS,slots)}
    assert sorted(sum(members.values(),[]))==sorted(schemas)
    return members


def system(members,schemas,policy,rule=RULE):
    rows=[]
    for key,tools in members.items():
        rows.append("AGENT "+key)
        for t in tools:
            f=schemas[t]["function"]
            rows.append(t+" | "+f.get("description",""))
    return rule+"\n\nPOLICY\n"+policy.strip()+"\n\nAGENTS\n"+"\n".join(rows)


def tail(ctx,rule=RULE):
    return ctx.rsplit("\n\nWhich available function",1)[0]+"\n\n"+rule


def collect(d,data,samples):
    steps=np.load(ROOT/"scoped"/d/"steps.npz")
    y,fold,user=(steps[k] for k in ("y","fold","user"))
    for k in ("y","episode","fold","step"):
        assert np.array_equal(steps[k],data[k])
    assert len(set(zip(user,fold)))==len(set(user))
    rng=np.random.default_rng(42)
    held=np.array([m["index"] for m,_ in samples])
    pool=np.concatenate([rng.choice(np.flatnonzero((y>=0)&(fold==i)&~np.isin(np.arange(len(y)),held)),
                         N_TRAIN_POOL_PER_FOLD,replace=False) for i in range(5)])
    idx=np.r_[held,pool]
    traces=[r["traj"] for p in sorted(HISTORY.glob("*-"+d+".json")) for r in read(p)]
    contexts=[]
    for j in idx:
        tr=traces[data["episode"][j]]
        pos=[i for i,m in enumerate(tr) if m["role"]=="assistant"][data["step"][j]]
        assert tr[pos]["tool_calls"][0]["function"]["name"]==steps["names"][y[j]]
        contexts.append(history(tr[:pos]))
    assert contexts[:len(held)]==[c for m,c in samples]
    return idx,contexts,fold[idx],user[idx],steps["names"][y[idx]]


def embeddings(m,engine,sys,contexts):
    static=encode("<|im_start|>system\n"+sys+"<|im_end|>\n")
    m.begin()
    for start in range(0,len(static),m.limit):
        m.push(static[start:start+m.limit],[],read_vectors=False)
    m.sync(m.ctx)
    out=[]
    for i,c in enumerate(contexts):
        ids=encode("<|im_start|>user\n"+tail(c)+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        if m.used+len(ids)>=m.capacity:
            raise ValueError("Selection input exceeds context")
        start=now()
        for offset in range(0,len(ids),m.limit):
            batch=ids[offset:offset+m.limit]
            if offset+len(batch)==len(ids):
                h=m.push(batch,[len(batch)-1])[0]
            else:
                m.push(batch,[],read_vectors=False)
        m.sync(m.ctx)
        if not engine.rm(m.memory,0,len(static),-1) or engine.last(m.memory,0)!=len(static)-1:
            raise ValueError("Failed to roll back to shared descriptor")
        m.used=len(static)
        out.append((h,(now()-start)*1000,len(ids)))
        if i%100==0:
            print("hidden",i,len(static),len(ids),flush=True)
    m.begin()
    return np.stack([z[0] for z in out]),out,len(static)


def prediction(x,contexts,fold,user,labels,n):
    result=[{} for i in range(n)]
    for f in range(5):
        tr=np.flatnonzero((fold!=f)&(fold!=(f+1)%5)&(np.arange(len(x))>=n))
        test=np.flatnonzero(fold[:n]==f)
        assert len(tr)==3*N_TRAIN_POOL_PER_FOLD and set(user[tr]).isdisjoint(user[test])
        mu=x[tr].mean(0)
        sd=np.maximum(x[tr].std(0),1.e-4)*np.sqrt(x.shape[1])
        for kind in ("hidden","tfidf"):
            if kind=="hidden":
                def features(ii):
                    return (x[ii]-mu)/sd
            else:
                vec=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
                vec.fit([contexts[j] for j in tr])
                def features(ii):
                    return vec.transform([contexts[j] for j in ii])
            clf=LogisticRegression(C=10,max_iter=400,tol=1.e-5).fit(features(tr),labels[tr])
            for j in test:
                start=now()
                key=str(clf.predict(features([j]))[0])
                result[j][kind]=dict(agent=key,head_ms=(now()-start)*1000)
    return result


def run(owner,worker,d,entry):
    schemas,policy,data,samples=entry
    members=groups(d,schemas)
    index={t:k for k,v in members.items() for t in v}
    idx,contexts,fold,user,tools=collect(d,data,samples)
    targets=np.array([index[t] for t in tools])
    n=len(samples)
    upper=system(members,schemas,policy)
    x,hidden,static=embeddings(owner,worker,upper,contexts)
    records=prediction(x,contexts,fold,user,targets,n)
    for arm,rule,allowed in [("letter",RULE,KEYS),("proxy",PROXY,sorted(schemas))]:
        worker.begin()
        sys=system(members,schemas,policy,rule)
        # Warm the static system prefix only. No earlier user input survives propose().
        worker.propose(sys,"Choose the next step.",grammar(allowed))
        for j,r in enumerate(records):
            answer,metrics=worker.propose(sys,tail(contexts[j],rule),grammar(allowed))
            name=answer.strip()
            assert name in allowed and metrics["added"]==0
            if arm=="letter":
                assert metrics["static"]==static and metrics["tail"]==hidden[j][2]
            r[arm]=dict(agent=name if arm=="letter" else index[name],
                        upper_ms=metrics["executor_ms"],generated=metrics["generated"],selected=name)
        print(d,arm,"generated",n,flush=True)
    rows=[]
    for j,r in enumerate(records):
        r["hidden"].update(upper_ms=r["hidden"]["head_ms"]+hidden[j][1],generated=0)
        r["tfidf"].update(upper_ms=r["tfidf"]["head_ms"],generated=0)
        lower={}
        for k in sorted({a["agent"] for a in r.values()}):
            shown=members[k]
            worker.begin()
            answer,met=worker.propose(prompt(policy,schemas,shown,"schema"),contexts[j],grammar(shown))
            lower[k]=answer.strip()
            assert lower[k] in shown
        for method,decision in r.items():
            k=decision["agent"]
            decision.update(covered=k==targets[j],width=len(members[k]),final=lower[k],correct=lower[k]==tools[j])
        rows.append(dict(index=int(idx[j]),fold=int(fold[j]),user=d+"/"+str(user[j]),domain=d,
                    expected=str(tools[j]),agent=str(targets[j]),choices=r,
                    history_sha256=hashlib.sha256(contexts[j].encode()).hexdigest()))
        if j%20==0:
            print(d,"executed",j,flush=True)
    return dict(groups=members,static=static,pool=idx[n:].tolist(),rows=rows)


def summary(rows):
    z={"n":len(rows)}
    scores={}
    for arm in ("letter","proxy","tfidf","hidden"):
        samples=[r["choices"][arm] for r in rows]
        item={}
        for key in ("covered","correct"):
            v=np.array([x[key] for x in samples],int)
            scores[arm,key]=v
            item[key]=int(v.sum())
        for key in ("upper_ms","width","generated"):
            item[key]=float(np.mean([x[key] for x in samples]))
        item["upper_median_ms"]=float(np.median([x["upper_ms"] for x in samples]))
        if arm=="hidden":
            item["head_ms"]=float(np.mean([x["head_ms"] for x in samples]))
        z[arm]=item
    users=[r["user"] for r in rows]
    z["users"]=len(set(users))
    z["hidden_delta"]={ref:{k:bootstrap(users,scores["hidden",k]-scores[ref,k]) for k in ("covered","correct")}
                       for ref in ("letter","proxy","tfidf")}
    return z


def verify():
    allrows=[]
    result={}
    for d,(schemas,policy,data,samples) in inputs(check=True).items():
        raw=read(HOME/(d+".json"))
        members=groups(d,schemas)
        assert raw["groups"]==members and len(raw["rows"])==len(samples)
        idx,ctx,fold,user,tools=collect(d,data,samples)
        assert raw["pool"]==idx[len(samples):].tolist()
        assert len(set(idx))==len(idx)
        for f in range(5):
            train=np.flatnonzero((fold!=f)&(fold!=(f+1)%5)&(np.arange(len(idx))>=len(samples)))
            test=np.flatnonzero(fold[:len(samples)]==f)
            assert len(train)==3*N_TRAIN_POOL_PER_FOLD
            assert set(user[train]).isdisjoint(user[test])
        for j,r in enumerate(raw["rows"]):
            assert (r["index"],r["fold"],r["user"],r["expected"])==(idx[j],fold[j],d+"/"+str(user[j]),tools[j])
            assert r["history_sha256"]==hashlib.sha256(ctx[j].encode()).hexdigest()
            assert r["domain"]==d and tools[j] in members[r["agent"]]
            assert set(r["choices"])=={"hidden","letter","proxy","tfidf"}
            used={}
            for method,a in r["choices"].items():
                k=a["agent"]
                assert a["width"]==len(members[k]) and a["upper_ms"]>0
                if method=="letter":
                    assert a["selected"]==k
                elif method=="proxy":
                    assert a["selected"] in members[k]
                else:
                    assert a["generated"]==0 and a["upper_ms"]>=a["head_ms"]
                assert a["final"] in members[k] and a["final"]==used.setdefault(k,a["final"])
                assert a["covered"]==(tools[j] in members[k]) and a["correct"]==(a["final"]==tools[j])
        result[d]=summary(raw["rows"])
        allrows.extend(raw["rows"])
    result["pooled"]=summary(allrows)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if not args.verify:
        dataset=inputs(check=True)
        with threadpool_limits(limits=1),Native(ctx=8192,batch=2048) as owner:
            worker=Executor(owner)
            try:
                for d in DOMAINS:
                    write(HOME/(d+".json"),run(owner,worker,d,dataset[d]))
            finally:
                worker.close()
        write(HOME/"report.json",dict(model=sha(MODEL),server=sha(EXE),results=verify()))
    report=read(HOME/"report.json")
    assert report["results"]==verify() and report["model"]==sha(MODEL) and report["server"]==sha(EXE)
    print(report["results"]["pooled"])
