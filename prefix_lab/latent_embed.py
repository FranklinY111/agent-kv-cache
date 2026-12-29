"""Causal prefill replay. One forward over each trace, zero generated tokens."""
import argparse
import time
import hashlib
from functools import lru_cache
import numpy as np
from orchestrate_data import HISTORY, read, write, DOMAINS
from orchestrate_layout import inventory as _inventory
from partition_tau import tokenizer
from latent_native import Native, ROOT, cosine
from data import sha, MODEL

def encode(s):
    return tokenizer().encode(s,add_special_tokens=False).ids


def bounded(s,n):
    ids=encode(str(s or ""))
    return ids if len(ids)<=n else ids[:3*n//4]+ids[-n//4:]


ROOT_TEXT="<|im_start|>system\nFollow the conversation. Decide whether to reply or use a tool, and what to do next.<|im_end|>\n"
NEXT="<|im_start|>assistant\n"


def message(m):
    r=m["role"]
    if r=="system" or (r=="assistant" and m.get("tool_calls")):
        return []
    s=m.get("content")
    if r=="tool":
        return encode("<|im_start|>tool\n"+m["name"]+"\n")+bounded(s,48)+encode("<|im_end|>\n")
    if r not in ("assistant","user"):
        raise ValueError("Unknown role")
    return (encode("<|im_start|>user\n") if r=="user" else []) + bounded(s,96 if r=="user" else 64)+encode("<|im_end|>\n")


def history_ids(history):
    # For inference, the history stops immediately BEFORE the target assistant response.
    ids=encode(ROOT_TEXT)
    for m in history:
        if m["role"]=="assistant":
            ids.extend(encode(NEXT))
        ids.extend(message(m))
    return ids+encode(NEXT)


def trace(history):
    ids,spots,labels=encode(ROOT_TEXT),[],[]
    for m in history:
        if m["role"]=="assistant":
            ids.extend(encode(NEXT))
            spots.append(len(ids)-1)
            calls=m.get("tool_calls") or []
            labels.append(calls[0]["function"]["name"] if calls else None)
        ids.extend(message(m))
    return ids[:spots[-1]+1],spots,labels


def run_seq(native,ids,where):
    native.begin()
    results=[]
    for offset in range(0,len(ids),native.limit):
        batch=ids[offset:offset+native.limit]
        pos=[i-offset for i in where if offset<=i<offset+len(batch)]
        results.append(native.push(batch,pos))
    return np.vstack(results)


def execute(m,examples):
    # Separate sequence IDs prevent attention across unrelated documents.
    batch,targets,pos,seq=[],[],[],[]
    n=0
    for ids,spots in examples:
        if batch and (len(batch)+len(ids)>m.limit or n==m.seqs):
            m.begin()
            yield m.push(batch,targets,pos,seq)
            batch,targets,pos,seq=[],[],[],[]
            n=0
        if len(ids)>m.limit:
            yield run_seq(m,ids,spots)
            continue
        targets.extend([len(batch)+i for i in spots])
        batch.extend(ids)
        seq.extend([n]*len(ids))
        pos.extend(range(len(ids)))
        n+=1
    if batch:
        m.begin()
        yield m.push(batch,targets,pos,seq)


def dialogs(m,name):
    path=ROOT/name
    path.mkdir(parents=True,exist_ok=True)
    with np.load(ROOT.parent/"scoped"/name/"steps.npz") as f:
        labels=f["y"]
        names=f["names"].tolist()
        episodes=f["episode"]
    start=time.perf_counter()
    samples=[]
    count=0
    fingerprints=[]
    for p in sorted(HISTORY.glob("*-"+name+".json")):
        for row in read(p):
            ids,spots,ys=trace(row["traj"])
            signature=np.asarray([names.index(t) if t else -1 for t in ys])
            assert np.array_equal(labels[count:count+len(ys)],signature)
            assert np.all(episodes[count:count+len(ys)]==len(samples))
            count+=len(ys)
            if len(ids)>m.capacity:
                raise ValueError(f"Context {len(ids)} exceeds capacity")
            samples.append((ids,spots))
            fingerprints.append(hashlib.sha256(np.asarray(ids,dtype="<i4").tobytes()).hexdigest())
    assert len(labels)==count
    lengths=[len(a) for a,b in samples]
    print(name,len(samples),sum(lengths),max(lengths),count,flush=True)
    out=np.empty((count,m.dim),np.float16)
    offset=0
    for i,z in enumerate(execute(m,samples)):
        out[offset:offset+len(z)]=z
        offset+=len(z)
        if i%200==0:
            print(name,i,offset,round(time.perf_counter()-start,2),flush=True)
    assert offset==len(out) and np.isfinite(out).all()
    checks=[]
    for j in np.linspace(0,len(samples)-1,10,dtype=int):
        ids,spots=samples[j]
        u=len(spots)//2
        prefix=ids[:spots[u]+1]
        z=run_seq(m,prefix,[len(prefix)-1])[0]
        checks.append(cosine(z,out[np.flatnonzero(episodes==j)[u]].astype(float)))
    if min(checks)<.985:
        raise ValueError(f"Prefix check failed {checks}")
    np.save(path/"hidden.npy",out)
    info=dict(rows=count,episodes=len(samples),tokens=sum(lengths),max_len=max(lengths),
        prefix_sanity=checks,seconds=time.perf_counter()-start,
        inputs=hashlib.sha256("".join(fingerprints).encode()).hexdigest(),model=sha(MODEL))
    write(path/"embedding.json",info)
    print(name,"done",min(checks),info["seconds"],flush=True)


def docs(m,name):
    path=ROOT/name
    path.mkdir(parents=True,exist_ok=True)
    source=ROOT/"policy"/(name+".json")
    raw=read(source)
    for key,kind in (("tool_texts","tools"),("texts","policy")):
        examples=[]
        for s in raw[key]:
            ids=encode("Document:\n")+bounded(s,1000)+encode("\nPurpose:")
            examples.append((ids,[len(ids)-1]))
        z=np.vstack(list(execute(m,examples)))
        assert len(z)==len(examples)
        np.save(path/(kind+".npy"),z.astype(np.float16))
        print(name,key,z.shape,flush=True)
    write(path/"doc_source.json",dict(source=sha(source),model=sha(MODEL)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("items",nargs="+")
    args=parser.parse_args()
    with Native(ctx=8192,batch=1024,seqs=24) as m:
        for item in args.items:
            if item.startswith("doc-"):
                docs(m,item[4:])
            else:
                assert item in DOMAINS
                dialogs(m,item)
