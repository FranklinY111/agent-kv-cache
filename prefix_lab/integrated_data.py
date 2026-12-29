"""Held-out historical data, causal feature replay and integrity checks for the online route."""
from __future__ import annotations
from functools import lru_cache
from collections import Counter
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import argparse
import numpy as np
import torch
from scipy.special import softmax
from integrated_plan import ROOT, LATENT, OUT, DOMAINS, Decision, routing, probabilities, required, read, sha
from integrated_history import action_of, documents, Transcript
from latent_embed import history_ids, encode, message, NEXT, ROOT_TEXT
from data import dump,write

HISTORY=ROOT/"partition_inputs"/"history"

@dataclass
class Episode:
    domain:str
    ordinal:int
    task:int
    user:int
    fold:int
    source:str
    trial:int
    start:int
    end:int
    trajectory:list

    @property
    def primary(self):
        return self.source=="gpt-4o" and self.trial==0

    def decisions(self):
        # Yield only accepted past messages and a private action for later scoring.
        i=self.start
        prev=[]
        for m in self.trajectory:
            if m["role"]=="system":continue
            if m["role"]=="assistant":
                yield i,prev,m
                prev=[]
                i+=1
            prev.append(m)
        assert i==self.end

@lru_cache(maxsize=2)
def steps(d):
    with np.load(ROOT/"scoped"/d/"steps.npz") as z:
        return dict(z)

@lru_cache(maxsize=2)
def episodes(d):
    out=[]
    s=steps(d)
    names=documents(d)[1]
    assert s["names"].tolist()==list(names)
    i=0
    for file in sorted(HISTORY.glob("*-"+d+".json")):
        source=file.name[:-(len(d)+6)]
        for r in read(file):
            ordinal=len(out)
            start=i
            for m in r["traj"]:
                if m["role"]=="assistant":
                    name,_=action_of(m)
                    assert (names.index(name) if name else -1)==s["y"][i]
                    assert ordinal==s["episode"][i] and i-start==s["step"][i]
                    i+=1
            user,fold=map(int,(s["user"][start],s["fold"][start]))
            assert i>start and (s["user"][start:i]==user).all() and (s["fold"][start:i]==fold).all()
            out.append(Episode(d,ordinal,r["task_id"],user,fold,source,r["trial"],start,i,r["traj"]))
    assert len(s["y"])==i
    return out

@lru_cache(maxsize=2)
def primary(d):
    rows={e.task:e for e in episodes(d) if e.primary}
    assert set(rows)==set(range({"retail":115,"airline":50}[d]))
    return rows

def make_archive(d):
    s=steps(d)
    n=len(s["y"])
    hidden=torch.from_numpy(np.load(LATENT/d/"incremental.npy"))
    t=len(s["names"])
    assert hidden.dtype==torch.float32 and hidden.shape==(n,2048)
    top_logits=np.empty((n,t),dtype=np.float64)
    call=np.empty(n,dtype=np.float64)
    proto=np.empty(n,dtype=np.int32)
    focus=np.empty(n,dtype=bool)
    needed=np.zeros((n,t),dtype=bool)
    by_fold=[]
    for f in range(5):
        rows=np.flatnonzero(s["fold"]==f)
        r=routing(d,f)
        with np.load(LATENT/"stream_fusion"/d/f"fold{f}.npz") as a:
            assert np.array_equal(rows,a["test"])
            assert not set(s["user"][rows])&set(s["user"][np.r_[a["train"],a["cal"]]])
            z=a["tool"][rows]
            top_logits[rows]=z
        cols,entropy=probabilities(z,r.router.temp)
        focus[rows]=entropy<=r.router.tau
        for i,col in zip(rows,required(cols,r.router.cutoff)):
            needed[i,list(col)]=True
        with torch.inference_mode():
            net=r.router.net
            x=hidden[rows]
            _,mode,clause=net(x,r.router.keys)
            call[rows]=mode.softmax(-1)[:,1].numpy()
            q=torch.nn.functional.normalize(net.query(((x-net.mean)/net.scale).clamp(-6,6)))
            updated=torch.nn.functional.normalize(q+.25*(clause.softmax(-1)@r.router.keys[1]))
            proto[rows]=(updated.numpy()@r.proto.T).argmax(axis=-1)
            by_fold.append((int(f),int(rows.size)))
    with np.load(LATENT/"stream_fusion"/(d+".npz")) as p:
        valid=s["y"]>=0
        assert np.array_equal(p["valid"],valid)
        assert np.array_equal(needed[valid],p["required"][valid])
        assert np.array_equal(focus[valid],p["focus"][valid])
        assert np.array_equal(top_logits[valid].argmax(axis=-1),p["pred"][valid])
    return dict(logits=top_logits,call=call,focus=focus,needed=needed,proto=proto)

def decision(a,i):
    z=a['logits'][i]
    return Decision(tuple(z.tolist()),int(z.argmax()),float(a['call'][i]),bool(a['focus'][i]),
                    tuple(np.flatnonzero(a['needed'][i]).tolist()),int(a['proto'][i]))

def path(d):return OUT/"causal"/(d+".npz")

def archive(d):
    with np.load(path(d)) as a:return dict(a)

def validate(d):
    data=make_archive(d)
    records=episodes(d)
    s=steps(d)
    x=np.load(LATENT/d/"incremental.npy",mmap_mode="r")
    metrics=Counter()
    max_error=0.
    longest=0
    longest_probe=0
    for e in records:
        r=routing(d,e.fold)
        tr=Transcript()
        ids=encode(ROOT_TEXT)
        for i,new,private in e.decisions():
            for m in new:
                tr.add(m)
                ids+=message(m)
            ids+=encode(NEXT)
            assert tr.pending is None and tr.visible[-1]["role"] in ("user","tool")
            if i==e.start or i==e.end-1:
                assert ids==history_ids(tr.visible)
            if e.primary:metrics["primary"]+=1
            longest_probe=max(longest_probe,len(ids))
            hist,q=tr.view()
            longest=max(longest,q["history_raw"])
            metrics["drop"]+=int(bool(q["omitted"]))
            v=decision(data,i)
            z=r.step(np.array(x[i],copy=True),tr.visible)
            err=float(np.max(np.abs(np.asarray(v.logits)-np.asarray(z.logits))))
            max_error=max(max_error,err)
            metrics["top_different"]+=int(z.top!=v.top)
            metrics["focus_different"]+=int(z.focus!=v.focus)
            metrics["proto_different"]+=int(z.proto!=v.proto)
            metrics["required_different"]+=int(z.required!=v.required)
            metrics["mode_different"]+=int((z.call>=.5)!=(v.call>=.5))
            iscall=s["y"][i]>=0
            if iscall:
                metrics["calls"]+=1
                metrics["primary_calls"]+=int(e.primary)
                metrics["tool_hits"]+=int(v.top==s["y"][i])
                metrics["dispatch_hit"]+=int(v.call>=.5)
            else:
                metrics["false_dispatch"]+=int(v.call>=.5)
            metrics["count"]+=1
        if e.ordinal%150==0:print(d,e.ordinal,len(records),metrics['count'],max_error,flush=True)
    out=dict(metrics)
    out.update(episodes=len(records),unique_users=len(set(s["user"])),primary_episodes=len(primary(d)),
              longest_history=longest,longest_route=longest_probe,max_abs_head_diff=max_error)
    print(d,out,flush=True)
    assert max_error<.005 and metrics['top_different']<=1
    target=path(d)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        saved=archive(d)
        for k,v in data.items():np.testing.assert_array_equal(v,saved[k])
    else:np.savez_compressed(target,**data)
    out.update(data={f.name:sha(f) for f in sorted(HISTORY.glob("*-"+d+".json"))},
               access_hash=sha(target))
    write(target.with_suffix(".json"),out)

if __name__=="__main__":
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('domains',nargs='*')
    a=parser.parse_args()
    for d in (a.domains or DOMAINS):validate(d)
