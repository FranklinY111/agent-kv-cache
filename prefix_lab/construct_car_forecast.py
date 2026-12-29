"""Exploratory frozen-router redesign on CAR. Search sees no pool trajectories.

Retain the original dispatch allowlists. Do not confuse reusable public
tool-definition text with the privilege to execute calls.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from collections import defaultdict
import argparse
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from joint_workload import Router, car_cases, documents, question, describe, terms
from construct_laminar import BlockProblem
from construct_dp import bits
from construct_car import (HOME, OLD, LIMIT, source_car, materialize, source_hashes,
                           read,write,sha,spec,dump)

SAVED=HOME/'forecast'
OPTIONS=('predicted','similar','public','aligned','routing_only','confined')
# predicted: unique nonread nodes, same objective as V1
# similar: restricted document visibility outside high-affinity neighborhoods
# public: same authority, reusable public schemas
# aligned: both changes
# routing_only: unique nonread, zero dwell surcharge outside the min footprint term
# confined: extra exposures prohibited, definitions may occur on distinct paths


def task_id(row):
    return row['id'][4:].rsplit('-v1-',1)[0]


def model(rows):
    info = documents()
    obj = Router(use_dev=False,catalog=info)
    obj.examples = [question(x['text']) for x in rows]
    obj.training = {x['id'] for x in rows}
    obj.labels = np.asarray([[k in x['docs'] for k in obj.names] for x in rows],float)
    text = [describe(k,*v) for k,v in info.items()]
    obj.tfidf = TfidfVectorizer(analyzer=terms,sublinear_tf=True,norm='l2')
    obj.matrix = obj.tfidf.fit_transform(text+obj.examples).T.tocsr()
    return obj


def input_hash():
    return {**source_hashes(), 'source_code':sha(Path(__file__)),
            'router':sha(Path(__file__).with_name('joint_workload.py'))}


def build_routing():
    target = SAVED/'dev_oof.json'
    if target.exists():
        old=read(target)
        assert old['signature']==input_hash()
        return old['predictions']
    tasks=read(OLD/'split.json')['dev']
    assert len(tasks)==len(set(tasks))==300 and not set(tasks)&set(read(OLD/'split.json')['pool'])
    # The base split is already shuffled at task level. All turns of a
    # conversation remain together. Refitting includes TF-IDF/IDF weights.
    fold = {k:i%5 for i,k in enumerate(tasks)}
    dev=list(car_cases('dev'))
    predictions={}
    for f in range(5):
        train=[r for r in dev if fold[task_id(r)]!=f]
        valid=[r for r in dev if fold[task_id(r)]==f]
        assert not set(map(task_id,train)) & set(map(task_id,valid))
        net=model(train)
        for item in valid:
            predictions[item['id']]=net.route(item['text'])
    assert len(predictions)==len(dev)
    write(target,dict(signature=input_hash(),predictions=predictions))
    return predictions


def train_cases(c):
    preds=build_routing()
    planned=defaultdict(list)
    for sample in car_cases('dev'):
        for k in preds[sample['id']]:
            if k in c.docs:planned[task_id(sample)].append((c.docs.index(k),None))
    return [(task,planned[task]) for task in read(OLD/'split.json')['dev']]


class Restricted(BlockProblem):
    def columns(self,sets,allow_extra=True):
        for b,s in super().columns(sets,allow_extra):
            if b<self.n and s&~self.accept[b]:
                continue
            yield b,s


def fit(mode):
    target=SAVED/(mode+'.json')
    c=source_car()
    if target.exists():
        result=read(target)
        assert result['signature']==input_hash()
        return result
    seq=train_cases(c)
    role='replicate' if mode in ('public','aligned','confined') else ('no_resident' if mode=='routing_only' else 'joint')
    p,keys,candidates,aff=spec(c,seq,mode=role)
    threshold=None
    if mode in ('similar','aligned'):
        threshold=float(np.quantile(aff[np.triu_indices(p.n,1)],.75))
        q=Restricted(p.demand,p.sizes,p.single,p.cold,p.flow,p.carrying,p.rent,p.capacity)
        q.accept=[sum(1<<i for i in range(p.n) if aff[j,i]>=threshold) for j in range(p.n)]
        p=q
    result=p.optimize(candidates,allow_extra=mode!='confined',seconds=120.)
    paths=[['root',*[keys[b] for b in z],'end'] for z in result['paths']]
    for i,path in enumerate(paths):
        assert len(materialize(c,path))<=LIMIT
        assert f'p{i}' in path and all(f't{j}' in path for j in np.flatnonzero(c.allowed[:,i]))
        if threshold is not None:
            assert all(aff[i,int(k[1:])]>=threshold for k in path if k.startswith('p'))
    s=result['certificate']
    vocab={k:[] for k in keys}
    for b,scope in result['rows']:
        vocab[keys[b]].append(list(bits(scope)))
    data=dict(signature=input_hash(),paths=paths,documents=c.docs,tools=c.names,
              single=[keys[i] for i in np.flatnonzero(p.single)],nodes=vocab,
              training_queries=sum(len(x) for _,x in seq),threshold=threshold,certificate=s,mode=mode)
    write(target,data)
    print(mode,data['training_queries'],s['columns'],round(s['seconds'],2),round(100*s['gap_to_bound'],3),
          round(100*s['mip_gap'],4),s['occurrences'],s['extra'],flush=True)
    return data


def evaluate():
    from construct_car_eval import Bank,read_banks,forecast,eval_mode,nav,PAIRS
    from construct_car import stream_car
    c=source_car()
    paths,_=read_banks(c)
    picked={k:paths[k] for k in ('prior_tree','frequency','joint','replicate','strict_scope','independent')}
    for mode in OPTIONS:
        ans=read(SAVED/(mode+'.json'))
        assert ans['signature']==input_hash()
        picked[mode]=ans['paths']
    banks={k:Bank(c,rows) for k,rows in picked.items()}
    saved=list(PAIRS)
    PAIRS[:]=[(k,ref) for k in OPTIONS for ref in
           ('prior_tree','joint','strict_scope','replicate','independent','frequency')]
    try:
        out=dict(structure={k:b.footprint() for k,b in banks.items()},navigation=nav(c,banks))
        for mode,work in [('forecast',forecast(c)),('reference',stream_car('pool'))]:
            out[mode]=eval_mode(c,banks,mode,work)
            # Reallocating exposure cannot change a routing permission.
            control=out[mode]['arms']['prior_tree']['totals']
            for a in out[mode]['arms'].values():
                for k in ('count','permitted','selected','tool_ok','all_permitted'):
                    assert control.get(k)==a['totals'].get(k)
        write(SAVED/'heldout.json',out)
    finally:
        PAIRS[:]=saved


if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('--evaluate',action='store_true')
    p.add_argument('--methods',nargs='+',choices=OPTIONS,default=list(OPTIONS))
    args=p.parse_args()
    if args.evaluate:
        evaluate()
    else:
        for method in args.methods:fit(method)
