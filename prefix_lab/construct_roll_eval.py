"""Exploratory comparisons under identical dispatch laws and exact held-out BPE replay."""
from __future__ import annotations
import csv
import numpy as np
import torch
from construct_data import book,stream,make_plan,read,write,DOMAINS
from construct_score import replay
from construct_roll_fit import POLICIES,address,signature,ROOT
from construct_eval import ANALYSIS, audit, stats, PAIRS

OUT = ROOT/'analysis'
COMPARE = [(k,'old_balanced') for k in ('roll','fast','accuracy','matched','old_joint','old_traffic')]
COMPARE += [('roll','old_joint'),('fast','old_joint'),('accuracy','old_accuracy'),
            ('matched','old_joint'),('roll','old_traffic'),('roll','fast')]


def collect(d,family):
    parts = []
    for f in range(5):
        x = read(address(d,f,family))
        assert x['signature']==signature(d,f)
        assert x['family']==family and (x['domain'],x['fold'])==(d,f)
        c = book(d)
        t = stream(d,f,'test')
        assert not set(t.user)&set(stream(d,f,'train').user)
        assert not set(t.user)&set(stream(d,f,'cal').user)
        meta = dict(ep=t.ep,user=t.user,truth=t.y,idx=t.idx,fold=np.full(len(t.idx),f))
        out = {}
        shape = {}
        for tag,plan in x['plans'].items():
            assert plan['original']==x['law']
            rebuilt = make_plan(c,plan['cores'],plan['paths'])
            assert all(rebuilt[k]==plan[k] for k in rebuilt)
            rows = audit(c,t,replay(c,plan,t,'original'),plan)
            shape[tag] = x['scores'][x['selected'].get(tag,tag)]['shape']
            if tag in ('roll','fast','accuracy'):
                assert max(plan['dist'][-1])<=2560 and rows['width'].max()<=6
                assert shape[tag]['negative']==0
                assert shape[tag]['coherence']+1.e-9>=x['geometry'][0]
                assert shape[tag]['affinity_recall']+1.e-9>=x['geometry'][1]
            out[tag]=rows
        meta2=dict(fold=f,law=x['law'],train_evaluations=x['training_evaluations'],rounds=x['rounds'],
                   selection=x['selected'],admissible=x['admissible'],structure=shape)
        parts.append((meta,out,meta2))
    meta = {k:np.concatenate([m[k] for m,_,_ in parts]) for k in parts[0][0]}
    ix = np.argsort(meta['idx'])
    meta = {k:x[ix] for k,x in meta.items()}
    arms = {tag:{k:np.concatenate([z[tag][k] for _,z,_ in parts])[ix] for k in arm}
            for tag,arm in parts[0][1].items()}
    cols = list(arms['roll'])
    with np.load(ANALYSIS/(d+'.npz')) as p:
        for name,x in meta.items():
            np.testing.assert_array_equal(x,p[name])
        if family in ('reference','owner'):
            ref='balanced_original' if family=='reference' else 'balanced'
            for k in cols:
                np.testing.assert_array_equal(arms['old_balanced'][k],p[ref][:,p['columns'].tolist().index(k)])
        if family=='owner':
            for k in cols:
                np.testing.assert_array_equal(arms['old_joint'][k],p['joint'][:,p['columns'].tolist().index(k)])
    np.savez_compressed(OUT/(family+'_'+d+'.npz'),**meta,columns=np.array(cols),
                        **{tag:np.stack([row[k] for k in cols],axis=1).astype('i4') for tag,row in arms.items()})
    return meta,arms,[v[2] for v in parts]


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    assert all(address(d,f,fam).exists() for f in range(5) for d in DOMAINS for fam in POLICIES)
    saved = list(PAIRS)
    PAIRS[:] = COMPARE
    try:
        table,details,folds = [],{},{}
        for family in POLICIES:
            chunks = {d:collect(d,family) for d in DOMAINS}
            folds[family] = {d:val[2] for d,val in chunks.items()}
            details[family] = {}
            for d in ('both',*DOMAINS):
                score = stats(chunks if d=='both' else {d:chunks[d]})
                details[family][d] = score
                for k,v in score['arms'].items():
                    row = dict(family=family,sample=d,arm=k,n=score['n'],hits=v['totals']['covered'],
                               macro_tool=v['macro_tool'],**{s:w['value'] if w else None for s,w in v['metrics'].items()},
                               **{'structure_'+b:c for b,c in v['shape'].items()})
                    table.append(row)
                    if d=='both':
                        print(family,k,row['hits'],*[round(row[m],2) for m in
                            ('covered','width','fresh_static','prefill','switch_rate')],flush=True)
        write(OUT/'heldout.json',details)
        write(OUT/'folds.json',folds)
        with (OUT/'heldout.csv').open('w',encoding='utf-8-sig',newline='') as file:
            csvout=csv.DictWriter(file,list(dict.fromkeys(n for a in table for n in a)))
            csvout.writeheader()
            csvout.writerows(table)
    finally:
        PAIRS[:]=saved


if __name__=='__main__':
    main()
