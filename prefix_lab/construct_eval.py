"""Held-out, paired evaluation for frozen catalogs. No stage of compilation imports this file."""
from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import argparse
import csv
import numpy as np
import torch

from construct_data import read, write, book, stream, DOMAINS, steps, PLANS, ROOT, make_plan
from construct_score import replay, indexes, dispatch
from construct_select import PL, signature, fingerprint
from integrated_stats import Bootstrap, paired, describe
from integrated_kv import lcp
from integrated_data import archive

ANALYSIS = PL.parent / 'analysis'
# One independently documented same-operation heading per write, *not*
# an applicability oracle. Never referenced by training or calibration.
AUDIT = {
    'retail': {
        'cancel_pending_order':'Cancel pending order',
        'modify_pending_order_address':'Modify pending order',
        'modify_pending_order_items':'Modify pending order',
        'modify_pending_order_payment':'Modify pending order',
        'return_delivered_order_items':'Return delivered order',
        'exchange_delivered_order_items':'Exchange delivered order',
    },
    'airline':{
        'book_reservation':'Book flight',
        'update_reservation_baggages':'Modify flight',
        'update_reservation_flights':'Modify flight',
        'update_reservation_passengers':'Modify flight',
        'cancel_reservation':'Cancel flight',
        'send_certificate':'Refund',
    },
}
PAIRS = [('joint',k) for k in
         ('balanced','compact','partition','scoped','semantic','semantic_lift','full',
          'accuracy','corefirst','frequency','alphabet','without_lifts','no_reads',
          'no_affinity','no_sharing','no_resident','no_miss','fixed_core',
          'top3','conformal','balanced_original')]
PAIRS += [('matched','balanced'),('traffic','balanced'),('traffic','joint'),('history_on','history_off'),
          ('accuracy','balanced'),('fixed_orderopt','balanced'),('fixed_core','balanced'),
          ('joint_stay','balanced_stay'),('traffic_stay','balanced_stay'),('matched_stay','balanced_stay'),
          ('joint_stay','balanced_original'),('traffic_stay','balanced_original'),
          ('joint_stay','joint'),('balanced_stay','balanced'),('balanced_original','balanced'),
          ('docs','docs_full'),('docs','docs_flat'),('docs','joint'),('docs_fixed','joint'),
          ('docs_unpriced','docs'),('docs_pressure','joint'),('docs_tight','small_full')]
LOWER = ('width','fresh_static','static','prefill','lost_history','switch_rate','new_on_switch',
         'fresh_history','new_docs','new_tools')
HIGHER = ('covered','tool_lcp_pct','section_lcp_pct','switch_lcp_pct','main_heading_when_covered',
          'joint_heading_hit','episode_covered','user_macro')


def audit(c,t,rows,plan=None):
    titles = [s.splitlines()[0].strip('# ') for s in c.original]
    ref = np.full(c.n,-1,int)
    for name,title in AUDIT[c.d].items():
        ref[c.names.index(name)] = titles.index(title)
    tag = ref[t.y]
    support = tag>=0
    if plan is not None:
        access = np.zeros((len(plan['docs']),len(c.docs)),bool)
        for j,sections in enumerate(plan['docs']):
            access[j,sections] = True
        present = access[rows['visit'],tag]
    else:
        present = np.ones(len(t.y),bool)
    rows['audited'] = support
    rows['audited_covered'] = support & rows['covered']
    rows['heading'] = support & present
    rows['joint_heading'] = support & present & rows['covered']
    # Cacheable series are kept aligned within a whole user cluster.
    visits,group = np.unique(t.ep,return_inverse=True)
    hits = np.ones(len(visits),bool)
    np.logical_and.at(hits,group,rows['covered'])
    rows['episode_ok'] = t.start & hits[group]
    rows['top_error'] = t.top!=t.y
    rows['recover'] = rows['top_error'] & rows['covered']
    return rows


def dynamic(c,t,archive,method):
    choices = []
    for i,z in zip(t.idx,t.prob):
        if method=='top3':
            choices.append(tuple(sorted(np.argsort(-z,kind='stable')[:3].tolist())))
        else:
            choices.append(tuple(np.flatnonzero(archive['needed'][i]).tolist()))
    keys = sorted(set(choices))
    loc = {k:i for i,k in enumerate(keys)}
    visit = np.array([loc[k] for k in choices])
    paths = [c.path(menu) for menu in keys]
    ids = [c.materialize(x) for x in paths]
    static = np.array([len(x) for x in ids])[visit]
    prev = np.where(t.start,-1,np.roll(visit,1))
    @lru_cache(None)
    def overlap(i,j):
        return 0 if i==-1 else len(ids[j]) if i==j else lcp(ids[i],ids[j])
    common = np.array([overlap(i,j) for i,j in zip(prev,visit)])
    switch = (visit!=prev) & ~t.start
    new_h = t.history-t.prior*(visit==prev)
    tools = static - c.head_size - c.size['end']
    doc = np.full(len(static),c.all_docs)
    # The first mismatching token can be in the </tools> marker. Independently
    # account for its overlap rather than assuming 2 full schemas are equal.
    prefix_tools = np.minimum(tools,np.maximum(0,common-c.head_size))
    hit = np.array([y in menu for y,menu in zip(t.y,choices)])
    return dict(covered=hit,top1=t.top==t.y,width=np.array(list(map(len,choices))),
                static=static,fresh_static=static-common,full_history=t.history,
                lost_history=switch*t.prior,fresh_history=new_h,prefill=static-common+new_h,
                hit_history=t.history-new_h,policy=doc,tools=tools,cold=t.start,transition=~t.start,
                switch=switch,owner_switch=switch,on_switch=switch*static,on_switch_lcp=switch*common,
                policy_switch=switch*doc,policy_lcp=switch*doc,tool_switch=switch*tools,
                tool_lcp=switch*prefix_tools,new_on_switch=switch*(static-common),visit=visit,
                new_docs=doc*t.start,new_tools=tools-prefix_tools)


def load_and_replay(d):
    fields = defaultdict(list)
    s = steps(d)
    info = archive(d)
    n = int((s['y']>=0).sum())
    entries, folds = {},[]
    for f in range(5):
        data = read(PL/d/f'fold{f}.json')
        assert data['signature']==signature(d,f)
        assert data['train_rows']==fingerprint(stream(d,f,'train').idx)
        assert data['cal_rows']==fingerprint(stream(d,f,'cal').idx)
        t = stream(d,f,'test')
        assert np.array_equal(t.top,info['logits'][t.idx].argmax(1))
        c = book(d)
        assert c.names==data['names']
        fields['idx'].append(t.idx)
        fields['ep'].append(t.ep)
        fields['user'].append(t.user)
        fields['truth'].append(t.y)
        fields['fold'].append(np.full(len(t.y),f))
        configs = {tag:(plan,'owner') for tag,plan in data['plans'].items()}
        for k,x in data['stay'].items():
            configs[k+'_stay'] = (data['plans'][k],x['policy'])
        old = data['plans']['balanced']
        orig_dist = read(PLANS/d/f'fold{f}.json')['plans']['balanced']['dist']
        configs['balanced_original'] = (old,'original')
        for key,(plan,policy) in configs.items():
            built = make_plan(book(d,True),plan['cores'],plan['paths'])
            assert all(built[k]==plan[k] for k in built)
            if policy=='original':
                # Decision costs originally came from the older template. Ensure
                # exact dispatch is preserved even on a near tie.
                owners,vis = indexes(plan)
                legacy = dispatch(dict(plan,dist=orig_dist),t,policy)
                real = dispatch(plan,t,policy)
                if not np.array_equal(legacy,real):
                    raise AssertionError("Legacy distance affects routing")
            rows = audit(c,t,replay(c,plan,t,policy),plan)
            if key=='full':
                assert rows['covered'].all() and np.all(rows['fresh_static'][~t.start]==0)
            if key=='joint':
                assert rows['static'].max()<=2560 and rows['width'].max()<=6
            if key in ('corefirst','alphabet','frequency','docs_fixed'):
                for col in ('width','covered','visit'):
                    np.testing.assert_array_equal(rows[col],entries['joint'][col][-1])
            for col,v in rows.items():
                entries.setdefault(key,defaultdict(list))[col].append(v)
        for tag in ('top3','conformal'):
            rows = audit(c,t,dynamic(c,t,info,tag))
            for col,v in rows.items():
                entries.setdefault(tag,defaultdict(list))[col].append(v)
        folds.append(dict(fold=f,selected=data['selection']['names'],relax=data['selection']['geometry_relaxation'],
                          legacy_cap=data['legacy_cap'],priors=data['profile'],elapsed=data['seconds'],
                          n_train=data['n_train'],n_cal=data['n_cal'],n_test=len(t.idx),
                          solver={k:p['solver'] for k,p in data['plans'].items() if 'solver' in p},
                          structure={tag:data['trials'][tag]['shape'] for tag in data['plans']}))
    meta = {k:np.concatenate(v) for k,v in fields.items()}
    ix = np.argsort(meta['idx'])
    meta = {k:v[ix] for k,v in meta.items()}
    np.testing.assert_array_equal(meta['idx'],np.flatnonzero(s['y']>=0))
    out = {tag:{k:np.concatenate(v)[ix] for k,v in parts.items()} for tag,parts in entries.items()}
    for tag,a in out.items():
        assert len(a['covered'])==n
        assert np.all(a['prefill']==a['fresh_static']+a['fresh_history'])
        assert np.all(a['new_docs']+a['new_tools']<=a['fresh_static'])
    # Prior branch results differ in history reuse. Coverage and width must not.
    with np.load(ROOT/'integrated'/'replay'/'calls'/f'{d}.npz') as old:
        cols = old['columns'].tolist()
        for tag,key in [('balanced','balanced_original'),('full','full'),('partition','partition'),
                        ('scoped','scoped'),('top3','top3'),('conformal','conformal')]:
            for f,g in [('hit','covered'),('width','width')]:
                np.testing.assert_array_equal(old[tag][meta['idx'],cols.index(f)],out[key][g])
    path = ANALYSIS / f'{d}.npz'
    keys = list(out['joint'])
    np.savez_compressed(path,**meta,columns=np.array(keys),
                        **{tag:np.stack([a[k] for k in keys],axis=1).astype(np.int32) for tag,a in out.items()})
    return meta,out,folds


def stats(chunks):
    domains = list(chunks)
    keys = [(d,int(u)) for d,(m,out,folds) in chunks.items() for u in m['user']]
    boot = Bootstrap(keys)
    fits, details = {},{}
    for tag in chunks[domains[0]][1]:
        a = {k:np.concatenate([chunks[d][1][tag][k] for d in domains])
             for k in chunks[domains[0]][1][tag]}
        def rate(x,y=None):
            return boot.fit(a[x],a[y] if y else None,scale=100.)
        r = {name:boot.fit(a[name]) for name in ('width','fresh_static','static','prefill','lost_history',
             'fresh_history','new_docs','new_tools','policy','tools','hit_history','full_history')}
        r.update(covered=rate('covered'),top1=rate('top1'),switch_rate=rate('switch','transition'),
                 episode_covered=rate('episode_ok','cold'),error_recall=rate('recover','top_error'),
                 tool_lcp_pct=rate('tool_lcp','tool_switch'),section_lcp_pct=rate('policy_lcp','policy_switch'),
                 switch_lcp_pct=rate('on_switch_lcp','on_switch'),
                 main_heading_when_covered=rate('joint_heading','audited_covered'),
                 joint_heading_hit=rate('joint_heading','audited'),main_heading=rate('heading','audited'),
                 new_on_switch=boot.fit(a['new_on_switch'],a['switch']))
        weights = boot.cluster(np.ones(len(keys)))
        r['user_macro'] = boot.fit(a['covered']/weights[boot.index],1./weights[boot.index],100)
        fits[tag] = r
        support = {k:int(v.sum()) for k,v in a.items() if k not in ('visit',)}
        per = {}
        for d,(meta,rows,local) in chunks.items():
            for j,nm in enumerate(book(d).names):
                ix = meta['truth']==j
                if ix.any():
                    per[d+'.'+nm] = [int(rows[tag]['covered'][ix].sum()),int(ix.sum())]
        diag = [row['structure'][tag] for d in domains for row in chunks[d][2] if tag in row['structure']]
        avg_shape = {}
        for k in (diag[0] if diag else []):
            valid = [x[k] for x in diag if x[k] is not None]
            if valid:
                avg_shape[k] = float(np.mean(valid))
        details[tag] = dict(metrics={k:v.as_json() for k,v in r.items()},totals=support,tools=per,
                            macro_tool=float(100*np.mean([x/y for x,y in per.values()])),
                            shape=avg_shape,peaks=describe(a['prefill']))
    return dict(n=len(keys),clusters=boot.count,arms=details,pairs=paired(fits,PAIRS,LOWER,HIGHER))


def main():
    torch.set_num_threads(1)
    ANALYSIS.mkdir(parents=True,exist_ok=True)
    # Do not score the first plan while some folds have not been frozen.
    assert all((PL/d/f'fold{f}.json').exists() for d in DOMAINS for f in range(5))
    chunks = {d:load_and_replay(d) for d in DOMAINS}
    result = {s:stats(chunks if s=='both' else {s:chunks[s]}) for s in ('both',*DOMAINS)}
    write(ANALYSIS/'folds.json',{d:v[2] for d,v in chunks.items()})
    write(ANALYSIS/'heldout.json',result)
    summaries = []
    for support,r in result.items():
        for arm,a in r['arms'].items():
            row = dict(sample=support,method=arm,n=r['n'],hits=a['totals']['covered'],macro_tool=a['macro_tool'])
            row.update({k:v['value'] if v else None for k,v in a['metrics'].items()})
            row.update({'shape_'+k:v for k,v in a['shape'].items()})
            summaries.append(row)
            if support=='both':
                print(arm,row['hits'],*(round(row[k],2) for k in
                     ('covered','width','fresh_static','lost_history','prefill')),flush=True)
    with (ANALYSIS/'heldout.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w = csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in summaries for k in row)))
        w.writeheader()
        w.writerows(summaries)


if __name__=='__main__':
    main()
