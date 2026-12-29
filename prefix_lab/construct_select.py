"""Calibration-only operating point selection. No test metrics or test calls here."""
from __future__ import annotations
from dataclasses import replace,asdict
from pathlib import Path
from time import perf_counter
from itertools import product
import argparse
import hashlib
import json
import torch
import numpy as np

from construct_fit import Builder, Prices
from construct_data import OUT, DOMAINS, PLANS, LATENT, ROOT, book, old_plan, stream, make_plan, read
from construct_score import quick
from data import sha, dump

PL = OUT / 'v1' / 'plans'
SOURCES = ['construct_dp','construct_data','construct_fit','construct_score','construct_select']
PROFILE = OUT / 'profiles' / 'calibration.json'
PROTOCOL = Path(__file__).with_name('CONSTRUCTION_PROTOCOL.md')


def signature(d,f):
    src = [Path(__file__).with_name(n+'.py') for n in SOURCES]
    inputs = [PROTOCOL,PROFILE,PLANS/d/f'fold{f}.json',LATENT/d/f'model{f}.pt',
              LATENT/d/f'fold{f}.npz',LATENT/'stream_fusion'/d/f'fold{f}.npz',
              LATENT/'policy'/(d+'.json'),ROOT/'scoped'/d/'steps.npz',
              ROOT/'integrated'/'replay'/'calls'/f'{d}.npz', ROOT/'scoped'/'flow'/(d+'.json')]
    return {'code':{p.name:sha(p) for p in src},
            'data':{str(i)+'_'+p.name:sha(p) for i,p in enumerate(inputs)}}


def grid(price):
    for floor,weight in [(3,4.),(3,16.),(4,16.),(4,64.)]:
        for miss,width in ((.5,.5),(1.,.5),(2.,.5),(4.,.5),(2.,1.),(4.,1.),(4.,2.)):
            for history in (0.,1.):
                yield Prices(floor=floor,coherence=weight,miss=miss,width=width,history=history,resident=price)


def select(entries,price):
    sem = entries['semantic']
    old = entries['balanced']
    pool = [k for k in entries if k.startswith('option')]
    def auto(k,relax):
        a = entries[k]
        geo = a['shape']
        if geo['negative']>0 or a['cal']['width']>4.:
            return False
        return (geo['coherence'] is not None
                and geo['coherence']>=sem['shape']['coherence']*(.75-relax)
                and geo['affinity_recall']>=sem['shape']['affinity_recall']*(.8-relax))
    def match(k):
        a = entries[k]
        return (a['cal']['width']<=old['cal']['width']+.10 and
                a['cal']['covered']>=old['cal']['covered']-.005 and
                a['shape']['coherence'] is not None and
                a['shape']['coherence'] >= old['shape']['coherence']-.05 and
                a['shape']['affinity_recall'] >= old['shape']['affinity_recall']-.05 and
                a['shape']['negative']<=old['shape']['negative'])
    def cost(k,column):
        a = entries[k]['cal']
        return (a[column]+price*a['static'], -a['covered'], a['width'], k)
    out = {}
    for relax in (0.,.10,.25,.50,1.):
        eligible = [k for k in pool if auto(k,relax)]
        if eligible:
            break
    if not eligible:
        eligible = ['semantic']
        relax = None
    best = max(entries[k]['cal']['covered'] for k in eligible)
    short = [k for k in eligible if entries[k]['cal']['covered']>=best-.01]
    for name,item in [('joint','fresh_static'),('traffic','prefill')]:
        out[name] = min(short,key=lambda k:cost(k,item))
    out['accuracy'] = min(eligible,key=lambda k:(-entries[k]['cal']['covered'],cost(k,'prefill')))
    matched = [k for k in entries if (k.startswith('option') or k.startswith('locked')
               or k=='balanced') and match(k)]
    out['matched'] = min(matched,key=lambda k:cost(k,'prefill'))
    return dict(names=out, geometry_relaxation=relax, eligible=eligible,
                shortlist=short,match_list=matched, best_coverage=best)


def rearrange(c,plan,kind):
    paths = []
    freq = np.zeros(c.n)
    for row in plan['orders']:
        freq[row] += 1
    for core,order,docs in zip(plan['cores'],plan['orders'],plan['docs']):
        if kind=='core':
            ordered = sorted(order,key=lambda i:i not in core)
        elif kind=='frequency':
            ordered = sorted(order,key=lambda i:(-freq[i],i))
        elif kind=='alphabetic':
            ordered = sorted(order)
        else:
            raise ValueError(kind)
        paths.append(c.path(ordered,docs))
    a = make_plan(c,plan['cores'],paths)
    assert all(set(x)==set(y) for x,y in zip(a['orders'],plan['orders']))
    return a


def choose_stay(c,plan,cal):
    options = ['owner',0.,.05,.1,.15,.25,.5,1.]
    rows = [quick(c,plan,cal,p) for p in options]
    # Same admissibility for old and new. Bound any extra exposure.
    feasible = [i for i,a in enumerate(rows) if a['covered']>=rows[0]['covered']-.005
                and a['width']<=rows[0]['width']+.10]
    idx = min(feasible,key=lambda i:(rows[i]['prefill'],-rows[i]['covered'],i))
    return dict(policy=options[idx],trial=[dict(policy=p,**z) for p,z in zip(options,rows)])


def fingerprint(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()


def compile(d,f,root=PL):
    target = root / d / f'fold{f}.json'
    sig = signature(d,f)
    if target.exists():
        saved = read(target)
        assert saved['signature']==sig, 'Use a different output directory for a changed protocol'
        print('verified',d,f,flush=True)
        return saved
    start = perf_counter()
    price = float(read(PROFILE)['fit']['resident_price'])
    b = Builder(d,f)
    c = b.cat
    cal = stream(d,f,'cal')
    train = b.train
    assert not set(cal.user)&set(train.user)
    entries,bank = {},{}
    def add(k,plan):
        scores = quick(c,plan,cal)
        shape = b.diagnostics(plan)
        entries[k] = dict(cal=scores,shape=shape,train=quick(c,plan,train),
                          params=plan.get('params'),minimum=plan.get('solver',{}).get('value'))
        bank[k] = plan
        return plan
    add('semantic',b.semantic())
    add('balanced',b.ref)
    # One legacy core is indivisible at 2628 tokens with the shared ChatML
    # executor. Only legacy-locked controls inherit this higher cap. Every
    # unconstrained new ownership plan still uses at most 2560 tokens.
    legacy_cap = max(2560,max(b.ref['dist'][-1]))
    for tag in ('partition','scoped','compact'):
        add(tag,old_plan(c,f,tag))
    for j,p in enumerate(grid(price)):
        add('option%02d'%j,b.fit(p))
    for j,(m,w) in enumerate(((1.,.5),(2.,.5),(4.,.5),(4.,1.),(2.,1.),(4.,2.))):
        add('locked%02d'%j,b.fit(Prices(miss=m,width=w,resident=price,budget=legacy_cap),fixed=b.ref))
    selected = select(entries,price)
    for k,v in selected['names'].items():
        add(k,bank[v])
    key = bank['joint']
    p = Prices(**key['params']) if 'params' in key else Prices(resident=price,floor=4,coherence=16.)
    # Matched ablations. Except 'corefirst', 'alphabet', 'frequency' and
    # 'without_lifts', all of these actually rerun their optimizer.
    for name,order in (('corefirst','core'),('frequency','frequency'),('alphabet','alphabetic')):
        add(name,rearrange(c,key,order))
    add('without_lifts',make_plan(c,key['cores'],[c.path(row) for row in key['cores']]))
    add('no_reads',b.fit(replace(p,replicate=False)))
    add('no_affinity',b.fit(replace(p,floor=0,coherence=0.)))
    add('no_sharing',b.fit(replace(p,shared=False)))
    add('history_off',b.fit(replace(p,history=0.)))
    add('history_on',b.fit(replace(p,history=1.)))
    add('no_resident',b.fit(replace(p,resident=0.)))
    add('no_miss',b.fit(replace(p,miss=0.)))
    add('fixed_core',b.fit(replace(p,budget=legacy_cap),fixed=b.ref))
    add('fixed_orderopt',b.fit(replace(p,budget=legacy_cap),fixed=b.ref,lock=True))
    add('semantic_lift',b.fit(p,fixed=bank['semantic']))
    add('small_full',b.fit(replace(p,budget=2048)))
    add('full',make_plan(c,[list(range(c.n))],[c.path(range(c.n))]))
    print('full-policy',d,f,selected['names'],round(perf_counter()-start,1),flush=True)
    # Allow all policy sections to move with tools. Infer from training data.
    # Full wiki is always the dispatch path. Only propose with the cropped arms.
    r = replace(p,rule=price)
    add('docs',b.fit(r,adaptive=True))
    add('docs_fixed',b.fit(r,adaptive=True,fixed=key,lock=True))
    add('docs_tight',b.fit(replace(r,budget=2048),adaptive=True))
    add('docs_pressure',b.fit(replace(r,resident=1.,rule=price),adaptive=True))
    add('docs_unpriced',b.fit(replace(r,resident=0.),adaptive=True))
    # Separate true effects of raw doc assignment, order, and different cores.
    doc = bank['docs']
    add('docs_full',make_plan(c,doc['cores'],[c.path(x) for x in doc['orders']]))
    add('docs_flat',rearrange(book(d,True),doc,'core'))
    plans = {k:v for k,v in bank.items() if not k.startswith(('option','locked'))}
    stick = {k:choose_stay(c,plans[k],cal) for k in ('balanced','joint','matched','traffic','accuracy')}
    data = dict(signature=sig,domain=d,fold=f,names=c.names,reads=c.reads,
                profile=price,legacy_cap=legacy_cap,train_rows=fingerprint(train.idx),cal_rows=fingerprint(cal.idx),
                n_train=len(train.idx),n_cal=len(cal.idx),users_train=len(set(train.user)),
                users_cal=len(set(cal.user)),selection=selected,stay=stick,evidence=b.score.tolist(),
                trials=entries,plans=plans,seconds=perf_counter()-start)
    target.parent.mkdir(parents=True,exist_ok=True)
    temp = target.with_suffix('.part')
    temp.write_text(dump(data),encoding='utf-8')
    assert read(temp)['signature']==sig
    temp.replace(target)
    print('frozen',d,f,round(data['seconds'],1),len(entries),len(plans),flush=True)
    return data


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument('--domains',nargs='+',choices=DOMAINS,default=['airline','retail'])
    p.add_argument('--folds',nargs='+',type=int,default=list(range(5)))
    a = p.parse_args()
    for d,f in product(a.domains,a.folds):
        compile(d,f)


if __name__=='__main__':
    main()
