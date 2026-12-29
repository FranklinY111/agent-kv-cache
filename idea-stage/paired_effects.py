"""Compute the paired contrasts in EXPERIMENT.md, without training or calling a model.

Each line is an observed trajectory, including all proposal and follow-up costs.
The CLI intentionally refuses incomplete panels. See --example for the schema.
Pass weights in reward units per measured cost unit / per second.
No adaptive policy value is estimated by taking maxima over realized cells.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import math
import random
from statistics import mean

ARMS = ('I0', 'F0', 'I1', 'F1')
KINDS = ('proposal', 'evidence')
SCHEMA = dict(cluster='customer-family',prefix='prefix-id',replicate='seed-id',
              start='snapshot-digest',model='same-backbone',budget='budget-setting',
              kind='proposal',arm='I0',spec='tuple-digest',observation='',
              passed=1,cost=0.05,latency_s=1.5)

def require(cond, msg):
    if not cond:
        raise ValueError(msg)

def finite_nonnegative(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>=0

def panels(rows):
    parts=defaultdict(dict)
    group_by_prefix={}
    settings=set()
    for i,r in enumerate(rows,1):
        require(isinstance(r,dict) and set(SCHEMA)<=r.keys(), f'row {i} missing fields')
        for field in ('cluster','prefix','replicate','start','budget','model','arm','kind'):
            require(isinstance(r[field],str) and r[field].strip(), f'{field} at row {i} must be nonempty text')
        require(finite_nonnegative(r['cost']) and finite_nonnegative(r['latency_s']),f'row {i} invalid cost/time')
        require(type(r['passed']) is int and r['passed'] in (0,1),f'row {i} must record 0 or 1')
        require(isinstance(r['spec'],str) and isinstance(r['observation'],str),f'bad digest type in {i}')
        a,k=r['arm'],r['kind']
        if a=='D':
            require(k=='direct' and not r['spec'] and not r['observation'],f'invalid direct arm at {i}')
        else:
            require(a in ARMS and k in KINDS and r['spec'].strip(), f'invalid arm/spec in {i}')
            require((a.endswith('1'))==bool(r['observation'].strip()),f'invalid observation at {i}')
        p,rep=r['prefix'],r['replicate']
        header=(r['cluster'],r['start'])
        require(group_by_prefix.setdefault(p,header)==header, f'inconsistent start or cluster: {p}')
        settings.add((r['budget'],r['model']))
        cell=parts[p,rep]
        require((k,a) not in cell, f'duplicate in {p}, {rep}, {k}, {a}')
        cell[k,a]=r
    require(parts and len(settings)==1,'use one nonempty budget/model panel per run')
    kinds_by_p={}
    for (p,rep),cell in parts.items():
        kinds=tuple(k for k in KINDS if any(m==k for m,a in cell))
        require('proposal' in kinds, f'missing proposal for {p}')
        require(kinds_by_p.setdefault(p,kinds)==kinds,f'missing kind at {p},{rep}')
        wanted={('direct','D')} | {(k,a) for k in kinds for a in ARMS}
        require(set(cell)==wanted, f'missing cells at {p},{rep}: {wanted-set(cell)}')
        require(len({r['observation'] for (_,a),r in cell.items() if a.endswith('1')})==1,
                f'the observed feedback must be paired at {p},{rep}')
        for k in kinds:
            for t in '01':
                require(cell[k,'I'+t]['spec']==cell[k,'F'+t]['spec'],f'different tuples at {p},{rep},{k},{t}')
    return parts, group_by_prefix, next(iter(settings))

def deltas(cell,value):
    base=value(cell['direct','D'])
    metrics={}
    for k in KINDS:
        if (k,'F0') not in cell:
            continue
        q={a:value(cell[k,a]) for a in ARMS}
        g0=q['F0']-q['I0']
        g1=q['F1']-q['I1']
        metrics[k+'/g0']=g0
        metrics[k+'/g1']=g1
        metrics[k+'/gamma']=g1-g0
        for arm in ARMS:
            metrics[k+'/'+arm+'-D']=q[arm]-base
    if 'evidence/gamma' in metrics:
        metrics['evidence_minus_proposal/gamma']=metrics['evidence/gamma']-metrics['proposal/gamma']
    return metrics

def summarize(values,clusters,draws=5000):
    # Target: a uniform prefix, not a uniform replicate. Resample whole families.
    by_cluster=defaultdict(list)
    for p in sorted(values):
        by_cluster[clusters[p][0]].append(mean(values[p]))
    means=[(sum(xs),len(xs)) for xs in by_cluster.values()]
    estimate=sum(s for s,n in means)/len(values)
    out=dict(estimate=round(estimate,8),prefixes=len(values),clusters=len(means),
             repeats_min=min(map(len,values.values())),repeats_max=max(map(len,values.values())))
    if len(means)<2:
        out['cluster_bootstrap_95']=None
        return out
    rng=random.Random(20261226)
    boot=[]
    for _ in range(draws):
        pairs=rng.choices(means,k=len(means))
        boot.append(sum(x[0] for x in pairs)/sum(x[1] for x in pairs))
    boot.sort()
    out['cluster_bootstrap_95']=[round(boot[int((draws-1)*q)],8) for q in (.025,.975)]
    out['degenerate_resampling']=math.isclose(boot[0],boot[-1])
    return out

def compute(rows,cost_weight=0.0,latency_weight=0.0,draws=5000):
    require(all(map(finite_nonnegative,(cost_weight,latency_weight))),'provide nonnegative finite weights')
    require(isinstance(draws,int) and draws>=100,'too few resamples')
    cells,clusters,setting=panels(rows)
    def utility(r):
        return r['passed']-cost_weight*r['cost']-latency_weight*r['latency_s']
    stats=defaultdict(lambda:defaultdict(list))
    for (p,rep),cell in cells.items():
        for field in ('passed','cost','latency_s','utility'):
            get=utility if field=='utility' else lambda r:r[field]
            for name,val in deltas(cell,get).items():
                stats[field+'/'+name][p].append(val)
    return dict(model=setting[1],budget=setting[0],paired_sets=len(cells),cost_weight=cost_weight,
                latency_weight=latency_weight,unit='per-prefix mean; clustered by family; descriptive only',
                effects={k:summarize(v,clusters,draws) for k,v in stats.items()})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('jsonl',type=Path,nargs='?')
    p.add_argument('--example',action='store_true',help='Print a single invented row as schema, not data')
    p.add_argument('--cost-weight',type=float,default=0)
    p.add_argument('--latency-weight',type=float,default=0)
    args=p.parse_args()
    if args.example:
        print(json.dumps(SCHEMA))
        return
    if not args.jsonl:
        p.error('supply a JSONL file of complete matched outcomes')
    with args.jsonl.open(encoding='utf-8-sig') as fp:
        report=compute((json.loads(l) for l in fp if l.strip()),args.cost_weight,args.latency_weight)
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
