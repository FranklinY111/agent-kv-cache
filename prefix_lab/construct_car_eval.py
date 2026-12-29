"""Paired transfer evaluation on a 700-dialogue holdout. No tool is executed."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache
import csv
import json
import numpy as np

from construct_car import (HOME,OLD,LIMIT,source_car,stream_car,read,write,definitions,
                           materialize,source_hashes)
from integrated_kv import lcp
from integrated_stats import Bootstrap,paired,describe

ARMS = ('joint','strict_scope','no_affinity','no_sequence','nocopy','replicate','no_resident')
PAIRS = [('joint',k) for k in ('independent','frequency','prior_tree','joint_flat','no_affinity','no_sequence',
          'nocopy','replicate','strict_scope','no_resident')]
PAIRS += [('strict_scope',k) for k in ('independent','prior_tree','frequency')]+[('replicate','strict_scope')]


def read_banks(c):
    out,cert = {},{}
    reads,orphan,eligible,cross = definitions(c)
    for tag in ARMS:
        p = read(HOME/(tag+'.json'))
        assert p['signature']==source_hashes() and p['documents']==c.docs
        out[tag] = p['paths']
        cert[tag] = p['certificate']
    flat,prior,ind,frequency = [],[],[],[]
    previous = read(OLD/'joint'/'tree.json')['paths']
    count = c.allowed.sum(1)
    for j,doc in enumerate(c.docs):
        keys = out['joint'][j]
        flat.append(['root',f'p{j}',*[k for k in keys[1:-1] if k!=f'p{j}'],'end'])
        ts = list(map(int,np.flatnonzero(c.allowed[:,j])))
        ind.append(['root',f'p{j}',*[f't{i}' for i in ts],'end'])
        order = sorted(ts,key=lambda i:(-count[i],i))
        frequency.append(['root',*[f't{i}' for i in order],f'p{j}','end'])
        raw = previous[doc]
        arm = ['root']
        for k in raw:
            if k.startswith('t:car.'):
                arm.append('t'+str(c.names.index(k.split('.',1)[1])))
            elif k=='d:'+doc:
                arm.append(f'p{j}')
        arm.append('end')
        assert set(arm)==set(ind[-1])
        prior.append(arm)
    out.update(independent=ind,frequency=frequency,prior_tree=prior,joint_flat=flat)
    for tag,paths in out.items():
        for j,path in enumerate(paths):
            assert set(ind[j])<=set(path)
            if tag in ('frequency','prior_tree','strict_scope'):
                assert set(ind[j])==set(path)
    return out,cert


class Bank:
    def __init__(self,c,paths):
        self.c,self.paths = c,paths
        self.n = len(c.docs)
        self.ids = [materialize(c,path) for path in paths]
        self.sizes = list(map(len,self.ids))
        assert max(self.sizes)<=LIMIT
        self.docs = [{int(k[1:]) for k in path if k.startswith('p')} for path in paths]
        self.tools = [{int(k[1:]) for k in path if k.startswith('t')} for path in paths]
        self.off = [x-set(np.flatnonzero(c.allowed[:,j])) for j,x in enumerate(self.tools)]
        reads = definitions(c)[0]
        self.nonread = [sum(c.names[t] not in reads for t in extra) for extra in self.off]
        self.common = [[lcp(x,y) for y in self.ids] for x in self.ids]+[[0]*self.n]
        self.hit_doc,self.hit_tool = np.zeros((2,self.n+1,self.n),int)
        for i in range(self.n):
            for j,row in enumerate(paths):
                n = self.common[i][j]
                for k in row:
                    z = min(n,c.size[k])
                    if k.startswith('t'):self.hit_tool[i,j] += z
                    if k.startswith('p'):self.hit_doc[i,j] += z
                    n -= z
                    if n==0:break
        self.doc_len = [sum(c.size[f'p{d}'] for d in ds) for ds in self.docs]
        self.tool_len = [sum(c.size[f't{t}'] for t in ts) for ts in self.tools]

    def footprint(self):
        unique = sorted(set(self.ids))
        stored = sum(len(x)-(lcp(x,unique[j-1]) if j>0 else 0) for j,x in enumerate(unique))
        return dict(peak=max(self.sizes),trie=stored,leaves=len(self.ids),distinct=len(unique),
                    extra_definitions=sum(map(len,self.off)),extra_nonread=sum(self.nonread),
                    extra_sops=sum(map(len,self.docs))-self.n,
                    paths=[dict(skill=self.c.docs[j],length=self.sizes[j],
                       tools=len(self.tools[j]),available=int(self.c.allowed[:,j].sum()),
                       extra=sorted(self.c.names[i] for i in self.off[j]),
                       docs=sorted(self.c.docs[i] for i in self.docs[j])) for j in range(self.n)])

    def row(self,i,j):
        switch = i>=0 and i!=j
        hit = self.common[i][j]
        return Counter(count=1,transitions=int(i>=0),switch=int(switch),cold=int(i<0),
                       catalog=self.sizes[j],fresh=self.sizes[j]-hit,hit=hit,
                       switch_load=self.sizes[j]*switch, switch_hit=hit*switch,
                       tool_lcp=int(self.hit_tool[i,j])*switch,doc_lcp=int(self.hit_doc[i,j])*switch,
                       doc_load=self.doc_len[j],tool_load=self.tool_len[j],
                       doc_fresh=self.doc_len[j]-int(self.hit_doc[i,j]),tool_fresh=self.tool_len[j]-int(self.hit_tool[i,j]),
                       visible=len(self.tools[j]),permitted=int(self.c.allowed[:,j].sum()),
                       visible_extra=len(self.off[j]),nonread_extra=self.nonread[j],docs=len(self.docs[j]),
                       overflow8=int(self.sizes[j]>8192),overflow12=int(self.sizes[j]>12288))


def forecast(c):
    # Logged public-text router predictions, made without the reference labels.
    # Replay all selected branches once per turn in the recorded rank order.
    z = read(OLD/'joint'/'workload'/'main.json')
    ids = read(OLD/'split.json')['pool']
    rows = defaultdict(list)
    total = 0
    for rec in z:
        if rec['domain']!='car':continue
        task,turn = rec['id'][4:].rsplit('-v1-',1)
        try:
            chosen = [c.docs.index(s) for s in rec['pred'] if s in c.docs]
        except ValueError:
            chosen = []
        rows[task].append((int(turn),chosen,rec['seen_utterance']))
        total += 1
    assert set(rows)==set(ids)
    from data import refs
    tasks = refs(set(ids))
    out = []
    for task in ids:
        observed = []
        actual = tasks[task]['turns']
        for (j,chosen,seen),turn in zip(sorted(rows[task]),actual,strict=True):
            assert len(observed)==j
            gold = {c.docs.index(s) for s in turn['skills']}
            calls = [(c.docs.index(x['skill']),c.names.index(x['name'])) for x in turn['calls']]
            observed.append((chosen,seen,gold,calls))
        out.append((task,observed))
    return out


def rollout(c,bank,jobs,mode):
    records = []
    for task,seq in jobs:
        prior = -1
        r = Counter(episode=1)
        for step in seq:
            if mode=='reference':
                j,t = step
                assert t in bank.tools[j] and j in bank.docs[j]
                chosen = [j]
            else:
                chosen,seen,gold,calls = step
                required = set(chosen)
                shown = set().union(*(bank.docs[j] for j in chosen))
                reach = set().union(*(bank.tools[j] for j in chosen))
                eligible = set().union(*(set(np.flatnonzero(c.allowed[:,j])) for j in chosen))
                j0,t0 = calls[0]
                got = gold<=required
                r.update(turns=1,rejected=int(not chosen),novel=int(not seen),
                         selected=int(got),selected_novel=int(got and not seen),
                         text_ok=int(gold<=shown),text_novel=int(gold<=shown and not seen),
                         tool_ok=int(t0 in eligible),tool_shown=int(t0 in reach),
                         triple=int(j0 in required and t0 in eligible and j0 in shown),
                         all_permitted=int(all(j in required and t in eligible for j,t in calls)))
            for j in chosen:
                r.update(bank.row(prior,j))
                prior = j
        records.append(r)
    return records


def eval_mode(c,banks,mode,jobs):
    paired_keys = [('car',task) for task,_ in jobs]
    boot = Bootstrap(paired_keys)
    methods,results = {},{}
    for tag,bank in banks.items():
        es = rollout(c,bank,jobs,mode)
        total = Counter()
        for row in es:total.update(row)
        x = lambda k:np.asarray([a[k] for a in es])
        z = {k:boot.fit(x(k),x('count')) for k in
             ('catalog','fresh','visible','permitted','visible_extra','nonread_extra','docs',
              'doc_load','tool_load','doc_fresh','tool_fresh')}
        z.update(fresh_episode=boot.fit(x('fresh')),lcp_on_switch=boot.fit(x('switch_hit'),x('switch')),
                 tool_lcp=boot.fit(x('tool_lcp'),x('switch')),doc_lcp=boot.fit(x('doc_lcp'),x('switch')),
                 lcp_pct=boot.fit(x('switch_hit'),x('switch_load'),100.))
        if mode=='forecast':
            z.update({k:boot.fit(x(k),x('turns'),100.) for k in ('selected','text_ok','tool_ok','tool_shown',
                                                                  'triple','all_permitted')})
            z.update(text_novel=boot.fit(x('text_novel'),x('novel'),100.),
                     selected_novel=boot.fit(x('selected_novel'),x('novel'),100.),
                     fresh_turn=boot.fit(x('fresh'),x('turns')))
        methods[tag] = z
        results[tag] = dict(totals=dict(total),metrics={k:v.as_json() for k,v in z.items()})
        print(mode,tag,total['count'],*(round(z[k].mean,2) for k in
                         ('catalog','fresh','lcp_on_switch','docs','visible','nonread_extra')),flush=True)
    pairs = paired(methods,PAIRS,('catalog','fresh','fresh_episode','visible','docs','doc_fresh','tool_fresh','fresh_turn'),
                   ('tool_lcp','doc_lcp','lcp_on_switch','lcp_pct','text_ok','text_novel'))
    return dict(arms=results,pairs=pairs,episodes=len(jobs))


def nav(c,banks):
    docs = [c.docs.index(k) for k in ('navigation-start','navigation-add-waypoint','navigation-replace-waypoint')]
    data = {}
    for tag,b in banks.items():
        rows = []
        for i,j in zip([-1]+docs,docs):
            shared = []
            if i>=0:
                for left,right in zip(b.paths[i],b.paths[j]):
                    if left!=right:break
                    if left.startswith('t'):
                        shared.append(c.names[int(left[1:])])
            rows.append(dict(skill=c.docs[j],static=b.sizes[j],lcp=b.common[i][j],
                             fresh=b.sizes[j]-b.common[i][j],common=shared,
                             extra=sorted(c.names[t] for t in b.off[j])))
        data[tag] = rows
    return data


def main():
    c = source_car()
    paths,cert = read_banks(c)
    banks = {k:Bank(c,a) for k,a in paths.items()}
    all_tokens = sum(c.size.values())
    results = dict(sop_tokens=sum(x['tokens'] for x in c.pack['documents']),
                   whole=all_tokens,limit=LIMIT,orphan_count=len(definitions(c)[1]),
                   cross_nonread=definitions(c)[3],certificates=cert,
                   structure={k:b.footprint() for k,b in banks.items()},navigation=nav(c,banks))
    for mode,jobs in [('reference',stream_car('pool')),('forecast',forecast(c))]:
        results[mode] = eval_mode(c,banks,mode,jobs)
    write(HOME/'heldout.json',results)
    rows = [dict(schedule=m,method=k,**{n:v['value'] if v else None for n,v in z['metrics'].items()})
            for m in ('reference','forecast') for k,z in results[m]['arms'].items()]
    with (HOME/'heldout.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,list(dict.fromkeys(k for a in rows for k in a)))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
