"""Independent replay and bounded expert probe for mas_kv_experiment.
No edits to the source experiment. The offline replay injects archived outputs,
not fresh model predictions. --probe and --followup start a local model process.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import argparse
import json
import math
import random

import mas_kv_experiment as m

BASE = m.OUT / 'mas_kv_eval'
# Independent labels for the fixed 30-turn script. Never included in prompts.
H,L,B,N = m.HVAC,m.LIGHT,m.BODY,m.NAV
GOLD = {
    (1,4):{H:'温度23', L:'灯色蓝'},
    (1,6):{H:'风量4', L:'灯色红', B:'车窗50'},
    (1,8):{H:'温度25', N:'最快:首都机场'},
    (1,10):{H:'风量3', B:'车窗0'},
    (2,1):{H:'温度21', L:'灯色绿'},
    (2,2):{H:'温度26', L:'灯色紫'},
    (2,5):{H:'温度24', B:'车窗25', L:'灯色紫'},
    (2,7):{H:'温度22', L:'灯色黄'},
    (2,9):{B:'缺失'},
    (2,10):{N:'最短:奥林匹克公园'},
    (3,5):{H:'温度20', L:'灯色橙', B:'车窗100'},
    (3,7):{H:'风量2', B:'车窗50'},
    (3,8):{H:'温度23', L:'灯色白'},
    (3,9):{H:'风量5', N:'最快:北京南站'},
    (3,10):{L:'灯色白', B:'车窗0'},
}


def lcp(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


class OfflineAPI:
    def erase(self,slot):
        pass

    def metrics(self):
        return {}


class Replay(m.SingleLLMMultiAgentRuntime):
    def __init__(self,city,template,source):
        super().__init__(OfflineAPI(),None,city,template,m.ArchConfig(**source['config']))
        self.archived=iter((ep,t) for ep,e in enumerate(source['episodes'],1) for t in e['turns'])
        self.prev={}
        self.ids={}
        self.rows=[]
        self.batches=[]
        self.counts=Counter()

    def infer_batch(self,tasks):
        if tasks[0][0]==m.ROUTER:
            ep,t=next(self.archived)
            assert t['user']==tasks[0][1]
            self.current=(ep,t['turn'])
            self.requests=t['requests']
            self.row=dict(episode=ep,turn=t['turn'],user=t['user'],requests=[],tools=[])
            self.rows.append(self.row)
            reqs=self.requests[:2]
        else:
            reqs=self.requests[2:]
            if tasks[0][0]!=m.CHAT:
                self.batches.append((self.current,tasks))
        for task,q in zip(tasks,reqs,strict=True):
            role,clause,view,_=task
            assert role==q['role'] and q['slot']==m.SLOT_MAP[role]
            ids=self._compile_prompt(*task)[1]
            self.ids[self.current,role]=ids
            ep=self.current[0]
            old_ep,prior=self.prev.get(role,(None,[]))
            self.prev[role]=(ep,ids)
            expected=min(len(ids)-1,lcp(prior,ids)) if self.config.cache else 0
            self.counts.update(requests=1,length_agrees=int(len(ids)==q['input_n']),
                               lcp_agrees=int(expected==q['cache_n']),
                               cached=q['cache_n'],recomputed=q['prompt_n'])
            assert q['cache_n']+q['prompt_n']==q['input_n']
            if old_ep is not None and old_ep!=ep:
                self.counts['first_role_hits_after_boundary']+=q['cache_n']
            self.row['requests'].append(dict(role=role,clause=clause,view=view,text=q['text'],
                                              input=q['input_n'],cache=q['cache_n'],new=q['prompt_n']))
        return reqs,0.0

    def _execute_domain_decision(self,world,mem,role,decision,turn_idx):
        res=super()._execute_domain_decision(world,mem,role,decision,turn_idx)
        self.row['tools'].extend(dict(name=t['name'],args=t['kwargs']) for t in res)
        return res

    def audit(self,source,episodes):
        replica=self.run_all_episodes(episodes)
        assert next(self.archived,None) is None
        times=[]
        rows=iter(self.rows)
        for i,(arch,rep) in enumerate(zip(source['episodes'],replica['episodes'],strict=True),1):
            for a,b in zip(arch['turns'],rep['turns'],strict=True):
                row=next(rows)
                for k in ('reply','route_tag','mem_tag','actual_kind','passed','tools_called','observed_state'):
                    assert a[k]==b[k],(i,a['turn'],k,a[k],b[k])
                times.append(a['turn_wall_ms'])
                key=(i,a['turn'])
                expected=GOLD.get(key,{})
                kind=a['expect_kind']
                if kind=='control':
                    assert set(expected)==set(episodes[i-1]['turns'][a['turn']-1]['expect_domains'])
                if expected:
                    route=set(m.ROUTE_TARGETS.get(a['route_tag'],()))
                    decision={q['role']:q['text'] for q in a['requests'][2:]}
                    local_route_ok=route==set(expected)
                    self.counts.update(omitted=len(expected.keys()-route),extra=len(route-expected.keys()),
                                       expected_experts=len(expected),issued_experts=len(decision),
                                       relevant_correct=sum(decision.get(r)==v for r,v in expected.items()))
                else:
                    local_route_ok=a['route_tag']==dict(memory_update=m.MEMORY,memory_delete=m.MEMORY,
                                                      chat=m.CHAT,stop='停止')[kind]
                self.counts.update(route_exact=int(local_route_ok),passed=int(a['passed']),
                                   false_memory_proposals=int(not kind.startswith('memory') and a['mem_tag']!='无'))
                row.update(passed=a['passed'],route_exact=local_route_ok,expected=expected,
                           actual_kind=a['actual_kind'],state=a['observed_state'])
        self.counts['p95_nearest_rank_ms']=sorted(times)[math.ceil(.95*len(times))-1]
        return dict(metrics=self.counts,turns=self.rows)


def replay():
    data=json.loads((BASE/'ablation_details.json').read_bytes())
    summary=json.loads((BASE/'summary.json').read_bytes())
    tpl=json.loads((m.OUT/'v3/trace_summary.json').read_bytes())['template']
    city=m.City.load()
    episodes=m.build_evaluation_episodes()
    results,rt={},{}
    for name,src in data.items():
        tag=name[:2]
        rt[tag]=Replay(city,tpl,src)
        results[tag]=rt[tag].audit(src,episodes)
    totals={}
    for left,right in [('M1','M4'),('M2','M3'),('M3','M5'),('M4','M5')]:
        x,y=rt[left],rt[right]
        a,b=x.ids,y.ids
        both=a.keys() & b.keys()
        totals[left+'_'+right]=dict(intersection=len(both),same_reconstructed_ids=sum(a[k]==b[k] for k in both),
            same_proposed_text_by_turn=sum([q['text'] for q in u['requests']]==[q['text'] for q in v['requests']]
                                          for u,v in zip(x.rows,y.rows,strict=True)),
            same_tools_and_args_by_turn=sum(u['tools']==v['tools'] for u,v in zip(x.rows,y.rows,strict=True)))
    stored=summary['catalog_role_audit']['role_profiles']
    now=m.analyze_all_role_profiles(tpl)['role_profiles']
    profiles={x['role']:[x['static_system_header_tokens'],y['static_system_header_tokens']]
              for x,y in zip(stored,now,strict=True)}
    return dict(profiles_stored_current=profiles,pairs=totals,arms=results),rt['M5']


def field_view(role,clause,view):
    if role!=H:
        return view
    keys=[k for k in ('温度','风量') if k in clause]
    if len(keys)!=1:
        return view
    return {cat:{keys[0]:record[keys[0]]} for cat,record in view.items() if keys[0] in record}


def placement(ref):
    """Counterfactual text layout on the same 32 subagent calls and frozen memory."""
    modes={'early':'early_global','late':'late_global','late_filtered':'late_global','pp':'pp_dgm'}
    rt={k:m.SingleLLMMultiAgentRuntime(None,None,None,ref.template,m.ArchConfig(k,True,True,v))
        for k,v in modes.items()}
    last={k:{} for k in modes}
    totals={k:Counter() for k in modes}
    for row in ref.rows:
        t=row['turn']
        if t==1:
            memory=m.PrefixPreservingMemoryOrganizer()
        if row['actual_kind'].startswith('memory'):
            memory.apply_memory_tag(row['requests'][1]['text'],t)
        for q in row['requests'][2:]:
            role,clause=q['role'],q['clause']
            if role not in m.ACTIVE_SUBAGENTS:
                continue
            for k,v in modes.items():
                view=memory.build_subagent_memory_view(role,clause,'pp_dgm' if k=='late_filtered' else v)
                ids=rt[k]._compile_prompt(role,clause,view)[1]
                if k=='pp':
                    assert ids==ref.ids[(row['episode'],t),role]
                hit=min(len(ids)-1,lcp(last[k].get(role,[]),ids))
                last[k][role]=ids
                totals[k].update(calls=1,input=len(ids),hit=hit,new=len(ids)-hit)
        for tool in row['tools']:
            name,kw=tool['name'],tool['args']
            if name=='set_climate_temperature':
                memory.record_execution(H,'温度',str(kw['temperature']),t)
            elif name=='set_fan_speed':
                memory.record_execution(H,'风量',str(kw['level']),t)
            elif name=='set_ambient_lights':
                color=next(c for c,v in m.COLOR_MAP.items() if v==kw['lightcolor'])
                memory.record_execution(L,'灯色',color,t)
            elif name=='open_close_window':
                memory.record_execution(B,'车窗',str(kw['percentage']),t)
            elif name=='get_location_id_by_location_name':
                memory.record_execution(N,'目的地',kw['location'],t)
    return totals


def slot_controls(template):
    """Add pin+LRU and pin+length arms to the original deterministic offline workload."""
    from data import sample
    from retrieve import Catalog
    rng=random.Random(314159)
    catalog=Catalog()
    requests=[]
    widths=Counter()
    for case in sample(314159)[:100]:
        for user in case['user_turns']:
            dom=catalog.query(user)['domains']
            widths[len(dom)]+=1
            requests.extend([m.ROUTER,m.MEMORY,*dom])
            if rng.random()<.2:
                requests.extend([m.ROUTER,m.MEMORY,m.CHAT])
    ids={}
    for r in (m.ROUTER,m.MEMORY,m.CHAT)+m.ALL_SUBAGENTS:
        s=m.ROLE_SYSTEM_PROMPTS.get(r,'你是座舱'+r+'子智能体。')
        if r in m.ALL_SUBAGENTS:
            s+='\n'+m.build_domain_catalog(r)
        ids[r]=m.TOKENIZER.encode(template.split('SYSTEM_BLOCK')[0]+s,add_special_tokens=False).ids
    base=json.loads((BASE/'summary.json').read_bytes())['slot_constrained_simulation']
    assert len(requests)==base['total_agent_invocations']
    out={}
    for row in base['slot_budget_comparison']:
        slots=row['physical_slots']
        out.setdefault(slots,{})[row['policy']]=row['static_cached_tokens']
        for name in ['lru','pin_lru','pin_length']:
            live={}
            hits=0
            for i,r in enumerate(requests):
                if r in live:
                    hits+=len(ids[r])
                elif len(live)==slots:
                    choices=[k for k in live if name=='lru' or k not in (m.ROUTER,m.MEMORY)]
                    drop=min(choices,key=lambda k:(len(ids[k]) if name=='pin_length' else 0,live[k]))
                    hits+=lcp(ids[drop],ids[r])
                    del live[drop]
                live[r]=i
            out[slots][name]=hits
        if 'naive_lru' in out[slots]:
            assert out[slots]['lru']==out[slots]['naive_lru']
    return dict(widths=widths,input_tokens=row['total_input_tokens'],cached_tokens=out)


def probe(reference,dest,n,followup=False):
    """Frozen jobs and memory, no simulated writes, no new routing. Each arm starts cold."""
    controls=(['directory','body_directory','compact'] if followup else
              ['directory','directory_field','compact','compact_field'])
    rng=random.Random(314159)
    results=[]
    with m.server(dest,slots=7,metrics=True) as api,ThreadPoolExecutor(max_workers=4) as pool:
        tpl=api.template('SYSTEM_BLOCK','USER_BLOCK')
        assert tpl==reference.template
        runtime=m.SingleLLMMultiAgentRuntime(api,pool,reference.city,tpl,reference.config)
        for rep in range(n):
            for arm in rng.sample(controls,len(controls)):
                for slot in m.SLOT_MAP.values():
                    api.erase(slot)
                counts=Counter()
                requests=[]
                def submit(task):
                    r,clause,view,hist=task
                    if arm.endswith('_field'):
                        view=field_view(r,clause,view)
                    prompt,ids,grammar,limit=runtime._compile_prompt(r,clause,view,hist)
                    if arm.startswith('compact') or (arm=='body_directory' and r!=B):
                        cat=m.build_domain_catalog(r)
                        assert prompt.count(cat)==1
                        prompt=prompt.replace(cat,'',1)
                        ids=m.TOKENIZER.encode(prompt,add_special_tokens=False).ids
                    res=api.run(ids,grammar,n=limit,slot=m.SLOT_MAP[r],cache=True)
                    return dict(role=r,clause=clause,view=view,**res)
                for key,tasks in reference.batches:
                    t0=m.time.perf_counter()
                    futures=[pool.submit(submit,task) for task in tasks]
                    replies=[f.result() for f in futures]
                    counts['stage2_ms']+=(m.time.perf_counter()-t0)*1000
                    for q in replies:
                        target=GOLD[key].get(q['role'])
                        counts.update(calls=1,input_n=q['input_n'],cache_n=q['cache_n'],prompt_n=q['prompt_n'],
                                      relevant=int(target is not None),correct=int(target==q['text'].strip()))
                        requests.append(dict(episode=key[0],turn=key[1],target=target,**q))
                results.append(dict(arm=arm,rep=rep,stats=counts,requests=requests))
                m.write(dest/'progress.json',dict(complete_arms=len(results),runs=results))
                print(arm,rep,dict(counts),flush=True)
    return dict(note='Stage two only. Frozen M5 traffic. Exclude spurious dispatches from label accuracy.',
                repeats=n,median={arm:{k:median(rec['stats'][k] for rec in results if rec['arm']==arm)
                                    for k in results[0]['stats']} for arm in controls},runs=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--followup',action='store_true',help='Compare the post-hoc body-only directory to both controls')
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    report,reference=replay()
    m.write(args.out/'replay.json',report)
    m.write(args.out/'sensitivity.json',dict(placement=placement(reference),slots=slot_controls(reference.template)))
    for name,r in report['arms'].items():
        print(name,r['metrics'])
    print(report['pairs'])
    if args.probe or args.followup:
        assert args.repeats>0 and reference.counts['length_agrees']==reference.counts['requests']
        m.write(args.out/'experts.json',probe(reference,args.out,args.repeats,args.followup))
