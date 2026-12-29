"""Held-out scoring only. No reference information is returned to the model."""
from data import sample,OUT,SEEDS,refs,lines,LINKS,write
from retrieve import D,Catalog
from collections import Counter,defaultdict
from statistics import mean
import random,math,gzip,json,hashlib
from data import dump
def quant(x,f):
    return sorted(x)[max(0,math.ceil(len(x)*f)-1)]
def skill_scores(rows):
    n=len(rows)
    allskills=Counter()
    misses=Counter()
    good=Counter()
    for k,sk,truth,tools in rows:
        allskills.update(truth)
        misses.update(truth-sk)
        good.update(truth&sk)
    exact=sum(a==g for k,a,g,t in rows)
    covered=sum(a>=g for k,a,g,t in rows)
    allowed=sum(set().union(*(set(LINKS[s]) for s in a))>=t for k,a,g,t in rows)
    fail={k for k,a,g,t in rows if not a>=g}
    ids={k for k,a,g,t in rows}
    return dict(n=n,exact=exact/n,all_required=covered/n,episode_coverage=1-len(fail)/len(ids),
                declared_tool_reach=allowed/n,skill_recall=sum(good.values())/sum(allskills.values()),
                precision=sum(good.values())/max(1,sum(len(a) for k,a,g,t in rows)),
                macro_recall=mean(good[s]/v for s,v in allskills.items()),
                selected=mean(len(a) for k,a,g,t in rows),top_misses=misses.most_common(6))
def boot(data,n=4000):
    rng=random.Random(24680)
    values=[]
    # resample entire paired episodes, never individual turns
    for _ in range(n):
        a,b=map(sum,zip(*rng.choices(data,k=len(data))))
        values.append(1-b/a if a else 0.)
    return [quant(values,.025),quant(values,.975)]
def compare(seed,stress=False):
    cases=sample(seed)
    folder=OUT/str(seed)
    ref=refs({c['supervision_id'] for c in cases})
    gold={(c['case_id'],i):v for c in cases for i,v in enumerate(ref[c['supervision_id']]['turns'])}
    retrieved={(r['id'],r['turn']):r for r in lines(folder/'retrieval.jsonl')}
    assert retrieved.keys()==gold.keys()
    arms={a:{k:v[a] for k,v in retrieved.items()} for a in ['hard1','flat','soft','top3','top5']}
    arms['union3']={k:set().union(*v['candidates']) for k,v in retrieved.items()}
    arms['gold']={k:v['skills'] for k,v in gold.items()}
    stats=dict(episodes=len(cases),turns=len(gold),unique_titles=len(set(s['title'] for s in ref.values())),
        calls=sum(len(t['calls']) for t in gold.values()),
        skill_count=len(set(s for t in gold.values() for s in t['skills'])),
        used_tools=len(set(x['name'] for t in gold.values() for x in t['calls'])),
        cross_domain=sum(len({D[s] for s in v['skills']})>1 for v in gold.values()),
        retrieval_p50_ms=quant([v['retrieval_ms'] for v in retrieved.values()],.5),
        retrieval_p95_ms=quant([v['retrieval_ms'] for v in retrieved.values()],.95),
        excluded_duplicate_turns=sum(v['exact_excluded'] for v in retrieved.values()),
        top3_set_oracle=sum(sorted(v['skills']) in retrieved[k]['candidates'] for k,v in gold.items())/len(gold))
    if stress:
        # Cross-fit diagnostic only. Known workflow label used only to remove all matching dev templates.
        stress_rows={}
        stress5={}
        for title in sorted({r['title'] for r in ref.values()}):
            idx=Catalog(exclude=title)
            for c in cases:
                if ref[c['supervision_id']]['title']!=title:continue
                for t,u in enumerate(c['user_turns']):
                    v=idx.query(u)
                    stress_rows[c['case_id'],t]=v['soft']
                    stress5[c['case_id'],t]=v['top5']
        arms['exclude_family_stress']=stress_rows
        arms['exclude_family_top5']=stress5
    router=folder/'router'/'responses.jsonl'
    if router.exists():
        raw=list(lines(router))
        if len(raw)==len(gold):
            arms['qwen_direct']={(r['id'],r['turn']):r['output'] for r in raw}
            stats['router_truncated']=sum(r['truncated'] for r in raw)
    paired=folder/'paired_frequency_joint_rerank'
    if (paired/'responses.jsonl').exists():
        raw=list(lines(paired/'responses.jsonl'))
        if len(raw)==3*len(gold):
            bymode={mode:{(r['id'],r['turn']):r for r in raw if r['mode']==mode}
                    for mode in ('frequency','joint','rerank')}
            with gzip.open(paired/'inputs.jsonl.gz','rt',encoding='utf8') as f:
                seen=set()
                for l in f:
                    cid,mode,t,ids=json.loads(l)
                    assert hashlib.sha256(dump(ids).encode()).hexdigest()==bymode[mode][cid,t]['sha256']
                    seen.add((cid,mode,t))
                assert len(seen)==len(raw)
            arms['rag_qwen']={k:r['output'] for k,r in bymode['rerank'].items()}
            stats['native']={}
            per={}
            for mode,rows in bymode.items():
                assert rows.keys()==gold.keys()
                v=list(rows.values())
                z={k:sum(r[k] for r in v) for k in ['prompt_n','input_n','cache_n','predicted_n','prompt_ms','predicted_ms','wall_ms','prep_ms','truncated']}
                z['hit_rate']=z['cache_n']/z['input_n']
                z['ttft_p50_ms']=quant([r['ttft_ms'] for r in v],.50)
                z['ttft_p95_ms']=quant([r['ttft_ms'] for r in v],.95)
                z['ttft_total_ms']=sum(r['ttft_ms'] for r in v)
                if mode!='rerank':
                    expect={k:[c['name'] for c in t['calls']] for k,t in gold.items()}
                    z['first_correct']=sum(r['output'][:1]==expect[k][:1] for k,r in rows.items())
                    z['exact_correct']=sum(not r['truncated'] and r['output']==expect[k] for k,r in rows.items())
                    z['bag_correct']=sum(not r['truncated'] and Counter(r['output'])==Counter(expect[k]) for k,r in rows.items())
                    z['episode_correct']=len(cases)-len({k[0] for k,r in rows.items() if r['truncated'] or r['output']!=expect[k]})
                    per[mode]=defaultdict(Counter)
                    for (cid,t),r in rows.items():
                        assert set(r['order'])==set(arms['soft'][cid,t])
                        per[mode][cid].update({k:r[k] for k in ['prompt_n','prompt_ms','wall_ms','ttft_ms','prep_ms']})
                        per[mode][cid]['total']=per[mode][cid]['wall_ms']+per[mode][cid]['prep_ms']
                stats['native'][mode]=z
            a,b=bymode['frequency'],bymode['joint']
            stats['pair']=dict(changed_order=sum(a[k]['order']!=b[k]['order'] for k in a),
                               changed_output=sum(a[k]['output']!=b[k]['output'] for k in a),
                               changed_prompt=sum(a[k]['sha256']!=b[k]['sha256'] for k in a))
            stats['pair']['reduction_ci95']={k:boot([(per['frequency'][cid][k],per['joint'][cid][k])
                   for cid in per['frequency']]) for k in ['prompt_n','prompt_ms','ttft_ms','total']}
    stats['routing']={}
    stats['soft_flat_disagreements']=sum(set(arms['flat'][k])!=set(arms['soft'][k]) for k in gold)
    stats['multi_domain_ceiling_top1']=1-stats['cross_domain']/len(gold)
    stats['group_histogram']=dict(Counter(len({D[s] for s in t['skills']}) for t in gold.values()))
    stats['candidate_top5_avg_domains']=mean(len({D[s] for s in r['top5']}) for r in retrieved.values())
    for name,picks in arms.items():
        assert picks.keys()==gold.keys()
        stats['routing'][name]=skill_scores([(k[0],set(picks[k]),set(t['skills']),{x['name'] for x in t['calls']}) for k,t in gold.items()])
    write(folder/'scores.json',stats)
    print(seed,stats['cross_domain'],stats['excluded_duplicate_turns'],stats['top3_set_oracle'])
    for name,z in stats['routing'].items():
        print(name,*[round(z[k],4) for k in ['exact','all_required','episode_coverage','declared_tool_reach','selected']])
    if 'native' in stats:print(stats['native'],stats['pair'])
if __name__=='__main__':
    for seed in SEEDS:compare(seed,stress=seed==SEEDS[0])
