"""Controlled, unlimited-context token replay, not engine or model measurements."""
from array import array
from collections import Counter,defaultdict
from functools import lru_cache
import itertools,json,math,statistics
from data import WF,DATA,OUT,SEEDS,SKILLS,TOOLS,LINKS,sample,lines,dump,write,dev_stats
from ordering import order_skills,TOKENIZER,length
from retrieve import D
from score import quant

POLICY=(WF/'provenance/car_bench_policy.md').read_text(encoding='utf8')
G=POLICY.replace('{{placeholder_location_based_on_task_context_init_config}}','[see live location_name]').replace(
    '{{placeholder_datetime_based_on_task_context_init_config}}','[see live clock]')
FULL={s:'执行域 '+D[s]+'\n'+body+'\n' for s,body in SKILLS.items()}
def encode(x):
    return array('I',TOKENIZER.encode(x,add_special_tokens=False).ids)
def lcp(a,b):
    n=min(len(a),len(b))
    k=0
    # Array slices compare in native code. First mismatch always ends the match.
    while k+512<=n and a[k:k+512]==b[k:k+512]:k+=512
    while k<n and a[k]==b[k]:k+=1
    return k
@lru_cache(maxsize=1600)
def system_text(order,tools_first):
    schema=dump([TOOLS[i] for i in sorted({x for s in order for x in LINKS[s]})])+'\n'
    text=''.join(FULL[s] for s in order)
    return '<|im_start|>system\n'+G+'\n'+(schema+text if tools_first else text+schema)+'<|im_end|>'
@lru_cache(maxsize=1600)
def prefix(order,tools_first=False):return encode(system_text(order,tools_first))
def tail(data):return '\n<|im_start|>user\n'+data+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
def load_variants():
    wanted={c['case_id'] for seed in SEEDS for c in sample(seed)}
    # Keep only selected utterances and observed receipts, no 230 MB array expansion.
    dec=json.JSONDecoder()
    z={}
    with (DATA/'dialogues_codex_5000.json').open(encoding='utf8') as fh:
        buf=''
        while True:
            chunk=fh.read(1<<20)
            buf+=chunk
            pos=0
            while True:
                while pos<len(buf) and buf[pos] in ' \r\n\t[,':pos+=1
                if pos>=len(buf) or buf[pos]==']':break
                try:row,pos=dec.raw_decode(buf,pos)
                except ValueError:break
                if row['task_id'] in wanted:
                    z[row['task_id']]=[dict(input=v['input'],skills=v['skills'],reply=v['reference_reply'],
                      steps=[[a['name'],a['kwargs'],b] for a,b in zip(v['calls'],v['expected_results'],strict=True)])
                      for v in row['turns']]
            buf=buf[pos:]
            if not chunk:break
    assert z.keys()==wanted
    return z

def tails_for(case,turns):
    # A typed event log, always in the user channel, shared by all permutations.
    # No generation paths are inserted. One request before each call plus a reply request.
    log=dump(case['public_context'])+'\n'
    for t,turn in enumerate(turns):
        assert case['user_turns'][t]==turn['input']
        log+=dump(['request',turn['input']])+'\n'
        tails=[tail(log)]
        for step in turn['steps']:
            log+=dump(['tool']+step)+'\n'
            tails.append(tail(log))
        yield tails
        log+=dump(['answer',turn['reply']])+'\n'

def transition(prev,start,prior_tail,cur_tail):
    if prev is None:return 0
    if prev==start:return len(start)+lcp(prior_tail,cur_tail)
    return lcp(prev,start)

def one(seed,variants):
    folder=OUT/str(seed)
    freq,trans=dev_stats()
    rag={(r['id'],r['turn']):r['soft'] for r in lines(folder/'retrieval.jsonl')}
    modes=['tools_first','alpha','frequency','index','sticky','joint']
    stats=defaultdict(Counter)
    lengths=defaultdict(list)
    summary=Counter()
    out=(folder/'replay_cases.jsonl').open('w',encoding='utf8')
    samples=sample(seed)
    for j,c in enumerate(samples):
        turns=variants[c['case_id']]
        prev_sets=None
        details={'id':c['case_id']}
        compiled=[]
        for t,ts in enumerate(tails_for(c,turns)):
            tail_ids=[encode(v) for v in ts]
            if j<10:
                order=tuple(sorted(turns[t]['skills']))
                assert encode(system_text(order,False)+ts[0])==prefix(order)+tail_ids[0]
            compiled.append((tail_ids,sum(lcp(a,b) for a,b in zip(tail_ids,tail_ids[1:]))))
            cur=set(turns[t]['skills'])
            summary['multi_skill']+=int(len(cur)>1)
            if prev_sets is not None:
                summary['transitions']+=1
                summary['same_set']+=int(prev_sets==cur)
                summary['overlap']+=int(bool(prev_sets&cur))
                summary['partial_overlap']+=int(prev_sets!=cur and bool(prev_sets&cur))
            prev_sets=cur
        for source in ('gold','retrieved'):
            history={m:((),None) for m in modes}
            prevtail=None
            oracle=[(None,0)]
            per=defaultdict(Counter)
            for t,v in enumerate(turns):
                ids,within=compiled[t]
                names=tuple(sorted(v['skills'] if source=='gold' else rag[c['case_id'],t]))
                ranked=sorted(names,key=lambda s:(-freq[s],s))
                future=trans.get(names,{})
                def rate(s):
                    f=sum(k for u,k in future.items() if s in u)
                    return length(FULL[s])*f/max(sum(future.values())-f,1.e-6)
                starts=[]
                for mode in modes:
                    old,prev=history[mode]
                    if mode=='index':order=sorted(ranked,key=rate,reverse=True)
                    elif mode=='tools_first':order=ranked
                    else:order=order_skills(mode,old,names,freq,trans,FULL)
                    assert sorted(order)==list(names)
                    key=source+'_'+mode
                    start=prefix(tuple(order),mode=='tools_first')
                    n=len(start)
                    val=transition(prev,start,prevtail,ids[0])
                    total=sum(n+len(x) for x in ids)
                    hit=val+(len(ids)-1)*n+within
                    history[mode]=(order,start)
                    per[key].update(prompt_tokens=total,hit=hit,uncached=total-hit,first_hits=val,
                                requests=len(ids),first_input=n+len(ids[0]),first_uncached=n+len(ids[0])-val)
                    if mode=='joint':
                        lengths[source].extend(n+len(x) for x in ids)
                        summary[source+'_known_sets']+=int(bool(future))
                # exact sequence oracle for the restricted, single-slot, non-tools-first permutations
                if source=='gold':
                    for order in itertools.permutations(names):
                        start=prefix(order)
                        cost=sum(map(len,ids))+len(start)-within
                        best=min(x-transition(old,start,prevtail,ids[0]) for old,x in oracle)
                        starts.append((start,cost+best))
                    oracle=starts
                prevtail=ids[-1]
            for key,z in per.items():
                stats[key].update(z)
                details[key]=z['uncached']
            if source=='gold':
                opt=min(x for _,x in oracle)
                assert opt<=per['gold_joint']['uncached']
                stats['gold_oracle']['uncached']+=opt
                details['gold_oracle']=opt
        out.write(dump(details)+'\n')
    out.close()
    for k,v in stats.items():
        if k.endswith('_oracle'):continue
        v['hit_rate']=v['hit']/v['prompt_tokens']
    lens={k:dict(p50=quant(a,.50),p95=quant(a,.95),max=max(a),
                over8192=sum(x>8192 for x in a),over16384=sum(x>16384 for x in a),over32768=sum(x>32768 for x in a))
          for k,a in lengths.items()}
    data=dict(seed=seed,summary=summary,lengths=lens,costs=stats,
        skill_tokens={s:length(body) for s,body in SKILLS.items()})
    write(folder/'replay.json',data)
    print(seed,dict(summary),lens,{k:v['uncached'] for k,v in stats.items()},flush=True)
if __name__=='__main__':
    variants=load_variants()
    for seed in SEEDS:one(seed,variants)
