"""Offline rechecking of the V3 per-turn and per-request archives."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import gzip
import hashlib
import json
import sys

from data import dump, write
from ordering import TOKENIZER
from v3_cases import evaluate, summarize, PAIRS
from v3_agents import FAN, LIGHT, ROUTER, MEMORY, MODES, SLOT, SYSTEM, preference
from v3_policy import common


def archive(p):
    with gzip.open(p,'rt',encoding='utf8') as f:
        yield from map(json.loads,f)


def verify_hash(q):
    ids=TOKENIZER.encode(q['prompt'],add_special_tokens=False).ids
    assert len(ids)==q['input_n']==q['prompt_n']+q['cache_n']
    assert hashlib.sha256(dump(ids).encode()).hexdigest()==q['sha256']
    return ids


def check_trace(dest):
    rows=archive(dest/'trace.jsonl.gz')
    pairs=Counter()
    for a,b in zip(rows,rows,strict=True):
        if a['mode']=='on':
            a,b=b,a
        assert a['mode']=='off' and b['mode']=='on' and a['case_id']==b['case_id']
        assert all(q['cache_n']==0 for q in a['requests'])
        pairs.update(sessions=1)
        for x,y in zip(a['requests'],b['requests']):
            if x['sha256']!=y['sha256']:
                continue
            assert x['prompt']==y['prompt'] and x['choices']==y['choices']
            assert x['input_n']==x['prompt_n']==y['cache_n']+y['prompt_n']
            pairs.update(same_hash=1, hit_requests=int(y['cache_n']>0),
                         same_output=int(x['text']==y['text']))
            if x['text']!=y['text']:
                pairs['changed_'+y['role']]+=1
    stats=json.loads((dest/'trace_summary.json').read_bytes())
    assert pairs['sessions']==stats['count']==500
    for k in ('same_hash','same_output'):
        assert pairs[k]==stats['request_pairing'][k]
    return pairs


def check_dialogues(dest):
    report=defaultdict(Counter)
    grouped=defaultdict(dict)
    for row in archive(dest/'dialogues.jsonl.gz'):
        mode,i,turns=row['mode'],row['index'],row['turns']
        m=report[mode]
        assert mode not in grouped[i]
        grouped[i][mode]=turns
        original=[t['score'] for t in turns]
        evaluate(i,turns)
        assert original==[t['score'] for t in turns]
        prev={}
        for t in turns:
            assert [q['role'] for q in t['requests'][:2]]==[ROUTER,MEMORY]
            evidence=preference(t['user'])
            raw=t['requests'][1]['text']
            if not evidence:
                m.update(ordinary=1,false_memory_proposals=int(raw!='无'))
                assert t['edit']=='none'
            else:
                m.update(explicit=1,matched_edits=int(raw==evidence[-1]))
            for q in t['requests']:
                r=q['role']
                assert q['slot']==SLOT[r]
                ids=verify_hash(q)
                assert q['cache_n']<=common(prev.get(r,[]),ids)
                if mode=='off':
                    assert not q['cache_n']
                prev[r]=ids
                if r not in (FAN,LIGHT):
                    assert SYSTEM[r] in q['prompt'] and '"type":"function"' not in q['prompt']
                    continue
                if mode in ('demand','off','serial','scoped','no_read'):
                    assert not set(q['view']).difference({'偏好','上次'})
                    if mode in ('demand','off','serial'):
                        assert all(k in t['user'] for k in q['view'])
                if mode=='no_read':
                    assert q['view']=={}
            if t['turn'] in (12,13):
                m.update(post_delete=1, post_delete_writes=len(t['steps']))
        # Same light request immediately before and after the user edits fan preference.
        light=[next((q for q in turns[k-1]['requests'] if q['role']==LIGHT),None) for k in (5,7)]
        if all(light):
            a,b=light
            m.update(edit_pairs=1,identical_light_prompt=int(a['sha256']==b['sha256']),
                     light_after_input=b['input_n'],light_after_prefill=b['prompt_n'])
    assert set(grouped)==set(range(len(PAIRS)))
    assert all(set(d)==set(MODES) for d in grouped.values())
    pairs={}
    for baseline in ('serial','off','early','late','scoped'):
        right='late' if baseline=='early' else 'demand'
        values=[]
        for d in grouped.values():
            values.append(tuple(sum(t['elapsed_ms'] for t in d[k]) for k in (baseline,right)))
        gains=[round(1-b/a,5) for a,b in values]
        pairs[baseline+'_vs_'+right]=dict(faster=sum(g>0 for g in gains),per_session_fraction=gains)
    return report,pairs


def check_gate(dest):
    totals = {'each':Counter(), 'selective':Counter()}
    grouped = defaultdict(dict)
    for row in archive(dest/'gate.jsonl.gz'):
        mode,index,turns = row['mode'],row['index'],row['turns']
        evaluate(index,turns)
        grouped[index][mode] = turns
        for t in turns:
            totals[mode].update(t['score'])
            totals[mode].update(turns=1, elapsed_ms=t['elapsed_ms'], requests=len(t['requests']))
            evidence=preference(t['user'])
            calls=sum(q['role']==MEMORY for q in t['requests'])
            assert calls==int(mode=='each' or bool(evidence and evidence[1] is not None))
            for q in t['requests']:
                verify_hash(q)
                totals[mode].update(memory_calls=int(q['role']==MEMORY),input_n=q['input_n'],
                                    prompt_n=q['prompt_n'],predicted_n=q['predicted_n'])
    assert len(grouped)==len(PAIRS)
    pairs=Counter()
    for g in grouped.values():
        for a,b in zip(g['each'],g['selective'],strict=True):
            pairs.update(same_actions=int(a['steps']==b['steps']),same_route=int(a['route']==b['route']))
        pairs.update(selective_faster=int(sum(t['elapsed_ms'] for t in g['each']) >
                                          sum(t['elapsed_ms'] for t in g['selective'])))
    assert dict(totals=totals,paired=pairs)==json.loads((dest/'gate.json').read_bytes())
    return pairs


def main(dest):
    raw=list(csv.DictReader((dest/'catalog.csv').open(encoding='utf-8-sig')))
    assert len(raw)==140
    assert all(int(r['input_n'])==int(r['cache_n'])+int(r['prompt_n']) for r in raw)
    assert all(int(r['cache_n'])==0 for r in raw if r['stage']=='cold')
    summary=summarize(dest)
    assert json.loads(dump(summary))==json.loads((dest/'dialogue_summary.json').read_bytes())
    stats,pairs=check_dialogues(dest)
    results=dict(trace=check_trace(dest),catalog_requests=len(raw),
                 catalog_correct=sum(r['correct']=='True' for r in raw),
                 diagnostics=stats,pairs=pairs)
    if (dest/'gate.json').exists():
        results['gate']=check_gate(dest)
    if (dest/'flip_probe.json').exists():
        probe=json.loads((dest/'flip_probe.json').read_bytes())
        assert probe['counts']['n']==results['trace']['same_hash']-results['trace']['same_output']
        for r in probe['rows']:
            assert r['cold']['sha256']==r['warm']['sha256'] and not r['cold']['cache_n']
        results['probe']=probe['counts']
    write(dest/'audit.json',results)
    print(dump(results))


if __name__=='__main__':
    main(Path(sys.argv[1]))
