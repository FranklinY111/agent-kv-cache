"""Validate the complete paired logs and report descriptive contrasts (standard library only)."""
import json, random
from collections import Counter
from pathlib import Path
from statistics import mean
import probe, probe_choices
from audit import HERE, results

def bootstrap(cluster_diffs):
    rng = random.Random(20261226)
    n = len(cluster_diffs)
    draws = sorted(sum(rng.choices(cluster_diffs,k=n))/n for _ in range(10000))
    return [round(100*draws[i],2) for i in (249,9749)]

def summarize(folder,experiment):
    population = experiment.manifest()
    conditions = list(experiment.CONDITIONS)
    meta = json.loads((folder/'run.json').read_bytes())
    assert meta['samples']==len(population) and meta['model_sha']==probe.MODEL_HASH
    assert meta['script_sha']==probe.sha(Path(experiment.__file__))
    if experiment is probe_choices:
        assert meta['base_script_sha']==probe.sha(Path(probe.__file__))
    rows = [json.loads(s) for s in (folder/'rows.jsonl').read_text(encoding='utf8').splitlines()]
    raw = {(r['group'],r['condition']):r for r in rows}
    assert len(raw)==len(rows)==len(population), "Incomplete or duplicate conditions"
    groups = sorted(set(r['group'] for r in rows))
    assert len(conditions)*len(groups)==len(rows)
    table={m:{} for m in probe.MODES}
    sep=',' if experiment is probe_choices else ''
    for case in population:
        key = (case['group'],case['condition'])
        r = raw[key]
        assert all(r[k]==case[k] for k in ['group','condition','changed','pids','gold'])
        assert set(r['calls'])==set(probe.MODES)
        assert r['calls']['inline'][0]==r['calls']['fresh'][0]
        for mode,calls in r['calls'].items():
            assert len(calls)==(1 if mode=='joint' else 2)
            assert all(v['input']==v['eval_input']>0 and v['cache']==0 and v['output']>0 for v in calls)
            val=sep.join(v['value'] for v in calls)
            if sep:
                assert len(val.split(sep))==2 and set(val.split(sep))<=set(probe_choices.WORDS)
            else:
                assert len(val)==2 and set(val)<=set('ABCDEFGHIJKLMNOPQRSTX')
            table[mode][key]=dict(pred=val,correct=int(val==r['gold']),
                                  inputs=sum(v['input'] for v in calls),outputs=sum(v['output'] for v in calls))
    # The identical first inline/fresh call is shared once. Other equal prompts
    # across cases are re-run. Logical charges per mode remain unchanged.
    prompts={call['prompt_hash'] for row in rows for calls in row['calls'].values() for call in calls}
    report=dict(scope='Synthetic decisions, fixed preprocessing, no user simulator or tool loop, no learned routing.',
                n_pairs=len(groups),n_cases=len(rows),n_model_requests=len(rows)*6,
                distinct_prompt_texts=len(prompts),modes={},edges={})
    for mode,rec in table.items():
        pred=Counter(x['pred'] for x in rec.values())
        report['modes'][mode]=dict(
            n_both_correct=sum(r['correct'] for r in rec.values()),
            both_correct_pct=round(100*mean(r['correct'] for r in rec.values()),2),
            by_condition={c:sum(rec[g,c]['correct'] for g in groups) for c in conditions},
            both_counterfactuals_correct=sum(rec[g,'fallback']['correct']*rec[g,'keep']['correct'] for g in groups),
            prediction_flips=sum(rec[g,'fallback']['pred']!=rec[g,'keep']['pred'] for g in groups),
            avg_input=round(mean(x['inputs'] for x in rec.values()),2),
            avg_generated=round(mean(x['outputs'] for x in rec.values()),2),
            most_common=pred.most_common(3))
    for m,ref in [('fresh','inline'),('slice','inline'),('inline','joint'),('slice','fresh'),('slice','joint')]:
        deltas={k:table[m][k]['correct']-table[ref][k]['correct'] for k in raw}
        diffs=[mean(deltas[g,c] for c in conditions) for g in groups]
        counts=Counter(deltas.values())
        report['edges'][m+' minus '+ref]=dict(win=counts[1],loss=counts[-1],tie=counts[0],
            pp=round(100*mean(diffs),2),paired_cluster_bootstrap95_pp=bootstrap(diffs),
            degenerate_resampling=len(set(diffs))<=1)
    return report

def main():
    existing=json.loads((HERE/'audit.json').read_bytes())
    assert existing == results()
    data={d:summarize(HERE/d,mod) for d,mod in [('measurements',probe),('choices',probe_choices)]}
    payload=json.dumps(data,ensure_ascii=False,indent=2)+'\n'
    (HERE/'summary.json').write_text(payload,encoding='utf8')
    print(payload,end='')
if __name__=='__main__':
    main()
